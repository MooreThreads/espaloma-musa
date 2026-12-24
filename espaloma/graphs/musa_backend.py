"""Pure-PyTorch MUSA sparse graph message-passing backend for DGL graphs.

DGL 1.x/2.x C++ runtime only supports CPU and NVIDIA CUDA contexts (`kDLCPU`, `kDLCUDA`),
so calling `g.to(torch.device("musa:0"))` raises `KeyError: 'musa'`.

This module integrates transparently with `dgl.DGLGraph` (which is also `dgl.DGLHeteroGraph`)
when a graph is moved onto a `musa` device:
  - Graph topology (`_graph`) remains a lightweight host metadata object while cached
    edge index tensors `(src, dst)` are stored on the target MUSA device.
  - All node and edge feature tensors live natively on the MUSA device (`musa:N`).
  - `update_all`, `multi_update_all`, `apply_nodes`, `edge_type_subgraph`,
    `dgl.to_homogeneous`, `dgl.batch`, `in_degrees`, `out_degrees`, `edges`, `nodes`
    all execute their sparse gather/scatter/reduce message passing purely via native
    PyTorch MUSA tensor ops (`index_select`, `index_add`, `scatter_reduce`, etc.),
    preserving full PyTorch autograd support on MTT S5000 without any CPU fallback.
"""

from collections import defaultdict
import copy
import numbers
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

_INSTALLED = False


def _is_musa_device(device: Any) -> bool:
    if device is None:
        return False
    if isinstance(device, torch.device):
        return device.type == "musa"
    if isinstance(device, str):
        return device.startswith("musa")
    return False


def _normalize_device(device: Any) -> torch.device:
    if isinstance(device, torch.device):
        if device.type == "musa" and device.index is None:
            return torch.device("musa", torch.musa.current_device())
        return device
    if isinstance(device, str):
        dev = torch.device(device)
        if dev.type == "musa" and dev.index is None:
            return torch.device("musa", torch.musa.current_device())
        return dev
    return device


def _get_musa_device(g) -> Optional[torch.device]:
    return getattr(g, "_musa_device", None)


class _SimpleNodeBatch:
    """Lightweight NodeBatch compatible with DGL node UDFs (`nodes.data`, `nodes.mailbox`)."""

    def __init__(self, data: Dict[str, torch.Tensor], mailbox: Optional[Dict[str, torch.Tensor]] = None):
        self.data = data
        self.mailbox = mailbox


class _SimpleEdgeBatch:
    """Lightweight EdgeBatch compatible with DGL edge UDFs (`edges.src`, `edges.dst`, `edges.data`)."""

    def __init__(
        self,
        src: Dict[str, torch.Tensor],
        dst: Dict[str, torch.Tensor],
        data: Dict[str, torch.Tensor],
    ):
        self.src = src
        self.dst = dst
        self.data = data


def _get_cached_edges_on_device(g, etid: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    cache = getattr(g, "_musa_edge_cache", None)
    if cache is None:
        cache = {}
        g._musa_edge_cache = cache
    key = (etid, device)
    if key not in cache:
        src_raw, dst_raw, _ = g._graph.edges(etid)
        if not isinstance(src_raw, torch.Tensor):
            import dgl.backend as F
            src_raw = F.zerocopy_from_dgl_ndarray(src_raw)
            dst_raw = F.zerocopy_from_dgl_ndarray(dst_raw)
        src = src_raw.to(device=device, dtype=torch.long)
        dst = dst_raw.to(device=device, dtype=torch.long)
        cache[key] = (src, dst)
    return cache[key]


def _get_cached_degrees_on_device(g, etid: int, is_in: bool, device: torch.device) -> torch.Tensor:
    cache = getattr(g, "_musa_deg_cache", None)
    if cache is None:
        cache = {}
        g._musa_deg_cache = cache
    key = (etid, is_in, device)
    if key not in cache:
        src, dst = _get_cached_edges_on_device(g, etid, device)
        stid, dtid = g._graph.metagraph.find_edge(etid)
        n_nodes = g._graph.num_nodes(dtid if is_in else stid)
        idx = dst if is_in else src
        deg = torch.zeros(n_nodes, dtype=torch.long, device=device)
        if idx.numel() > 0:
            ones = torch.ones(idx.shape[0], dtype=torch.long, device=device)
            deg.index_add_(0, idx, ones)
        cache[key] = deg
    return cache[key]


def _eval_message_func(
    g,
    etid: int,
    stid: int,
    dtid: int,
    src: torch.Tensor,
    dst: torch.Tensor,
    mfunc: Any,
) -> Dict[str, torch.Tensor]:
    import dgl.function as fn

    src_frame = g._node_frames[stid]
    dst_frame = g._node_frames[dtid]
    edge_frame = g._edge_frames[etid]

    if isinstance(mfunc, fn.CopyMessageFunction):
        if mfunc.target == fn.TargetCode.SRC:
            feat = src_frame[mfunc.in_field]
            msg = feat.index_select(0, src)
        elif mfunc.target == fn.TargetCode.EDGE:
            msg = edge_frame[mfunc.in_field]
        else:
            feat = dst_frame[mfunc.in_field]
            msg = feat.index_select(0, dst)
        return {mfunc.out_field: msg}

    if isinstance(mfunc, fn.BinaryMessageFunction):
        def _fetch(target, field):
            if target == fn.TargetCode.SRC:
                return src_frame[field].index_select(0, src)
            elif target == fn.TargetCode.DST:
                return dst_frame[field].index_select(0, dst)
            else:
                return edge_frame[field]

        lhs = _fetch(mfunc.lhs, mfunc.lhs_field)
        rhs = _fetch(mfunc.rhs, mfunc.rhs_field)
        op = mfunc.binary_op
        if op == "add":
            res = lhs + rhs
        elif op == "sub":
            res = lhs - rhs
        elif op == "mul":
            res = lhs * rhs
        elif op == "div":
            res = lhs / rhs
        elif op == "dot":
            res = (lhs * rhs).sum(dim=-1, keepdim=True)
        else:
            raise NotImplementedError(f"Unsupported binary message op on MUSA: {op}")
        return {mfunc.out_field: res}

    # General UDF message function
    src_data = {k: v.index_select(0, src) for k, v in src_frame.items()}
    dst_data = {k: v.index_select(0, dst) for k, v in dst_frame.items()}
    edge_data = dict(edge_frame.items())
    return mfunc(_SimpleEdgeBatch(src_data, dst_data, edge_data))


def _reduce_messages(
    msg_dict: Dict[str, torch.Tensor],
    dst: torch.Tensor,
    num_dst: int,
    rfunc: Any,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    import dgl.function as fn

    if isinstance(rfunc, fn.reducer.SimpleReduceFunction):
        msg = msg_dict[rfunc.msg_field]
        out_shape = (num_dst,) + msg.shape[1:]
        reducer_name = rfunc.name

        if num_dst == 0:
            return {rfunc.out_field: msg.new_zeros(out_shape)}

        if dst.numel() == 0:
            return {rfunc.out_field: msg.new_zeros(out_shape)}

        if reducer_name == "sum":
            out = msg.new_zeros(out_shape)
            out = out.index_add(0, dst, msg)
            return {rfunc.out_field: out}

        if reducer_name == "mean":
            out = msg.new_zeros(out_shape)
            out = out.index_add(0, dst, msg)
            deg = torch.zeros(num_dst, dtype=msg.dtype, device=device)
            deg = deg.index_add(0, dst, torch.ones(dst.shape[0], dtype=msg.dtype, device=device))
            deg = deg.clamp(min=1.0).view((num_dst,) + (1,) * (msg.dim() - 1))
            return {rfunc.out_field: out / deg}

        if reducer_name in ("max", "min"):
            reduce_mode = "amax" if reducer_name == "max" else "amin"
            init_val = float("-inf") if reducer_name == "max" else float("inf")
            out = msg.new_full(out_shape, init_val)
            view_shape = (dst.shape[0],) + (1,) * (msg.dim() - 1)
            idx = dst.view(view_shape).expand_as(msg)
            out = out.scatter_reduce(0, idx, msg, reduce=reduce_mode, include_self=True)
            # Match DGL behavior: isolated nodes get 0 instead of +/-inf
            deg = torch.zeros(num_dst, dtype=torch.long, device=device)
            deg.index_add_(0, dst, torch.ones(dst.shape[0], dtype=torch.long, device=device))
            zero_mask = (deg == 0).view((num_dst,) + (1,) * (msg.dim() - 1))
            out = torch.where(zero_mask, torch.zeros_like(out), out)
            return {rfunc.out_field: out}

        raise NotImplementedError(f"Unsupported builtin reducer on MUSA: {reducer_name}")

    # UDF reducer (e.g., geometric_mean / arithmetic_mean in nonbonded.py):
    # Group destination nodes by their in-degree and invoke UDF on mailbox tensors
    # of shape (n_group, deg, *feat_shape), matching DGL's degree-bucketing semantics.
    deg = torch.zeros(num_dst, dtype=torch.long, device=device)
    if dst.numel() > 0:
        deg.index_add_(0, dst, torch.ones(dst.shape[0], dtype=torch.long, device=device))

    # Sort edges by dst so each destination node's incoming messages are contiguous
    if dst.numel() > 0:
        order = torch.argsort(dst, stable=True)
        sorted_dst = dst.index_select(0, order)
        sorted_msgs = {k: v.index_select(0, order) for k, v in msg_dict.items()}
    else:
        sorted_dst = dst
        sorted_msgs = msg_dict

    unique_degs = torch.unique(deg).tolist()
    results_by_key: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = defaultdict(list)

    # Compute start offset in sorted_dst for each node
    offsets = torch.zeros(num_dst, dtype=torch.long, device=device)
    if num_dst > 1:
        offsets[1:] = torch.cumsum(deg[:-1], dim=0)

    for d in unique_degs:
        if d == 0:
            continue
        node_ids = torch.nonzero(deg == d, as_tuple=False).squeeze(-1)
        node_offsets = offsets.index_select(0, node_ids)
        # Gather indices: shape (len(node_ids), d)
        step = torch.arange(d, device=device, dtype=torch.long).unsqueeze(0)
        gather_idx = (node_offsets.unsqueeze(1) + step).reshape(-1)
        mailbox = {}
        for k, v in sorted_msgs.items():
            gathered = v.index_select(0, gather_idx)
            mailbox[k] = gathered.view(node_ids.shape[0], d, *v.shape[1:])
        udf_out = rfunc(_SimpleNodeBatch(data={}, mailbox=mailbox))
        for k, val in udf_out.items():
            results_by_key[k].append((node_ids, val))

    out_dict: Dict[str, torch.Tensor] = {}
    for k, chunks in results_by_key.items():
        sample = chunks[0][1]
        full = sample.new_zeros((num_dst,) + sample.shape[1:])
        if len(chunks) == 1 and chunks[0][0].shape[0] == num_dst:
            full = full.index_copy(0, chunks[0][0], chunks[0][1])
        else:
            for node_ids, val in chunks:
                full = full.index_copy(0, node_ids, val)
        out_dict[k] = full
    return out_dict


def _musa_message_passing_single(g, etid: int, mfunc: Any, rfunc: Any, afunc: Optional[Callable]) -> Dict[str, torch.Tensor]:
    device = _get_musa_device(g)
    stid, dtid = g._graph.metagraph.find_edge(etid)
    num_dst = g._graph.num_nodes(dtid)
    src, dst = _get_cached_edges_on_device(g, etid, device)
    msg_dict = _eval_message_func(g, etid, stid, dtid, src, dst, mfunc)
    out = _reduce_messages(msg_dict, dst, num_dst, rfunc, device)
    if afunc is not None:
        combined = dict(g._node_frames[dtid].items())
        combined.update(out)
        applied = afunc(_SimpleNodeBatch(data=combined))
        out.update(applied)
    return out


def install_dgl_musa_backend() -> None:
    """Install pure-PyTorch MUSA graph support onto DGL's DGLGraph and helpers (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return

    import sys
    import dgl
    dgl_hg = sys.modules["dgl.heterograph"]
    dgl_convert = sys.modules["dgl.convert"]
    dgl_batch_mod = sys.modules["dgl.batch"]
    from dgl import core as dgl_core
    from dgl import utils as dgl_utils
    from dgl.base import ALL, is_all, DGLError, NID, EID, NTYPE, ETYPE
    from dgl.frame import Frame
    import dgl.backend as F
    from dgl.backend.pytorch import tensor as dgl_pt_tensor

    _orig_copy_to = F.copy_to

    def _musa_copy_to(input, ctx, **kwargs):
        dev = _normalize_device(ctx)
        if _is_musa_device(dev):
            return input.to(dev, **kwargs)
        return _orig_copy_to(input, ctx, **kwargs)

    F.copy_to = _musa_copy_to
    dgl_pt_tensor.copy_to = _musa_copy_to

    DGLGraph = dgl.DGLGraph

    _orig_device_fget = DGLGraph.device.fget
    _orig_to = DGLGraph.to
    _orig_set_n_repr = DGLGraph._set_n_repr
    _orig_set_e_repr = DGLGraph._set_e_repr
    _orig_update_all = DGLGraph.update_all
    _orig_multi_update_all = DGLGraph.multi_update_all
    _orig_apply_nodes = DGLGraph.apply_nodes
    _orig_in_degrees = DGLGraph.in_degrees
    _orig_out_degrees = DGLGraph.out_degrees
    _orig_edges = DGLGraph.edges
    _orig_all_edges = DGLGraph.all_edges
    _orig_edge_type_subgraph = DGLGraph.edge_type_subgraph
    _orig_getitem = DGLGraph.__getitem__
    _orig_to_homogeneous = dgl.to_homogeneous
    _orig_batch = dgl.batch

    def _musa_device_fget(self):
        dev = _get_musa_device(self)
        if dev is not None:
            return dev
        return _orig_device_fget(self)

    DGLGraph.device = property(_musa_device_fget)

    def _musa_to(self, device, **kwargs):
        if device is None:
            return self
        norm_dev = _normalize_device(device)
        cur_dev = self.device
        if cur_dev == norm_dev:
            return self

        if _is_musa_device(norm_dev):
            ret = copy.copy(self)
            # Keep DGL's lightweight C++ topology on CPU; store MUSA device + cached indices
            if _get_musa_device(self) is None and self._graph.ctx.device_type != 1:
                ret._graph = self._graph.copy_to(dgl_utils.to_dgl_context(torch.device("cpu")))
            ret._musa_device = norm_dev
            ret._musa_edge_cache = {}
            ret._musa_deg_cache = {}

            ret._node_frames = [nframe.to(norm_dev, **kwargs) for nframe in self._node_frames]
            ret._edge_frames = [eframe.to(norm_dev, **kwargs) for eframe in self._edge_frames]

            if self._batch_num_nodes is not None:
                ret._batch_num_nodes = {
                    k: num.to(norm_dev, **kwargs) if isinstance(num, torch.Tensor) else num
                    for k, num in self._batch_num_nodes.items()
                }
            if self._batch_num_edges is not None:
                ret._batch_num_edges = {
                    k: num.to(norm_dev, **kwargs) if isinstance(num, torch.Tensor) else num
                    for k, num in self._batch_num_edges.items()
                }
            return ret

        # Moving from MUSA back to CPU (or CUDA)
        if _get_musa_device(self) is not None:
            ret = copy.copy(self)
            ret._musa_device = None
            ret._musa_edge_cache = {}
            ret._musa_deg_cache = {}
            ret._graph = self._graph.copy_to(dgl_utils.to_dgl_context(norm_dev))
            ret._node_frames = [nframe.to(norm_dev, **kwargs) for nframe in self._node_frames]
            ret._edge_frames = [eframe.to(norm_dev, **kwargs) for eframe in self._edge_frames]
            if self._batch_num_nodes is not None:
                ret._batch_num_nodes = {
                    k: num.to(norm_dev, **kwargs) if isinstance(num, torch.Tensor) else num
                    for k, num in self._batch_num_nodes.items()
                }
            if self._batch_num_edges is not None:
                ret._batch_num_edges = {
                    k: num.to(norm_dev, **kwargs) if isinstance(num, torch.Tensor) else num
                    for k, num in self._batch_num_edges.items()
                }
            return ret

        return _orig_to(self, device, **kwargs)

    DGLGraph.to = _musa_to

    def _musa_set_n_repr(self, ntid, u, data):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_set_n_repr(self, ntid, u, data)
        if is_all(u):
            num_nodes = self._graph.num_nodes(ntid)
        else:
            u_t = u if isinstance(u, torch.Tensor) else torch.as_tensor(u, device=dev)
            num_nodes = len(u_t)
        for key, val in data.items():
            nfeats = val.shape[0]
            if nfeats != num_nodes:
                raise DGLError(
                    "Expect number of features to match number of nodes (len(u))."
                    " Got %d and %d instead." % (nfeats, num_nodes)
                )
            if val.device != dev:
                raise DGLError(
                    'Cannot assign node feature "{}" on device {} to a graph on'
                    " device {}. Call DGLGraph.to() to copy the graph to the"
                    " same device.".format(key, val.device, dev)
                )
        if is_all(u):
            self._node_frames[ntid].update(data)
        else:
            u_t = u if isinstance(u, torch.Tensor) else torch.as_tensor(u, device=dev)
            self._node_frames[ntid].update_row(u_t, data)

    DGLGraph._set_n_repr = _musa_set_n_repr

    def _musa_set_e_repr(self, etid, edges, data):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_set_e_repr(self, etid, edges, data)
        if is_all(edges):
            num_edges = self._graph.num_edges(etid)
            for key, val in data.items():
                if val.shape[0] != num_edges:
                    raise DGLError(
                        "Expect number of features to match number of edges."
                        " Got %d and %d instead." % (val.shape[0], num_edges)
                    )
                if val.device != dev:
                    raise DGLError(
                        'Cannot assign edge feature "{}" on device {} to a graph on'
                        " device {}.".format(key, val.device, dev)
                    )
            self._edge_frames[etid].update(data)
        else:
            e_t = edges if isinstance(edges, torch.Tensor) else torch.as_tensor(edges, device=dev)
            self._edge_frames[etid].update_row(e_t, data)

    DGLGraph._set_e_repr = _musa_set_e_repr

    def _musa_apply_nodes(self, func, v=ALL, ntype=None):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_apply_nodes(self, func, v=v, ntype=ntype)
        ntid = self.get_ntype_id(ntype)
        if is_all(v):
            data_view = dict(self._node_frames[ntid].items())
            ndata = func(_SimpleNodeBatch(data=data_view))
            self._set_n_repr(ntid, ALL, ndata)
        else:
            v_t = v if isinstance(v, torch.Tensor) else torch.as_tensor(v, device=dev, dtype=torch.long)
            v_t = v_t.to(device=dev, dtype=torch.long)
            data_view = {k: val.index_select(0, v_t) for k, val in self._node_frames[ntid].items()}
            ndata = func(_SimpleNodeBatch(data=data_view))
            self._set_n_repr(ntid, v_t, ndata)

    DGLGraph.apply_nodes = _musa_apply_nodes

    def _musa_update_all(self, message_func, reduce_func, apply_node_func=None, etype=None):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_update_all(self, message_func, reduce_func, apply_node_func=apply_node_func, etype=etype)
        etid = self.get_etype_id(etype)
        _, dtid = self._graph.metagraph.find_edge(etid)
        out = _musa_message_passing_single(self, etid, message_func, reduce_func, apply_node_func)
        self._node_frames[dtid].update(out)

    DGLGraph.update_all = _musa_update_all

    def _musa_multi_update_all(self, etype_dict, cross_reducer, apply_node_func=None):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_multi_update_all(self, etype_dict, cross_reducer, apply_node_func=apply_node_func)

        all_out = defaultdict(list)
        merge_order = defaultdict(list)
        for etype, args in etype_dict.items():
            etid = self.get_etype_id(etype)
            _, dtid = self._graph.metagraph.find_edge(etid)
            args = dgl_hg.pad_tuple(args, 3)
            if args is None:
                raise DGLError(
                    'Invalid arguments for edge type "{}". Should be '
                    "(msg_func, reduce_func, [apply_node_func])".format(etype)
                )
            mfunc, rfunc, afunc = args
            out = _musa_message_passing_single(self, etid, mfunc, rfunc, afunc)
            all_out[dtid].append(out)
            merge_order[dtid].append(etid)

        for dtid, frames in all_out.items():
            out = dgl_hg.reduce_dict_data(frames, cross_reducer, merge_order[dtid])
            self._node_frames[dtid].update(out)
            if apply_node_func is not None:
                self.apply_nodes(apply_node_func, ALL, self.ntypes[dtid])

    DGLGraph.multi_update_all = _musa_multi_update_all

    def _musa_in_degrees(self, v=ALL, etype=None):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_in_degrees(self, v=v, etype=etype)
        etid = self.get_etype_id(etype)
        deg = _get_cached_degrees_on_device(self, etid, True, dev)
        if is_all(v):
            return deg
        if isinstance(v, numbers.Integral):
            return int(deg[v].item())
        v_t = v.to(device=dev, dtype=torch.long) if isinstance(v, torch.Tensor) else torch.as_tensor(v, device=dev, dtype=torch.long)
        return deg.index_select(0, v_t)

    DGLGraph.in_degrees = _musa_in_degrees

    def _musa_out_degrees(self, u=ALL, etype=None):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_out_degrees(self, u=u, etype=etype)
        etid = self.get_etype_id(etype)
        deg = _get_cached_degrees_on_device(self, etid, False, dev)
        if is_all(u):
            return deg
        if isinstance(u, numbers.Integral):
            return int(deg[u].item())
        u_t = u.to(device=dev, dtype=torch.long) if isinstance(u, torch.Tensor) else torch.as_tensor(u, device=dev, dtype=torch.long)
        return deg.index_select(0, u_t)

    DGLGraph.out_degrees = _musa_out_degrees

    def _musa_all_edges(self, form="uv", order="eid", etype=None):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_all_edges(self, form=form, order=order, etype=etype)
        etid = self.get_etype_id(etype)
        src, dst = _get_cached_edges_on_device(self, etid, dev)
        if form == "uv":
            return src, dst
        eid = torch.arange(src.shape[0], device=dev, dtype=torch.long)
        if form == "eid":
            return eid
        if form == "all":
            return src, dst, eid
        raise DGLError(f"Invalid form: {form}")

    DGLGraph.all_edges = _musa_all_edges

    def _musa_edge_type_subgraph(self, etypes):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_edge_type_subgraph(self, etypes)
        sub = _orig_edge_type_subgraph(self, etypes)
        sub._musa_device = dev
        sub._musa_edge_cache = {}
        sub._musa_deg_cache = {}
        return sub

    DGLGraph.edge_type_subgraph = _musa_edge_type_subgraph

    def _musa_getitem(self, key):
        dev = _get_musa_device(self)
        if dev is None:
            return _orig_getitem(self, key)
        sub = _orig_getitem(self, key)
        sub._musa_device = dev
        sub._musa_edge_cache = {}
        sub._musa_deg_cache = {}
        return sub

    DGLGraph.__getitem__ = _musa_getitem

    def _musa_to_homogeneous(G, ndata=None, edata=None, store_type=True, return_count=False):
        dev = _get_musa_device(G)
        if dev is None:
            return _orig_to_homogeneous(G, ndata=ndata, edata=edata, store_type=store_type, return_count=return_count)

        # Build homogeneous topology on CPU without copying MUSA tensors, then attach MUSA device
        cpu_view = copy.copy(G)
        cpu_view._musa_device = None
        cpu_view._node_frames = [Frame(num_rows=G._graph.num_nodes(i)) for i in range(len(G.ntypes))]
        cpu_view._edge_frames = [Frame(num_rows=G._graph.num_edges(i)) for i in range(len(G.etypes))]

        res = _orig_to_homogeneous(cpu_view, ndata=None, edata=None, store_type=store_type, return_count=return_count)
        if return_count:
            retg, ntype_count, etype_count = res
        else:
            retg = res

        retg = retg.to(dev)

        if ndata:
            for col in ndata:
                retg.ndata[col] = torch.cat([G._node_frames[i][col] for i in range(len(G.ntypes))], dim=0)
        if edata:
            for col in edata:
                retg.edata[col] = torch.cat([G._edge_frames[i][col] for i in range(len(G.etypes))], dim=0)

        if return_count:
            return retg, ntype_count, etype_count
        return retg

    dgl.to_homogeneous = _musa_to_homogeneous
    dgl_convert.to_homogeneous = _musa_to_homogeneous

    def _musa_batch(graphs, ndata="__ALL__", edata="__ALL__"):
        devs = [_get_musa_device(g) for g in graphs]
        if all(d is None for d in devs):
            return _orig_batch(graphs, ndata=ndata, edata=edata)
        dev = next(d for d in devs if d is not None)
        if any(d != dev for d in devs):
            raise DGLError(f"All graphs in dgl.batch must be on the same device, got {devs}")

        # Batch topology on CPU frames-free, then concatenate MUSA feature tensors directly on MUSA
        cpu_shells = []
        for g in graphs:
            shell = copy.copy(g)
            shell._musa_device = None
            shell._node_frames = [Frame(num_rows=g._graph.num_nodes(i)) for i in range(len(g.ntypes))]
            shell._edge_frames = [Frame(num_rows=g._graph.num_edges(i)) for i in range(len(g.etypes))]
            cpu_shells.append(shell)

        batched = _orig_batch(cpu_shells, ndata=None, edata=None)
        batched = batched.to(dev)

        # Concatenate node features on MUSA
        if ndata is not None:
            for ntid in range(len(batched.ntypes)):
                keys = list(graphs[0]._node_frames[ntid].keys()) if ndata == "__ALL__" else ndata
                for k in keys:
                    if all(k in g._node_frames[ntid] for g in graphs):
                        batched._node_frames[ntid][k] = torch.cat(
                            [g._node_frames[ntid][k] for g in graphs], dim=0
                        )
        # Concatenate edge features on MUSA
        if edata is not None:
            for etid in range(len(batched.etypes)):
                keys = list(graphs[0]._edge_frames[etid].keys()) if edata == "__ALL__" else edata
                for k in keys:
                    if all(k in g._edge_frames[etid] for g in graphs):
                        batched._edge_frames[etid][k] = torch.cat(
                            [g._edge_frames[etid][k] for g in graphs], dim=0
                        )
        return batched

    dgl.batch = _musa_batch
    dgl_batch_mod.batch = _musa_batch

    _INSTALLED = True
