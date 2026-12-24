"""Minimal GPU smoke test for espaloma core GNN + MM forward/backward/training paths.

Covers:
1. Device detection (supports both CUDA on NVIDIA A100 and MUSA via torch_musa on MTT S5000).
2. Molecular graph construction (homogeneous & heterogeneous graphs) and device transfer.
3. GNN representation (GraphConv / SAGEConv) + JanossyPooling + JanossyPoolingImproper
   forward and backward pass on GPU.
4. Molecular mechanics geometry (`geometry_in_graph`) and energy (`energy_in_graph`)
   computation on GPU with gradient propagation back to both coordinates and GNN weights.
5. Batched heterogeneous graph (`dgl.batch`) training step with Adam optimizer on GPU.
"""

import os
import sys
import torch
import dgl
import espaloma as esp


def get_gpu_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    try:
        import torch_musa  # noqa: F401
        if torch.musa.is_available():
            return torch.device("musa:0")
    except ImportError:
        pass
    raise RuntimeError("No GPU device available (neither CUDA nor MUSA).")


def make_graph_with_xyz(smiles: str, n_confs: int = 4) -> dgl.DGLHeteroGraph:
    g = esp.Graph(smiles)
    hg = g.heterograph
    n_atoms = hg.number_of_nodes("n1")
    torch.manual_seed(42)
    # Generate smooth non-degenerate 3D coordinates (n_atoms, n_confs, 3)
    xyz = torch.randn(n_atoms, n_confs, 3, dtype=torch.float32) * 0.5
    hg.nodes["n1"].data["xyz"] = xyz
    return hg


def build_espaloma_model(layer_type: str = "GraphConv") -> torch.nn.Module:
    layer = esp.nn.layers.dgl_legacy.gn(layer_type)
    representation = esp.nn.Sequential(
        layer,
        [32, "tanh", 32, "tanh", 32, "tanh"],
    )
    readout = esp.nn.readout.janossy.JanossyPooling(
        in_features=32,
        config=[32, "tanh"],
        out_features={
            1: {"q": 1, "sigma": 1, "epsilon": 1},
            2: {"log_coefficients": 2},
            3: {"log_coefficients": 2},
            4: {"k": 6},
        },
    )
    readout_improper = esp.nn.readout.janossy.JanossyPoolingImproper(
        in_features=32,
        config=[32, "tanh"],
        out_features={"k": 6},
    )
    exp_coeffs = esp.nn.readout.janossy.ExpCoefficients()
    return torch.nn.Sequential(
        representation,
        readout,
        readout_improper,
        exp_coeffs,
    )


def test_single_molecule_gnn_mm_forward_backward(device: torch.device) -> None:
    torch.manual_seed(0)
    hg = make_graph_with_xyz("CN1C=NC2=C1C(=O)N(C(=O)N2C)C", n_confs=4).to(device)
    hg.nodes["n1"].data["xyz"].requires_grad_(True)

    net = build_espaloma_model("GraphConv").to(device)
    net.train()

    hg = net(hg)
    esp.mm.geometry.geometry_in_graph(hg)
    esp.mm.energy.energy_in_graph(hg, terms=["n2", "n3", "n4", "n4_improper"])

    u = hg.nodes["g"].data["u"]
    assert u.device == device, f"Expected energy on {device}, got {u.device}"
    assert torch.isfinite(u).all(), "Non-finite energy values produced"

    loss = (u ** 2).mean()
    loss.backward()

    # Check gradients on coordinates (forces) and model parameters
    xyz_grad = hg.nodes["n1"].data["xyz"].grad
    assert xyz_grad is not None and torch.isfinite(xyz_grad).all()
    assert xyz_grad.abs().sum().item() > 0.0

    grad_norm = sum(
        p.grad.detach().abs().sum().item()
        for p in net.parameters()
        if p.grad is not None
    )
    assert grad_norm > 0.0, "Zero gradient norm across GNN parameters"
    print(f"[PASS] single_molecule_gnn_mm_forward_backward: loss={loss.item():.4f}, grad_norm={grad_norm:.4f}")


def test_batched_training_step_on_gpu(device: torch.device) -> None:
    torch.manual_seed(1)
    smiles_list = ["c1ccccc1", "CCO", "CC(=O)O", "CCCC"]
    graphs = [make_graph_with_xyz(s, n_confs=3) for s in smiles_list]
    batch_hg = dgl.batch(graphs).to(device)

    net = build_espaloma_model("SAGEConv").to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

    losses = []
    for step in range(3):
        optimizer.zero_grad()
        g_out = net(batch_hg)
        esp.mm.geometry.geometry_in_graph(g_out)
        esp.mm.energy.energy_in_graph(g_out, terms=["n2", "n3", "n4"])
        u = g_out.nodes["g"].data["u"]
        assert u.device == device
        assert torch.isfinite(u).all()
        loss = (u ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    print(f"[PASS] batched_training_step_on_gpu: losses={[round(x, 4) for x in losses]}")


def main() -> int:
    device = get_gpu_device()
    print(f"Running espaloma GPU smoke test on device: {device}")
    test_single_molecule_gnn_mm_forward_backward(device)
    test_batched_training_step_on_gpu(device)
    print("ALL ESPALOMA GPU SMOKE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
