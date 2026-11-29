from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.utils import add_self_loops


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CategoricalGINConv(MessagePassing):
    """Modern-PyG-compatible form of the released AttrMasking/MGSSL GIN."""

    def __init__(self, emb_dim: int, num_bond_type: int):
        super().__init__(aggr="add")
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.edge_embedding1 = nn.Embedding(num_bond_type, emb_dim)
        self.edge_embedding2 = nn.Embedding(3, emb_dim)
        nn.init.xavier_uniform_(self.edge_embedding1.weight)
        nn.init.xavier_uniform_(self.edge_embedding2.weight)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))
        self_loop_attr = torch.zeros((x.size(0), 2), dtype=edge_attr.dtype, device=x.device)
        self_loop_attr[:, 0] = 4
        edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)
        edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(
            edge_attr[:, 1]
        )
        return self.propagate(edge_index, x=x, edge_attr=edge_embeddings)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return x_j + edge_attr

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        return self.mlp(aggr_out)


class HuGNN(nn.Module):
    """Exact state-dict layout used by AttrMasking and MGSSL releases."""

    def __init__(self, drop_ratio: float = 0.5):
        super().__init__()
        self.num_layer = 5
        self.drop_ratio = float(drop_ratio)
        self.JK = "last"
        self.x_embedding1 = nn.Embedding(120, 300)
        self.x_embedding2 = nn.Embedding(3, 300)
        nn.init.xavier_uniform_(self.x_embedding1.weight)
        nn.init.xavier_uniform_(self.x_embedding2.weight)
        self.gnns = nn.ModuleList([CategoricalGINConv(300, 6) for _ in range(5)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(300) for _ in range(5)])

    def forward(self, data) -> torch.Tensor:
        h = self.x_embedding1(data.x[:, 0]) + self.x_embedding2(data.x[:, 1])
        for layer in range(self.num_layer):
            h = self.gnns[layer](h, data.edge_index, data.edge_attr)
            h = self.batch_norms[layer](h)
            if layer != self.num_layer - 1:
                h = F.relu(h)
            h = F.dropout(h, self.drop_ratio, training=self.training)
        return h


class HuGINClassifier(nn.Module):
    def __init__(self, num_tasks: int):
        super().__init__()
        self.gnn = HuGNN(drop_ratio=0.5)
        self.graph_pred_linear = nn.Linear(300, num_tasks)

    def forward(self, data) -> torch.Tensor:
        node_repr = self.gnn(data)
        graph_repr = global_mean_pool(node_repr, data.batch)
        return self.graph_pred_linear(graph_repr)


class MolCLRClassifier(nn.Module):
    """Released MolCLR GIN encoder plus its recommended fine-tuning head."""

    def __init__(self, num_tasks: int):
        super().__init__()
        self.num_layer = 5
        self.drop_ratio = 0.3
        self.x_embedding1 = nn.Embedding(119, 300)
        self.x_embedding2 = nn.Embedding(3, 300)
        nn.init.xavier_uniform_(self.x_embedding1.weight)
        nn.init.xavier_uniform_(self.x_embedding2.weight)
        self.gnns = nn.ModuleList([CategoricalGINConv(300, 5) for _ in range(5)])
        self.batch_norms = nn.ModuleList([nn.BatchNorm1d(300) for _ in range(5)])
        self.feat_lin = nn.Linear(300, 512)
        # Kept only so every released encoder tensor can be loaded and audited.
        self.out_lin = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256))
        self.pred_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.Softplus(),
            nn.Linear(256, 256),
            nn.Softplus(),
            nn.Linear(256, num_tasks),
        )

    def forward(self, data) -> torch.Tensor:
        h = self.x_embedding1(data.x[:, 0]) + self.x_embedding2(data.x[:, 1])
        for layer in range(self.num_layer):
            h = self.gnns[layer](h, data.edge_index, data.edge_attr)
            h = self.batch_norms[layer](h)
            if layer != self.num_layer - 1:
                h = F.relu(h)
            h = F.dropout(h, self.drop_ratio, training=self.training)
        h = global_mean_pool(h, data.batch)
        h = self.feat_lin(h)
        return self.pred_head(h)


PRETRAINED_PATHS = {
    "attrmasking": PROJECT_ROOT
    / "baseline_comparison/vendor/pretrain-gnns/chem/model_gin/masking.pth",
    "mgssl": PROJECT_ROOT
    / "baseline_comparison/vendor/MGSSL/motif_based_pretrain/saved_model/pretrained.pth",
    "molclr": PROJECT_ROOT
    / "baseline_comparison/vendor/MolCLR/ckpt/pretrained_gin/checkpoints/model.pth",
}


def build_model(model_name: str, num_tasks: int) -> Tuple[nn.Module, Dict]:
    if model_name in {"gin_scratch", "attrmasking", "mgssl"}:
        model: nn.Module = HuGINClassifier(num_tasks)
        encoder = model.gnn
    elif model_name in {"molclr_scratch", "molclr"}:
        model = MolCLRClassifier(num_tasks)
        encoder = model
    else:
        raise ValueError(f"Unknown model: {model_name}")

    info: Dict = {
        "model": model_name,
        "pretrained": model_name in PRETRAINED_PATHS,
        "checkpoint": None,
        "checkpoint_sha256": None,
        "loaded_tensor_count": 0,
        "loaded_parameter_count": 0,
    }
    if model_name not in PRETRAINED_PATHS:
        return model, info

    checkpoint_path = PRETRAINED_PATHS[model_name]
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    current = encoder.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in current and tuple(value.shape) == tuple(current[key].shape)
    }
    missing_checkpoint_tensors = sorted(
        key for key in current if key not in compatible and not key.startswith("pred_head.")
    )
    # MolCLR's fine-tuning classifier intentionally does not reuse the contrastive head.
    allowed_missing = {"out_lin.0.weight", "out_lin.0.bias", "out_lin.2.weight", "out_lin.2.bias"}
    if model_name == "molclr":
        missing_checkpoint_tensors = [
            key for key in missing_checkpoint_tensors if key not in allowed_missing
        ]
    if missing_checkpoint_tensors:
        raise RuntimeError(
            f"Incomplete {model_name} checkpoint load: {missing_checkpoint_tensors}"
        )
    incompatible = encoder.load_state_dict(compatible, strict=False)
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected loaded tensors: {incompatible.unexpected_keys}")

    # Mechanical audit: every selected tensor is bit-identical after loading.
    loaded = encoder.state_dict()
    unequal = [key for key, value in compatible.items() if not torch.equal(loaded[key], value)]
    if unequal:
        raise RuntimeError(f"Checkpoint audit failed for tensors: {unequal}")
    info.update(
        {
            "checkpoint": str(checkpoint_path.relative_to(PROJECT_ROOT)),
            "checkpoint_sha256": sha256(checkpoint_path),
            "loaded_tensor_count": len(compatible),
            "loaded_parameter_count": int(sum(value.numel() for value in compatible.values())),
        }
    )
    return model, info


def optimizer_for(model_name: str, model: nn.Module) -> torch.optim.Optimizer:
    if model_name in {"molclr", "molclr_scratch"}:
        head_params = list(model.pred_head.parameters())
        head_ids = {id(parameter) for parameter in head_params}
        base_params = [parameter for parameter in model.parameters() if id(parameter) not in head_ids]
        return torch.optim.Adam(
            [
                {"params": base_params, "lr": 1e-4},
                {"params": head_params, "lr": 5e-4},
            ],
            weight_decay=1e-6,
        )
    return torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
