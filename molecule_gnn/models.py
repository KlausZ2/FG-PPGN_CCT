from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .chem import ATOM_CARDINALITIES
from .functional_groups import FUNCTIONAL_GROUP_RULES


class CategoricalAtomEncoder(nn.Module):
    def __init__(self, output_dim: int, cardinalities: Sequence[int] = ATOM_CARDINALITIES):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(cardinality, output_dim) for cardinality in cardinalities
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for embedding in self.embeddings:
            nn.init.xavier_uniform_(embedding.weight)

    def forward(self, atoms: torch.Tensor) -> torch.Tensor:
        encoded = self.embeddings[0](atoms[..., 0])
        for feature_id, embedding in enumerate(self.embeddings[1:], start=1):
            encoded = encoded + embedding(atoms[..., feature_id])
        return encoded


class PointMLP(nn.Module):
    """An MLP shared across every final-dimension feature vector."""

    def __init__(self, input_dim: int, output_dim: int, depth: int, dropout: float):
        super().__init__()
        layers = []
        hidden_dim = max(input_dim, output_dim)
        for layer_id in range(max(depth, 1)):
            in_dim = input_dim if layer_id == 0 else hidden_dim
            out_dim = output_dim if layer_id == max(depth, 1) - 1 else hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if layer_id < max(depth, 1) - 1:
                layers.extend((nn.GELU(), nn.Dropout(dropout)))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


class PairInitializer(nn.Module):
    def __init__(self, pair_dim: int, dropout: float):
        super().__init__()
        atom_dim = max(24, pair_dim // 2)
        relation_dim = max(12, pair_dim // 4)
        self.atom_encoder = CategoricalAtomEncoder(atom_dim)
        self.relation_encoder = nn.Embedding(6, relation_dim)
        self.encoder = nn.Sequential(
            nn.Linear(2 * atom_dim + relation_dim, pair_dim),
            nn.GELU(),
            nn.LayerNorm(pair_dim),
            nn.Dropout(dropout),
        )
        nn.init.xavier_uniform_(self.relation_encoder.weight)

    def forward(
        self, atoms: torch.Tensor, relations: torch.Tensor, node_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        atom_state = self.atom_encoder(atoms)
        batch_size, num_nodes, _ = atom_state.shape
        left = atom_state[:, :, None, :].expand(-1, -1, num_nodes, -1)
        right = atom_state[:, None, :, :].expand(-1, num_nodes, -1, -1)
        relation_state = self.relation_encoder(relations)
        pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
        pair_state = self.encoder(torch.cat((left, right, relation_state), dim=-1))
        return pair_state * pair_mask.unsqueeze(-1), pair_mask


class PPGNLayer(nn.Module):
    """Channel-wise pair matrix multiplication followed by pointwise eta."""

    def __init__(
        self,
        pair_dim: int,
        message_dim: int,
        mlp_depth: int,
        dropout: float,
    ):
        super().__init__()
        self.f = PointMLP(pair_dim, message_dim, mlp_depth, dropout)
        self.g = PointMLP(pair_dim, message_dim, mlp_depth, dropout)
        self.eta = PointMLP(pair_dim + message_dim, pair_dim, mlp_depth, dropout)
        self.norm = nn.LayerNorm(pair_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, pair_state: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        mask = pair_mask.unsqueeze(-1)
        left = self.f(pair_state) * mask
        right = self.g(pair_state) * mask
        # [B,N,N,D] -> [B,D,N,N], one matrix product for every channel.
        message = torch.matmul(
            left.permute(0, 3, 1, 2), right.permute(0, 3, 1, 2)
        ).permute(0, 2, 3, 1)
        updated = self.eta(torch.cat((pair_state, message), dim=-1))
        updated = self.norm(updated)
        return self.dropout(updated) * mask


class FunctionalGroupPPGNLayer(nn.Module):
    def __init__(self, cfg: Dict):
        super().__init__()
        pair_dim = int(cfg["pair_dim"])
        depth = int(cfg["pair_mlp_depth"])
        dropout = float(cfg["dropout"])
        phi_dim = int(cfg["group_phi_dim"])
        group_dim = int(cfg["group_dim"])
        type_dim = int(cfg["group_type_dim"])
        self.ppgn = PPGNLayer(pair_dim, int(cfg["message_dim"]), depth, dropout)
        self.phi = PointMLP(pair_dim, phi_dim, depth, dropout)
        self.type_embedding = nn.Embedding(len(FUNCTIONAL_GROUP_RULES), type_dim)
        self.rho = PointMLP(phi_dim + type_dim + 1, group_dim, depth, dropout)
        self.q_projection = nn.Linear(group_dim, group_dim, bias=False)
        self.k_projection = nn.Linear(group_dim, group_dim, bias=False)
        self.v_projection = nn.Linear(group_dim, group_dim, bias=False)
        self.psi = PointMLP(group_dim, pair_dim, depth, dropout)
        self.group_norm = nn.LayerNorm(group_dim)
        self.lambda_group = nn.Parameter(torch.tensor(float(cfg["lambda_init"])))
        self.group_dim = group_dim
        nn.init.xavier_uniform_(self.type_embedding.weight)

    def forward(
        self, pair_state: torch.Tensor, pair_mask: torch.Tensor, batch: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        # Both branches read the same old pair_state by construction.
        backbone = self.ppgn(pair_state, pair_mask)
        group_count = int(batch["group_type"].numel())
        if group_count == 0:
            # Keep all group parameters in the autograd graph with zero
            # gradients. This preserves the explicit empty-message semantics
            # while allowing DDP to run without unused-parameter traversal.
            zero = sum(
                parameter.sum() * 0.0
                for name, parameter in self.named_parameters()
                if not name.startswith("ppgn.")
            )
            return backbone + zero

        batch_size, num_nodes, _, _ = pair_state.shape
        pair_phi = self.phi(pair_state).reshape(-1, self.phi.network[-1].out_features)
        selected_phi = pair_phi[batch["group_pair_flat"]]
        pooled = selected_phi.new_zeros((group_count, selected_phi.shape[-1]))
        pooled.index_add_(0, batch["group_pair_group"], selected_phi)
        type_state = self.type_embedding(batch["group_type"])
        sizes = batch["group_size"].to(pair_state.dtype).unsqueeze(-1)
        group_state = self.rho(torch.cat((pooled, type_state, sizes), dim=-1))

        max_groups = int(batch["max_groups"].item())
        padded = group_state.new_zeros((batch_size, max_groups, self.group_dim))
        group_mask = torch.zeros(
            (batch_size, max_groups), dtype=torch.bool, device=pair_state.device
        )
        padded[batch["group_batch"], batch["group_slot"]] = group_state
        group_mask[batch["group_batch"], batch["group_slot"]] = True
        query = self.q_projection(padded)
        key = self.k_projection(padded)
        value = self.v_projection(padded)
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.group_dim)
        scores = scores.masked_fill(~group_mask[:, None, :], -1e4)
        attention = torch.softmax(scores, dim=-1)
        attention = attention * group_mask[:, :, None]
        attended = self.group_norm(padded + torch.matmul(attention, value))
        attended_groups = attended[batch["group_batch"], batch["group_slot"]]

        group_messages = self.psi(attended_groups)
        selected_messages = group_messages[batch["group_pair_group"]]
        pair_messages = selected_messages.new_zeros(
            (batch_size * num_nodes * num_nodes, pair_state.shape[-1])
        )
        pair_messages.index_add_(0, batch["group_pair_flat"], selected_messages)
        pair_messages = pair_messages.reshape_as(pair_state)
        output = backbone + self.lambda_group * pair_messages
        return output * pair_mask.unsqueeze(-1)


class PairGraphClassifier(nn.Module):
    def __init__(self, pair_dim: int, dropout: float, num_tasks: int = 1):
        super().__init__()
        if num_tasks < 1:
            raise ValueError("num_tasks must be positive")
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * pair_dim),
            nn.Linear(2 * pair_dim, 2 * pair_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * pair_dim, num_tasks),
        )

    def readout(self, pair_state: torch.Tensor) -> torch.Tensor:
        num_nodes = pair_state.shape[1]
        indices = torch.arange(num_nodes, device=pair_state.device)
        diagonal = pair_state[:, indices, indices, :].sum(dim=1)
        off_diagonal = pair_state.sum(dim=(1, 2)) - diagonal
        return torch.cat((diagonal, off_diagonal), dim=-1)

    def forward(self, pair_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        graph_state = self.readout(pair_state)
        logits = self.classifier(graph_state)
        if logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        return logits, graph_state


class PPGN(nn.Module):
    model_name = "ppgn"

    def __init__(self, cfg: Dict, num_tasks: int = 1):
        super().__init__()
        self.cfg = dict(cfg)
        pair_dim = int(cfg["pair_dim"])
        self.initializer = PairInitializer(pair_dim, float(cfg["dropout"]))
        self.layers = nn.ModuleList(
            PPGNLayer(
                pair_dim,
                int(cfg["message_dim"]),
                int(cfg["pair_mlp_depth"]),
                float(cfg["dropout"]),
            )
            for _ in range(int(cfg["pair_layers"]))
        )
        self.head = PairGraphClassifier(
            pair_dim, float(cfg["dropout"]), num_tasks=num_tasks
        )

    def forward(
        self, batch: Dict[str, torch.Tensor], return_embedding: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        pair_state, pair_mask = self.initializer(
            batch["atoms"], batch["relation"], batch["node_mask"]
        )
        for layer in self.layers:
            pair_state = layer(pair_state, pair_mask)
        logits, graph_state = self.head(pair_state)
        return (logits, graph_state) if return_embedding else logits


class FGPPGN(nn.Module):
    model_name = "fg_ppgn"

    def __init__(self, cfg: Dict, num_tasks: int = 1):
        super().__init__()
        self.cfg = dict(cfg)
        pair_dim = int(cfg["pair_dim"])
        self.initializer = PairInitializer(pair_dim, float(cfg["dropout"]))
        self.layers = nn.ModuleList(
            FunctionalGroupPPGNLayer(cfg) for _ in range(int(cfg["pair_layers"]))
        )
        self.head = PairGraphClassifier(
            pair_dim, float(cfg["dropout"]), num_tasks=num_tasks
        )

    def forward(
        self, batch: Dict[str, torch.Tensor], return_embedding: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        pair_state, pair_mask = self.initializer(
            batch["atoms"], batch["relation"], batch["node_mask"]
        )
        for layer in self.layers:
            pair_state = layer(pair_state, pair_mask, batch)
        logits, graph_state = self.head(pair_state)
        return (logits, graph_state) if return_embedding else logits


class GINEPlusLayer(nn.Module):
    """GINE + residual + BatchNorm + FFN, following the official GNN+ block."""

    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.message_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm1 = nn.BatchNorm1d(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.BatchNorm1d(hidden_dim)
        self.dropout = dropout

    def forward(
        self, node_state: torch.Tensor, edge_index: torch.Tensor, edge_state: torch.Tensor
    ) -> torch.Tensor:
        source, target = edge_index[0], edge_index[1]
        messages = F.relu(node_state[source] + edge_state)
        aggregate = torch.zeros_like(node_state)
        aggregate.index_add_(0, target, messages)
        local = self.message_mlp((1.0 + self.eps) * node_state + aggregate)
        local = F.dropout(F.relu(local), p=self.dropout, training=self.training)
        node_state = self.norm1(node_state + local)
        node_state = self.norm2(node_state + self.ffn(node_state))
        return node_state


class GINPlusRWSE(nn.Module):
    model_name = "gin_plus_rwse"

    def __init__(self, cfg: Dict, rwse_steps: int = 20, num_tasks: int = 1):
        super().__init__()
        if num_tasks < 1:
            raise ValueError("num_tasks must be positive")
        self.cfg = dict(cfg)
        hidden_dim = int(cfg["hidden_dim"])
        rwse_dim = int(cfg["rwse_dim"])
        if not 0 < rwse_dim < hidden_dim:
            raise ValueError("rwse_dim must be between zero and hidden_dim")
        atom_dim = hidden_dim - rwse_dim
        self.atom_encoder = CategoricalAtomEncoder(atom_dim)
        self.rwse_norm = nn.BatchNorm1d(rwse_steps)
        self.rwse_encoder = nn.Linear(rwse_steps, rwse_dim)
        self.edge_encoder = nn.Embedding(4, hidden_dim)
        self.layers = nn.ModuleList(
            GINEPlusLayer(hidden_dim, float(cfg["dropout"]))
            for _ in range(int(cfg["layers"]))
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(cfg["dropout"])),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(float(cfg["dropout"])),
            nn.Linear(hidden_dim, num_tasks),
        )
        nn.init.xavier_uniform_(self.edge_encoder.weight)

    def forward(
        self, batch: Dict[str, torch.Tensor], return_embedding: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        atom_state = self.atom_encoder(batch["atoms"])
        rwse_state = self.rwse_encoder(self.rwse_norm(batch["rwse"]))
        node_state = torch.cat((atom_state, rwse_state), dim=-1)
        edge_state = self.edge_encoder(batch["edge_type"])
        for layer in self.layers:
            node_state = layer(node_state, batch["edge_index"], edge_state)
        graph_count = int(batch["num_graphs"].item())
        graph_state = node_state.new_zeros((graph_count, node_state.shape[-1]))
        graph_state.index_add_(0, batch["batch"], node_state)
        logits = self.head(graph_state)
        if logits.shape[-1] == 1:
            logits = logits.squeeze(-1)
        return (logits, graph_state) if return_embedding else logits


def build_model(
    model_name: str, cfg: Dict, rwse_steps: int = 20, num_tasks: int = 1
) -> nn.Module:
    if model_name == "fg_ppgn":
        return FGPPGN(cfg, num_tasks=num_tasks)
    if model_name == "ppgn":
        return PPGN(cfg, num_tasks=num_tasks)
    if model_name == "gin_plus_rwse":
        return GINPlusRWSE(cfg, rwse_steps=rwse_steps, num_tasks=num_tasks)
    raise ValueError(f"Unknown model: {model_name}")


def parameter_count(model: nn.Module) -> Dict[str, int]:
    return {
        "total": sum(parameter.numel() for parameter in model.parameters()),
        "trainable": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
    }
