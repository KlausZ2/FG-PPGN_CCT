"""BREC-only FG-PPGN whose groups are random 3--5-node subsets.

This module deliberately does not change the molecule FG-PPGN implementation
in :mod:`molecule_gnn.models`. Its three group types mean sizes 3, 4, and 5;
they are not chemical functional-group types.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import nn

from .models import (
    PPGNLayer,
    PairGraphClassifier,
    PairInitializer,
    PointMLP,
    build_model,
)


RANDOM_GROUP_SIZES = (3, 4, 5)


class BRECRandomGroupPPGNLayer(nn.Module):
    """One PPGN layer plus BREC-only random-group message passing."""

    def __init__(self, cfg: Dict):
        super().__init__()
        pair_dim = int(cfg["pair_dim"])
        depth = int(cfg["pair_mlp_depth"])
        dropout = float(cfg["dropout"])
        phi_dim = int(cfg["group_phi_dim"])
        group_dim = int(cfg["group_dim"])
        type_dim = int(cfg["group_type_dim"])
        self.ppgn = PPGNLayer(
            pair_dim,
            int(cfg["message_dim"]),
            depth,
            dropout,
        )
        self.phi = PointMLP(pair_dim, phi_dim, depth, dropout)
        self.type_embedding = nn.Embedding(len(RANDOM_GROUP_SIZES), type_dim)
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
        self,
        pair_state: torch.Tensor,
        pair_mask: torch.Tensor,
        batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        backbone = self.ppgn(pair_state, pair_mask)
        group_count = int(batch["group_type"].numel())
        if group_count == 0:
            zero = sum(
                parameter.sum() * 0.0
                for name, parameter in self.named_parameters()
                if not name.startswith("ppgn.")
            )
            return backbone + zero
        if int(batch["group_type"].min()) < 0 or int(batch["group_type"].max()) >= len(
            RANDOM_GROUP_SIZES
        ):
            raise ValueError("BREC random-group type must encode size 3, 4, or 5")

        batch_size, num_nodes, _, _ = pair_state.shape
        pair_phi = self.phi(pair_state).reshape(
            -1, self.phi.network[-1].out_features
        )
        selected_phi = pair_phi[batch["group_pair_flat"]]
        pooled = selected_phi.new_zeros((group_count, selected_phi.shape[-1]))
        pooled.index_add_(0, batch["group_pair_group"], selected_phi)
        type_state = self.type_embedding(batch["group_type"])
        sizes = batch["group_size"].to(pair_state.dtype).unsqueeze(-1)
        group_state = self.rho(torch.cat((pooled, type_state, sizes), dim=-1))

        max_groups = int(batch["max_groups"].item())
        padded = group_state.new_zeros((batch_size, max_groups, self.group_dim))
        group_mask = torch.zeros(
            (batch_size, max_groups),
            dtype=torch.bool,
            device=pair_state.device,
        )
        padded[batch["group_batch"], batch["group_slot"]] = group_state
        group_mask[batch["group_batch"], batch["group_slot"]] = True
        query = self.q_projection(padded)
        key = self.k_projection(padded)
        value = self.v_projection(padded)
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(
            self.group_dim
        )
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
        pair_messages.index_add_(
            0,
            batch["group_pair_flat"],
            selected_messages,
        )
        pair_messages = pair_messages.reshape_as(pair_state)
        output = backbone + self.lambda_group * pair_messages
        return output * pair_mask.unsqueeze(-1)


class BRECRandomGroupFGPPGN(nn.Module):
    """Experiment-only FG-PPGN for random BREC node groups."""

    model_name = "fg_ppgn"

    def __init__(self, cfg: Dict, num_tasks: int = 1):
        super().__init__()
        self.cfg = dict(cfg)
        pair_dim = int(cfg["pair_dim"])
        self.initializer = PairInitializer(pair_dim, float(cfg["dropout"]))
        self.layers = nn.ModuleList(
            BRECRandomGroupPPGNLayer(cfg)
            for _ in range(int(cfg["pair_layers"]))
        )
        self.head = PairGraphClassifier(
            pair_dim,
            float(cfg["dropout"]),
            num_tasks=num_tasks,
        )

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_embedding: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        pair_state, pair_mask = self.initializer(
            batch["atoms"],
            batch["relation"],
            batch["node_mask"],
        )
        for layer in self.layers:
            pair_state = layer(pair_state, pair_mask, batch)
        logits, graph_state = self.head(pair_state)
        return (logits, graph_state) if return_embedding else logits


def build_brec_model(
    model_name: str,
    cfg: Dict,
    rwse_steps: int = 20,
    num_tasks: int = 1,
) -> nn.Module:
    """Build the experiment-only FG model or an unchanged baseline model."""

    if model_name == "fg_ppgn":
        return BRECRandomGroupFGPPGN(cfg, num_tasks=num_tasks)
    return build_model(
        model_name,
        cfg,
        rwse_steps=rwse_steps,
        num_tasks=num_tasks,
    )
