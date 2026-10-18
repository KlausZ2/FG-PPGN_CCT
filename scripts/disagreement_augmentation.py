"""Disagreement-driven graph augmentation for CA-GNN training.

The graph metric and encoder should agree about how much an augmentation moves
an input.  This module generates several graph candidates per input, selects
the candidate with the largest metric/representation disagreement, and returns
a soft calibration loss for that selected candidate.

All candidate selection is label-free.  Labels are copied only because PyG
``Data`` objects carry them; they are never read by this module.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch


OPERATIONS = ("edge_drop", "edge_add", "node_mask", "feature_noise")


@dataclass
class CandidateBatch:
    """A flattened ``[candidate, graph]`` batch and its graph distances."""

    batch: Batch
    metric_distances: torch.Tensor
    operations: list[str]
    num_candidates: int
    num_graphs: int


def _canonical_edges(data) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    if data.edge_index.numel() == 0:
        return edges
    for source, target in data.edge_index.detach().cpu().t().tolist():
        u, v = int(source), int(target)
        edges.add((u, v) if u <= v else (v, u))
    return edges


def normalized_graph_distance(original, candidate) -> float:
    """Normalized edit/feature distance in ``[0, 1]``.

    Edge distance is Jaccard distance between undirected edge sets.  Feature
    distance is the mean relative row displacement.  Their probabilistic union
    keeps mixed perturbations bounded while equalling the changed fraction for
    one-hot node masking.
    """

    original_edges = _canonical_edges(original)
    candidate_edges = _canonical_edges(candidate)
    union = original_edges | candidate_edges
    edge_distance = (
        float(len(original_edges ^ candidate_edges)) / float(len(union))
        if union
        else 0.0
    )

    feature_distance = 0.0
    original_x = getattr(original, "x", None)
    candidate_x = getattr(candidate, "x", None)
    if original_x is not None and candidate_x is not None and original_x.shape == candidate_x.shape:
        x0 = original_x.detach().float()
        x1 = candidate_x.detach().float()
        if x0.dim() == 1:
            x0 = x0.view(-1, 1)
            x1 = x1.view(-1, 1)
        displacement = torch.linalg.vector_norm(x0 - x1, dim=-1)
        scale = torch.maximum(
            torch.linalg.vector_norm(x0, dim=-1),
            torch.linalg.vector_norm(x1, dim=-1),
        ).clamp_min(1.0e-12)
        feature_distance = float((displacement / scale).clamp(0.0, 1.0).mean().cpu())

    distance = 1.0 - (1.0 - edge_distance) * (1.0 - feature_distance)
    return min(1.0, max(0.0, float(distance)))


def _edge_groups(data) -> dict[tuple[int, int], list[int]]:
    groups: dict[tuple[int, int], list[int]] = {}
    for edge_idx, (source, target) in enumerate(data.edge_index.detach().cpu().t().tolist()):
        u, v = int(source), int(target)
        key = (u, v) if u <= v else (v, u)
        groups.setdefault(key, []).append(edge_idx)
    return groups


def _slice_edge_aligned_attributes(data, keep: torch.Tensor) -> None:
    edge_count = int(keep.numel())
    for key in list(data.keys()):
        if key == "edge_index":
            continue
        value = data[key]
        if (
            data.is_edge_attr(key)
            and torch.is_tensor(value)
            and value.dim() > 0
            and int(value.size(0)) == edge_count
        ):
            data[key] = value[keep]


def _append_edge_aligned_attributes(data, old_edge_count: int, add_count: int) -> None:
    for key in list(data.keys()):
        if key == "edge_index":
            continue
        value = data[key]
        if (
            not data.is_edge_attr(key)
            or not torch.is_tensor(value)
            or value.dim() == 0
            or int(value.size(0)) != old_edge_count
        ):
            continue
        if old_edge_count > 0:
            fill_shape = (add_count, *value.shape[1:])
            fill_value = value.float().mean(dim=0, keepdim=True).expand(fill_shape)
            if not value.is_floating_point():
                fill_value = fill_value.round().to(value.dtype)
            else:
                fill_value = fill_value.to(value.dtype)
        else:
            fill_value = torch.zeros(
                (add_count, *value.shape[1:]),
                dtype=value.dtype,
                device=value.device,
            )
        data[key] = torch.cat([value, fill_value], dim=0)


def _edge_drop(data, strength: float) -> None:
    groups = _edge_groups(data)
    if not groups:
        return
    group_values = list(groups.values())
    drop_count = min(len(group_values), max(1, int(round(strength * len(group_values)))))
    permutation = torch.randperm(len(group_values), device=data.edge_index.device)[:drop_count].cpu().tolist()
    drop_indices = {idx for group_idx in permutation for idx in group_values[int(group_idx)]}
    keep = torch.tensor(
        [idx not in drop_indices for idx in range(int(data.edge_index.size(1)))],
        dtype=torch.bool,
        device=data.edge_index.device,
    )
    _slice_edge_aligned_attributes(data, keep)
    data.edge_index = data.edge_index[:, keep]


def _edge_add(data, strength: float) -> None:
    num_nodes = int(data.num_nodes)
    if num_nodes < 2:
        return
    existing = _canonical_edges(data)
    missing = [
        (u, v)
        for u in range(num_nodes)
        for v in range(u + 1, num_nodes)
        if (u, v) not in existing
    ]
    if not missing:
        return
    reference_count = max(1, len(existing))
    add_undirected = min(len(missing), max(1, int(round(strength * reference_count))))
    chosen_ids = torch.randperm(len(missing), device=data.edge_index.device)[:add_undirected].cpu().tolist()
    chosen = [missing[int(idx)] for idx in chosen_ids]
    added = torch.tensor(
        [(u, v) for u, v in chosen for (u, v) in ((u, v), (v, u))],
        dtype=torch.long,
        device=data.edge_index.device,
    ).t().contiguous()
    old_edge_count = int(data.edge_index.size(1))
    _append_edge_aligned_attributes(data, old_edge_count, int(added.size(1)))
    data.edge_index = torch.cat([data.edge_index, added], dim=1)


def _node_mask(data, strength: float) -> None:
    x = getattr(data, "x", None)
    if x is None or int(x.size(0)) == 0:
        return
    flattened = x.detach().float().view(int(x.size(0)), -1)
    eligible = torch.nonzero(flattened.abs().sum(dim=1) > 1.0e-12, as_tuple=False).flatten()
    if eligible.numel() == 0:
        return
    count = min(int(eligible.numel()), max(1, int(round(strength * int(x.size(0))))))
    chosen = eligible[torch.randperm(int(eligible.numel()), device=x.device)[:count]]
    data.x = x.clone()
    data.x[chosen] = 0


def _feature_noise(data, strength: float) -> None:
    x = getattr(data, "x", None)
    if x is None or int(x.numel()) == 0:
        return
    x_float = x.float()
    nonzero_scale = x_float.abs()[x_float.abs() > 1.0e-12]
    scale = float(nonzero_scale.mean().detach().cpu()) if nonzero_scale.numel() else 1.0
    node_count = int(x_float.size(0))
    changed_count = min(node_count, max(1, int(round(strength * node_count))))
    changed = torch.randperm(node_count, device=x_float.device)[:changed_count]
    # Strength controls the fraction of perturbed nodes.  Keeping the local
    # amplitude fixed avoids a sqrt(feature_dim) blow-up that would otherwise
    # make feature noise dominate edge and node candidates on BZR/PTC_MR.
    noise = torch.zeros_like(x_float)
    noise[changed] = torch.randn_like(x_float[changed]) * max(1.0e-6, 0.1 * scale)
    data.x = x_float + noise


def perturb_graph(data, operation: str, strength: float):
    """Clone and perturb one graph without mutating the input graph."""

    candidate = data.clone()
    candidate.num_nodes = int(data.num_nodes)
    if operation == "edge_drop":
        _edge_drop(candidate, strength)
    elif operation == "edge_add":
        _edge_add(candidate, strength)
    elif operation == "node_mask":
        _node_mask(candidate, strength)
    elif operation == "feature_noise":
        _feature_noise(candidate, strength)
    else:
        raise ValueError(f"unknown disagreement augmentation operation: {operation}")
    return candidate


def generate_disagreement_candidates(
    batch: Batch,
    *,
    num_candidates: int,
    min_strength: float,
    max_strength: float,
) -> CandidateBatch:
    """Generate a mixed-operation candidate pool for every graph in a batch."""

    if num_candidates < 1:
        raise ValueError("num_candidates must be positive")
    min_strength = min(1.0, max(0.0, float(min_strength)))
    max_strength = min(1.0, max(min_strength, float(max_strength)))
    originals = batch.to_data_list()
    candidates = []
    distances: list[float] = []
    operations: list[str] = []
    for candidate_idx in range(int(num_candidates)):
        for graph_idx, original in enumerate(originals):
            operation = OPERATIONS[(candidate_idx + graph_idx) % len(OPERATIONS)]
            strength = min_strength
            if max_strength > min_strength:
                strength += float(torch.rand((), device=original.edge_index.device).cpu()) * (
                    max_strength - min_strength
                )
            candidate = perturb_graph(original, operation, strength)
            candidates.append(candidate)
            distances.append(normalized_graph_distance(original, candidate))
            operations.append(operation)
    metric_distances = torch.tensor(
        distances,
        dtype=torch.float32,
        device=batch.edge_index.device,
    ).view(int(num_candidates), len(originals))
    return CandidateBatch(
        batch=Batch.from_data_list(candidates),
        metric_distances=metric_distances,
        operations=operations,
        num_candidates=int(num_candidates),
        num_graphs=len(originals),
    )


def disagreement_soft_target_loss(
    original_z: torch.Tensor,
    candidate_z: torch.Tensor,
    metric_distances: torch.Tensor,
    *,
    metric_temperature: float,
    operations: list[str] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Select maximum disagreement candidates and regress to a soft target.

    ``phi(d_M) = 1 - exp(-d_M / tau_M)`` maps metric distance to a target
    representation distance.  The representation distance is normalized cosine
    distance, ``d_z = (1 - cos) / 2``.  Selecting by distance disagreement is
    exactly equivalent to selecting by the corresponding similarity mismatch.
    """

    if metric_distances.dim() != 2:
        raise ValueError("metric_distances must have shape [candidates, graphs]")
    candidate_count, graph_count = metric_distances.shape
    if original_z.size(0) != graph_count:
        raise ValueError("original_z and metric_distances disagree on graph count")
    if candidate_z.size(0) != candidate_count * graph_count:
        raise ValueError(
            "candidate_z must be flattened in [candidate, graph] order: "
            f"candidate_z={tuple(candidate_z.shape)}, metric={tuple(metric_distances.shape)}, "
            f"original_z={tuple(original_z.shape)}"
        )

    original_z = F.normalize(original_z, dim=-1)
    candidates = F.normalize(candidate_z, dim=-1).view(candidate_count, graph_count, -1)
    cosine = (candidates * original_z.unsqueeze(0)).sum(dim=-1).clamp(-1.0, 1.0)
    representation_distance = ((1.0 - cosine) * 0.5).clamp(0.0, 1.0)
    tau = max(1.0e-6, float(metric_temperature))
    target_similarity = torch.exp(-metric_distances.clamp(0.0, 1.0) / tau)
    target_distance = 1.0 - target_similarity
    disagreement = (target_distance - representation_distance.detach()).abs()
    selected_candidate = disagreement.argmax(dim=0)
    graph_ids = torch.arange(graph_count, device=original_z.device)
    selected_distance = representation_distance[selected_candidate, graph_ids]
    selected_target_distance = target_distance[selected_candidate, graph_ids]
    selected_metric_distance = metric_distances[selected_candidate, graph_ids]
    signed_mismatch = selected_target_distance - selected_distance.detach()
    hard_negative = signed_mismatch > 1.0e-12
    hard_positive = signed_mismatch < -1.0e-12
    ties = ~(hard_negative | hard_positive)
    loss = F.mse_loss(selected_distance, selected_target_distance)

    metrics = {
        "disagreement_augmentation_loss": float(loss.detach().cpu()),
        "disagreement_augmentation_discrepancy": float(
            disagreement[selected_candidate, graph_ids].mean().detach().cpu()
        ),
        "disagreement_augmentation_metric_distance": float(selected_metric_distance.mean().detach().cpu()),
        "disagreement_augmentation_embedding_distance": float(selected_distance.mean().detach().cpu()),
        "disagreement_augmentation_target_similarity": float(
            (1.0 - selected_target_distance).mean().detach().cpu()
        ),
        # target distance > encoder distance: structurally far but embedded
        # close (the hard-negative end of the disagreement spectrum).
        "disagreement_augmentation_generated_count": float(candidate_count * graph_count),
        "disagreement_augmentation_selected_count": float(graph_count),
        "disagreement_augmentation_hard_negative_count": float(hard_negative.sum().detach().cpu()),
        "disagreement_augmentation_hard_positive_count": float(hard_positive.sum().detach().cpu()),
        "disagreement_augmentation_tie_count": float(ties.sum().detach().cpu()),
        "disagreement_augmentation_hard_negative_fraction": float(hard_negative.float().mean().detach().cpu()),
        "disagreement_augmentation_hard_positive_fraction": float(hard_positive.float().mean().detach().cpu()),
    }
    if operations is not None:
        if len(operations) != candidate_count * graph_count:
            raise ValueError("operations must match the flattened candidate batch")
        selected_flat = (
            selected_candidate.detach().cpu() * graph_count
            + torch.arange(graph_count, dtype=torch.long)
        ).tolist()
        selected_operations = [operations[int(idx)] for idx in selected_flat]
        for operation in OPERATIONS:
            operation_count = float(selected_operations.count(operation))
            metrics[f"disagreement_augmentation_selected_{operation}_count"] = operation_count
            metrics[f"disagreement_augmentation_selected_{operation}_fraction"] = operation_count / float(
                max(1, graph_count)
            )
    return loss, metrics


def disagreement_augmentation_loss(
    model,
    batch: Batch,
    original_z: torch.Tensor,
    *,
    num_candidates: int,
    min_strength: float,
    max_strength: float,
    metric_temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Generate, encode, select, and score disagreement augmentations."""

    candidate_set = generate_disagreement_candidates(
        batch,
        num_candidates=num_candidates,
        min_strength=min_strength,
        max_strength=max_strength,
    )
    _, candidate_z, _ = model(candidate_set.batch)
    return disagreement_soft_target_loss(
        original_z,
        candidate_z,
        candidate_set.metric_distances,
        metric_temperature=metric_temperature,
        operations=candidate_set.operations,
    )
