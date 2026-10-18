"""Class-biased node-addition candidates mined as WL/GNN hard negatives.

The sampler is deliberately fold-local: node-label frequencies are estimated
from training graphs only.  A candidate adds nodes and undirected edges, with
every added edge incident to at least one new node. Candidate mining evaluates
exact 1-WL and exact 2-WL together, fuses their histogram cosine similarities
with the anchor class's WL scalars, and keeps a view only when its GNN
similarity is high while the fused WL similarity is low.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch


@dataclass(frozen=True)
class NodeLabelSamplingTable:
    """Feature-row templates and fold-local class-conditional probabilities."""

    templates: torch.Tensor
    global_probabilities: torch.Tensor
    class_probabilities: dict[int, torch.Tensor]


@dataclass
class NodeAdditionCandidates:
    """Candidate-major augmented batch and metadata for eligible anchors."""

    batch: Batch
    anchor_indices: torch.Tensor
    wl_similarities: torch.Tensor
    wl1_similarities: torch.Tensor
    wl2_similarities: torch.Tensor
    wl1_weights: torch.Tensor
    wl2_weights: torch.Tensor
    wl_evaluated: torch.Tensor
    actual_edge_ratios: torch.Tensor
    added_nodes: torch.Tensor
    added_edges: torch.Tensor
    num_candidates: int


@dataclass
class CrossClassNodeAdditionCandidates:
    """Generated views of batch-local, different-class hard negatives."""

    batch: Batch
    anchor_indices: torch.Tensor
    negative_indices: torch.Tensor
    pair_informativeness: torch.Tensor
    target_wl_similarities: torch.Tensor
    anchor_wl_similarities: torch.Tensor
    target_wl1_similarities: torch.Tensor
    target_wl2_similarities: torch.Tensor
    anchor_wl1_similarities: torch.Tensor
    anchor_wl2_similarities: torch.Tensor
    wl1_weights: torch.Tensor
    wl2_weights: torch.Tensor
    wl_evaluated: torch.Tensor
    actual_edge_ratios: torch.Tensor
    added_nodes: torch.Tensor
    added_edges: torch.Tensor
    num_candidates: int


@dataclass(frozen=True)
class ValidationGradientReference:
    """Detached validation gradient over parameters shared by both objectives."""

    parameters: tuple[torch.nn.Parameter, ...]
    gradients: tuple[torch.Tensor, ...]
    norm: float
    examples: int


def validation_alignment_parameters(
    model,
    *,
    scope: str = "encoder",
) -> tuple[torch.nn.Parameter, ...]:
    """Select parameters shared by classification and node-negative losses.

    The classifier is absent from the node-negative objective and the
    projector is absent from validation cross-entropy, so including either
    head in the cosine denominator would artificially shrink alignment.  The
    default therefore uses the complete shared encoder.  ``last_encoder`` is
    provided as a cheaper diagnostic approximation.
    """

    if scope not in {"encoder", "last_encoder"}:
        raise ValueError(f"unknown validation-gradient scope: {scope}")
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and not name.startswith("classifier.")
        and not name.startswith("projector.")
    ]
    if scope == "last_encoder" and hasattr(model, "convs") and len(model.convs) > 0:
        last = len(model.convs) - 1
        prefixes = (f"convs.{last}.", f"norms.{last}.")
        narrowed = [(name, parameter) for name, parameter in named if name.startswith(prefixes)]
        if narrowed:
            named = narrowed
    parameters = tuple(parameter for _, parameter in named)
    if not parameters:
        raise ValueError("validation-gradient alignment found no shared encoder parameters")
    return parameters


def compute_validation_gradient_reference(
    model,
    validation_batches: Iterable[Batch],
    *,
    device: torch.device,
    scope: str = "encoder",
) -> ValidationGradientReference | None:
    """Compute one full-validation CE gradient at the current model state.

    The detached reference is refreshed once per epoch. Gradients are summed
    with ``reduction='sum'`` and normalized by the number of validation graphs,
    making the result independent of validation batching.
    """

    parameters = validation_alignment_parameters(model, scope=scope)
    accumulators = [torch.zeros_like(parameter) for parameter in parameters]
    examples = 0
    was_training = model.training
    model.eval()
    try:
        for batch in validation_batches:
            batch = batch.to(device)
            logits, _, _ = model(batch)
            labels = batch.y.view(-1).long()
            if labels.numel() == 0:
                continue
            validation_loss = F.cross_entropy(logits, labels, reduction="sum")
            gradients = torch.autograd.grad(
                validation_loss,
                parameters,
                allow_unused=True,
            )
            for accumulator, gradient in zip(accumulators, gradients):
                if gradient is not None:
                    accumulator.add_(gradient.detach())
            examples += int(labels.numel())
    finally:
        model.train(was_training)
    if examples == 0:
        return None
    gradients = tuple(accumulator.div(float(examples)) for accumulator in accumulators)
    squared_norm = sum(float(gradient.double().square().sum().cpu()) for gradient in gradients)
    return ValidationGradientReference(
        parameters=parameters,
        gradients=gradients,
        norm=math.sqrt(max(0.0, squared_norm)),
        examples=examples,
    )


def _gradient_alignment_cosine(
    loss: torch.Tensor,
    reference: ValidationGradientReference,
) -> torch.Tensor:
    """Cosine between one candidate-loss gradient and validation CE gradient."""

    candidate_gradients = torch.autograd.grad(
        loss,
        reference.parameters,
        retain_graph=True,
        allow_unused=True,
    )
    dot = loss.new_zeros(())
    candidate_squared_norm = loss.new_zeros(())
    for candidate, validation in zip(candidate_gradients, reference.gradients):
        if candidate is None:
            continue
        validation = validation.to(device=candidate.device, dtype=candidate.dtype)
        dot = dot + (candidate * validation).sum()
        candidate_squared_norm = candidate_squared_norm + candidate.square().sum()
    denominator = candidate_squared_norm.sqrt() * float(reference.norm)
    if float(denominator.detach().cpu()) <= 1.0e-12:
        return loss.new_tensor(-1.0)
    return (dot / denominator).clamp(-1.0, 1.0).detach()


def _feature_key(row: torch.Tensor) -> tuple[float, ...]:
    return tuple(float(value) for value in row.detach().float().cpu().reshape(-1).tolist())


def build_node_label_sampling_table(
    graphs: list,
    *,
    class_bias: float = 0.8,
) -> NodeLabelSamplingTable:
    """Estimate ``bias*p(label|class) + (1-bias)*p(label)`` from training graphs."""

    if not graphs:
        raise ValueError("at least one training graph is required")
    class_bias = min(1.0, max(0.0, float(class_bias)))
    global_counts: Counter[tuple[float, ...]] = Counter()
    class_counts: dict[int, Counter[tuple[float, ...]]] = {}
    first_x = getattr(graphs[0], "x", None)
    if first_x is None:
        raise ValueError("node-addition sampling requires node features/labels")

    for graph in graphs:
        x = getattr(graph, "x", None)
        if x is None or x.dim() != 2 or int(x.size(1)) != int(first_x.size(1)):
            raise ValueError("all training graphs must have compatible rank-2 node features")
        label = int(graph.y.view(-1)[0].item())
        per_class = class_counts.setdefault(label, Counter())
        for row in x:
            key = _feature_key(row)
            global_counts[key] += 1
            per_class[key] += 1

    keys = sorted(global_counts)
    templates = torch.tensor(keys, dtype=first_x.dtype, device=first_x.device)
    global_probabilities = torch.tensor(
        [global_counts[key] for key in keys], dtype=torch.float32, device=first_x.device
    )
    global_probabilities /= global_probabilities.sum()
    class_probabilities: dict[int, torch.Tensor] = {}
    for label, counts in class_counts.items():
        conditional = torch.tensor(
            [counts[key] for key in keys], dtype=torch.float32, device=first_x.device
        )
        conditional /= conditional.sum().clamp_min(1.0)
        probabilities = class_bias * conditional + (1.0 - class_bias) * global_probabilities
        class_probabilities[int(label)] = probabilities / probabilities.sum()
    return NodeLabelSamplingTable(
        templates=templates,
        global_probabilities=global_probabilities,
        class_probabilities=class_probabilities,
    )


def build_class_pair_wl_separability(
    kernels: torch.Tensor,
    labels: torch.Tensor,
    train_indices: Iterable[int],
) -> torch.Tensor:
    """Estimate fold-local WL separability for every ordered class pair.

    For each WL order and class pair, the score compares the average of the
    two within-class similarities with their cross-class similarity.  Scores
    are normalized by the remaining distance to one and clipped to ``[0, 1]``.
    Only training-fold rows and labels are consulted.
    """

    if kernels.dim() != 3:
        raise ValueError("kernels must have shape [orders, graphs, graphs]")
    indices = torch.as_tensor(list(train_indices), dtype=torch.long, device=kernels.device)
    labels = labels.to(device=kernels.device, dtype=torch.long).view(-1)
    if indices.numel() == 0:
        raise ValueError("at least one training index is required")
    if int(labels.numel()) != int(kernels.size(1)):
        raise ValueError("labels and kernels must describe the same graphs")
    fold_labels = labels[indices]
    num_classes = int(labels.max().item()) + 1
    num_orders = int(kernels.size(0))
    result = kernels.new_zeros((num_classes, num_classes, num_orders))
    fold_kernels = kernels[:, indices][:, :, indices]
    for left_label in range(num_classes):
        left = torch.nonzero(fold_labels == left_label, as_tuple=False).view(-1)
        if left.numel() < 2:
            continue
        left_values = fold_kernels[:, left][:, :, left]
        left_off_diagonal = ~torch.eye(
            int(left.numel()), dtype=torch.bool, device=kernels.device
        )
        left_mean = left_values[:, left_off_diagonal].mean(dim=1)
        for right_label in range(left_label + 1, num_classes):
            right = torch.nonzero(fold_labels == right_label, as_tuple=False).view(-1)
            if right.numel() < 2:
                continue
            right_values = fold_kernels[:, right][:, :, right]
            right_off_diagonal = ~torch.eye(
                int(right.numel()), dtype=torch.bool, device=kernels.device
            )
            right_mean = right_values[:, right_off_diagonal].mean(dim=1)
            cross_mean = fold_kernels[:, left][:, :, right].mean(dim=(1, 2))
            within_mean = 0.5 * (left_mean + right_mean)
            score = ((within_mean - cross_mean) / (1.0 - cross_mean).clamp_min(1.0e-12))
            score = score.clamp(0.0, 1.0)
            result[left_label, right_label] = score
            result[right_label, left_label] = score
    return result


def _canonical_edges(data) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for source, target in data.edge_index.detach().cpu().t().tolist():
        u, v = int(source), int(target)
        if u == v:
            continue
        edges.add((u, v) if u < v else (v, u))
    return edges


def _append_edge_attributes(data, old_edge_count: int, add_count: int) -> None:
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
        if old_edge_count:
            fill = value.float().mean(dim=0, keepdim=True).expand(add_count, *value.shape[1:])
            fill = fill.round().to(value.dtype) if not value.is_floating_point() else fill.to(value.dtype)
        else:
            fill = torch.zeros(
                (add_count, *value.shape[1:]), dtype=value.dtype, device=value.device
            )
        data[key] = torch.cat([value, fill], dim=0)


def add_labeled_nodes(
    data,
    *,
    edge_ratio: float,
    sampling_table: NodeLabelSamplingTable,
):
    """Clone a graph and add labeled nodes plus a ratio-controlled edge budget.

    ``edge_ratio`` means ``new undirected node-incident edges / original
    undirected edges``.  Rounding gives the nearest feasible positive integer.
    """

    edge_ratio = max(0.0, float(edge_ratio))
    candidate = data.clone()
    original_nodes = int(data.num_nodes)
    original_edges = _canonical_edges(data)
    reference_edges = max(1, len(original_edges))
    edge_budget = max(1, int(round(edge_ratio * reference_edges)))
    requested_nodes = max(1, int(round(edge_ratio * max(1, original_nodes))))
    new_node_count = min(edge_budget, requested_nodes)

    label = int(data.y.view(-1)[0].item())
    probabilities = sampling_table.class_probabilities.get(
        label, sampling_table.global_probabilities
    ).to(data.x.device)
    templates = sampling_table.templates.to(data.x.device)
    sampled_ids = torch.multinomial(probabilities, new_node_count, replacement=True)
    candidate.x = torch.cat([data.x, templates[sampled_ids].to(data.x.dtype)], dim=0)
    candidate.num_nodes = original_nodes + new_node_count

    chosen: set[tuple[int, int]] = set()
    # First attach every new node, so no generated node is isolated.
    for offset in range(new_node_count):
        new_node = original_nodes + offset
        other = int(torch.randint(original_nodes, (1,), device=data.edge_index.device).item())
        chosen.add((other, new_node) if other < new_node else (new_node, other))

    possible = [
        (u, v)
        for u in range(original_nodes + new_node_count)
        for v in range(max(original_nodes, u + 1), original_nodes + new_node_count)
        if u != v and (u, v) not in original_edges and (u, v) not in chosen
    ]
    remaining = min(edge_budget - len(chosen), len(possible))
    if remaining > 0:
        order = torch.randperm(len(possible), device=data.edge_index.device)[:remaining].cpu().tolist()
        chosen.update(possible[int(index)] for index in order)

    added_pairs = sorted(chosen)
    added = torch.tensor(
        [(u, v) for u, v in added_pairs for (u, v) in ((u, v), (v, u))],
        dtype=torch.long,
        device=data.edge_index.device,
    ).t().contiguous()
    old_edge_count = int(data.edge_index.size(1))
    _append_edge_attributes(candidate, old_edge_count, int(added.size(1)))
    candidate.edge_index = torch.cat([data.edge_index, added], dim=1)
    actual_ratio = float(len(added_pairs)) / float(reference_edges)
    return candidate, new_node_count, len(added_pairs), actual_ratio


def _digest(parts: list[bytes]) -> bytes:
    state = hashlib.blake2b(digest_size=16)
    for part in parts:
        state.update(len(part).to_bytes(4, "little"))
        state.update(part)
    return state.digest()


def wl_histogram(data, iterations: int) -> Counter[tuple[int, bytes]]:
    """Compute an exact-comparison 1-WL count histogram with stable digests."""

    num_nodes = int(data.num_nodes)
    x = data.x.detach().float().cpu().contiguous()
    adjacency: list[list[int]] = [[] for _ in range(num_nodes)]
    for source, target in data.edge_index.detach().cpu().t().tolist():
        u, v = int(source), int(target)
        if u != v:
            adjacency[u].append(v)
    colors = [hashlib.blake2b(x[node].numpy().tobytes(), digest_size=16).digest() for node in range(num_nodes)]
    histogram: Counter[tuple[int, bytes]] = Counter((0, color) for color in colors)
    for depth in range(1, max(0, int(iterations)) + 1):
        colors = [
            _digest([colors[node], *sorted(colors[neighbor] for neighbor in adjacency[node])])
            for node in range(num_nodes)
        ]
        histogram.update((depth, color) for color in colors)
    return histogram


def wl2_histogram(data, iterations: int) -> Counter[tuple[int, bytes]]:
    """Compute an exact-comparison 2-WL histogram over ordered node pairs.

    Initial pair colors encode both endpoint labels plus equality/adjacency.
    Each refinement hashes the current pair color together with the multiset
    ``{(c(u,w), c(w,v)) : w in V}``, matching the exact 2-WL feature builder
    used by the context model. Stable digests make colors comparable when the
    original and generated graph are evaluated separately.
    """

    num_nodes = int(data.num_nodes)
    x = data.x.detach().float().cpu().contiguous()
    labels = [
        hashlib.blake2b(x[node].numpy().tobytes(), digest_size=16).digest()
        for node in range(num_nodes)
    ]
    adjacency: list[set[int]] = [set() for _ in range(num_nodes)]
    for source, target in data.edge_index.detach().cpu().t().tolist():
        u, v = int(source), int(target)
        if u != v:
            adjacency[u].add(v)

    colors = {
        (u, v): _digest(
            [
                b"2wl-initial",
                labels[u],
                labels[v],
                bytes((1 if u == v else 2 if v in adjacency[u] else 3,)),
            ]
        )
        for u in range(num_nodes)
        for v in range(num_nodes)
    }
    histogram: Counter[tuple[int, bytes]] = Counter((0, color) for color in colors.values())
    nodes = range(num_nodes)
    for depth in range(1, max(0, int(iterations)) + 1):
        next_colors = {}
        for u in nodes:
            for v in nodes:
                paired_colors = sorted(
                    _digest([colors[(u, w)], colors[(w, v)]]) for w in nodes
                )
                next_colors[(u, v)] = _digest(
                    [b"2wl-refine", colors[(u, v)], *paired_colors]
                )
        colors = next_colors
        histogram.update((depth, color) for color in colors.values())
    return histogram


def wl2_histogram_similarity(
    left, right, iterations: int, pair_mode: str = "ordered"
) -> float:
    """Exact cumulative 2-WL histogram cosine for one graph pair.

    Colors are compressed jointly across the two graphs, avoiding hash
    collisions and matching the repository's exact 2-WL implementation. The
    cumulative histogram includes depths 0..``iterations``; terminal-only
    2-WL is degenerate for node addition because the changed graph order alters
    every refined pair signature.

    Unordered mode retains the diagonal and counts each pair once, with
    symmetric endpoint labels and replacement messages. Integer encoding and
    row sorting below compute the exact same multiset as the dictionary
    implementation, while avoiding Python's cubic inner loop during mining.
    """
    if pair_mode not in {"ordered", "unordered"}:
        raise ValueError(f"unknown 2-WL pair mode: {pair_mode}")
    unordered = pair_mode == "unordered"

    def graph_parts(data):
        count = int(data.num_nodes)
        x = data.x.detach().float().cpu().contiguous()
        labels = [x[node].numpy().tobytes() for node in range(count)]
        adjacency: list[set[int]] = [set() for _ in range(count)]
        for source, target in data.edge_index.detach().cpu().t().tolist():
            u, v = int(source), int(target)
            if u != v:
                adjacency[u].add(v)
        return count, labels, adjacency

    parts = [graph_parts(left), graph_parts(right)]
    mapping = {}
    colors = []
    features = []
    for count, labels, adjacency in parts:
        graph_colors = np.empty((count, count), dtype=np.int64)
        feature = Counter()
        for u in range(count):
            for v in range(u if unordered else 0, count):
                endpoints = (labels[u], labels[v])
                if unordered:
                    endpoints = tuple(sorted(endpoints))
                signature = (*endpoints, u == v, v in adjacency[u])
                color = mapping.setdefault(signature, len(mapping))
                graph_colors[u, v] = color
                if unordered:
                    graph_colors[v, u] = color
                feature[(0, color)] += 1
        colors.append(graph_colors)
        features.append(feature)

    for depth in range(1, max(0, int(iterations)) + 1):
        radix = len(mapping)
        mapping = {}
        next_colors = []
        for graph_index, (count, _, _) in enumerate(parts):
            old = colors[graph_index]
            refined = np.empty_like(old)
            for u in range(count):
                first_v = u if unordered else 0
                left_colors, right_colors = old[u][None, :], old[:, first_v:].T
                if unordered:
                    messages = np.minimum(left_colors, right_colors) * radix + np.maximum(left_colors, right_colors)
                else:
                    messages = left_colors * radix + right_colors
                messages.sort(axis=1)
                for offset, v in enumerate(range(first_v, count)):
                    signature = (int(old[u, v]), tuple(messages[offset].tolist()))
                    color = mapping.setdefault(signature, len(mapping))
                    refined[u, v] = color
                    if unordered:
                        refined[v, u] = color
                    features[graph_index][(depth, color)] += 1
            next_colors.append(refined)
        colors = next_colors
    return histogram_cosine(features[0], features[1])


def histogram_cosine(
    left: Counter[tuple[int, bytes]],
    right: Counter[tuple[int, bytes]],
) -> float:
    dot = sum(float(count) * float(right.get(key, 0)) for key, count in left.items())
    left_norm = math.sqrt(sum(float(count) ** 2 for count in left.values()))
    right_norm = math.sqrt(sum(float(count) ** 2 for count in right.values()))
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return min(1.0, max(0.0, dot / (left_norm * right_norm)))


def _terminal_histogram(
    histogram: Counter[tuple[int, bytes]], iterations: int
) -> Counter[tuple[int, bytes]]:
    terminal = max(0, int(iterations))
    return Counter({key: count for key, count in histogram.items() if key[0] == terminal})


def generate_node_addition_candidates(
    batch: Batch,
    *,
    sampling_table: NodeLabelSamplingTable,
    class_informativeness: torch.Tensor,
    class_wl_scalers: torch.Tensor,
    informative_threshold: float,
    edge_ratio: float,
    num_candidates: int,
    wl_iterations: int,
    wl2_iterations: int,
    wl2_pair_mode: str = "ordered",
    max_wl_candidates_per_anchor: int = 0,
    max_wl_anchors_per_batch: int = 0,
) -> NodeAdditionCandidates | None:
    """Generate candidates and evaluate 1-WL/2-WL simultaneously.

    The two similarities are combined using the anchor class's normalized WL
    scalers. Optional candidate and anchor budgets limit expensive joint
    evaluations; unevaluated candidates are explicitly invalid and cannot pass
    mining. Anchor subsampling is redrawn from PyTorch's seeded RNG on every
    call, so a bounded run still covers different training graphs over time.
    """

    if num_candidates < 1:
        raise ValueError("num_candidates must be positive")
    if class_wl_scalers.dim() != 2 or int(class_wl_scalers.size(1)) < 2:
        raise ValueError("joint node-add mining requires separate 1-WL and 2-WL class scalers")
    originals = batch.to_data_list()
    eligible = [
        index
        for index, graph in enumerate(originals)
        if int(graph.y.view(-1)[0]) < int(class_informativeness.numel())
        and float(class_informativeness[int(graph.y.view(-1)[0])].detach().cpu())
        >= float(informative_threshold)
    ]
    if not eligible:
        return None

    anchor_evaluation_limit = len(eligible)
    if int(max_wl_anchors_per_batch) > 0:
        anchor_evaluation_limit = min(
            anchor_evaluation_limit, int(max_wl_anchors_per_batch)
        )
    if anchor_evaluation_limit < len(eligible):
        evaluated_anchor_positions = set(
            int(position)
            for position in torch.randperm(len(eligible))[:anchor_evaluation_limit].tolist()
        )
    else:
        evaluated_anchor_positions = set(range(len(eligible)))
    evaluated_anchor_indices = {
        eligible[position] for position in evaluated_anchor_positions
    }
    original_wl1_histograms = {
        index: _terminal_histogram(wl_histogram(originals[index], wl_iterations), wl_iterations)
        for index in evaluated_anchor_indices
    }
    candidates = []
    similarities: list[float] = []
    wl1_similarities: list[float] = []
    wl2_similarities: list[float] = []
    wl1_weights: list[float] = []
    wl2_weights: list[float] = []
    evaluated: list[bool] = []
    ratios: list[float] = []
    node_counts: list[int] = []
    edge_counts: list[int] = []
    evaluation_limit = int(num_candidates)
    if int(max_wl_candidates_per_anchor) > 0:
        evaluation_limit = min(evaluation_limit, int(max_wl_candidates_per_anchor))
    for candidate_id in range(int(num_candidates)):
        for anchor_position, index in enumerate(eligible):
            candidate, nodes, edges, actual_ratio = add_labeled_nodes(
                originals[index], edge_ratio=edge_ratio, sampling_table=sampling_table
            )
            candidates.append(candidate)
            label = int(originals[index].y.view(-1)[0].item())
            raw_weights = class_wl_scalers[label, :2].detach().float().cpu().clamp_min(0.0)
            weight_sum = float(raw_weights.sum())
            should_evaluate = (
                candidate_id < evaluation_limit
                and anchor_position in evaluated_anchor_positions
                and weight_sum > 1.0e-12
            )
            if should_evaluate:
                weight_1wl = float(raw_weights[0] / weight_sum)
                weight_2wl = float(raw_weights[1] / weight_sum)
                wl1_similarity = histogram_cosine(
                    original_wl1_histograms[index],
                    _terminal_histogram(
                        wl_histogram(candidate, wl_iterations), wl_iterations
                    ),
                )
                wl2_similarity = wl2_histogram_similarity(
                    originals[index], candidate, wl2_iterations, pair_mode=wl2_pair_mode
                )
                similarity = weight_1wl * wl1_similarity + weight_2wl * wl2_similarity
            else:
                # Safe failure: exhausting the evaluation budget must never
                # turn missing 2-WL evidence into an accepted negative.
                weight_1wl = 0.0
                weight_2wl = 0.0
                wl1_similarity = 1.0
                wl2_similarity = 1.0
                similarity = 1.0
            similarities.append(similarity)
            wl1_similarities.append(wl1_similarity)
            wl2_similarities.append(wl2_similarity)
            wl1_weights.append(weight_1wl)
            wl2_weights.append(weight_2wl)
            evaluated.append(should_evaluate)
            ratios.append(actual_ratio)
            node_counts.append(nodes)
            edge_counts.append(edges)

    device = batch.edge_index.device
    shape = (int(num_candidates), len(eligible))
    return NodeAdditionCandidates(
        batch=Batch.from_data_list(candidates),
        anchor_indices=torch.tensor(eligible, dtype=torch.long, device=device),
        wl_similarities=torch.tensor(
            similarities, dtype=torch.float32, device=device
        ).view(shape),
        wl1_similarities=torch.tensor(
            wl1_similarities, dtype=torch.float32, device=device
        ).view(shape),
        wl2_similarities=torch.tensor(
            wl2_similarities, dtype=torch.float32, device=device
        ).view(shape),
        wl1_weights=torch.tensor(
            wl1_weights, dtype=torch.float32, device=device
        ).view(shape),
        wl2_weights=torch.tensor(
            wl2_weights, dtype=torch.float32, device=device
        ).view(shape),
        wl_evaluated=torch.tensor(evaluated, dtype=torch.bool, device=device).view(shape),
        actual_edge_ratios=torch.tensor(ratios, dtype=torch.float32, device=device).view(shape),
        added_nodes=torch.tensor(node_counts, dtype=torch.float32, device=device).view(shape),
        added_edges=torch.tensor(edge_counts, dtype=torch.float32, device=device).view(shape),
        num_candidates=int(num_candidates),
    )


def generate_cross_class_node_addition_candidates(
    batch: Batch,
    original_z: torch.Tensor,
    *,
    sampling_table: NodeLabelSamplingTable,
    class_pair_wl_separability: torch.Tensor,
    informative_threshold: float,
    edge_ratio: float,
    num_candidates: int,
    wl_iterations: int,
    wl2_iterations: int,
    wl2_pair_mode: str = "ordered",
    max_wl_candidates_per_anchor: int = 0,
    max_wl_anchors_per_batch: int = 0,
) -> CrossClassNodeAdditionCandidates | None:
    """Perturb each anchor's closest eligible different-class batch graph.

    Eligibility is determined by fold-local class-pair WL separability.  New
    nodes are sampled using the selected hard negative's class distribution.
    Exact WL similarities are then measured both to that source negative and
    to the anchor so the downstream miner can enforce both semantic checks.
    """

    if num_candidates < 1:
        raise ValueError("num_candidates must be positive")
    if class_pair_wl_separability.dim() != 3 or int(
        class_pair_wl_separability.size(2)
    ) < 2:
        raise ValueError(
            "cross-class node-add mining requires pairwise 1-WL and 2-WL separability"
        )
    originals = batch.to_data_list()
    labels = batch.y.view(-1).long()
    normalized_z = F.normalize(original_z.detach(), dim=-1)
    embedding_similarity = normalized_z @ normalized_z.t()
    pair_scores = class_pair_wl_separability[labels[:, None], labels[None, :], :2]
    pair_informativeness = pair_scores.max(dim=-1).values
    valid_pair = (labels[:, None] != labels[None, :]) & (
        pair_informativeness >= float(informative_threshold)
    )
    ranked_similarity = embedding_similarity.masked_fill(~valid_pair, float("-inf"))
    has_negative = valid_pair.any(dim=1)
    eligible = torch.nonzero(has_negative, as_tuple=False).view(-1).tolist()
    if not eligible:
        return None

    anchor_evaluation_limit = len(eligible)
    if int(max_wl_anchors_per_batch) > 0:
        anchor_evaluation_limit = min(
            anchor_evaluation_limit, int(max_wl_anchors_per_batch)
        )
    if anchor_evaluation_limit < len(eligible):
        evaluated_anchor_positions = set(
            int(position)
            for position in torch.randperm(len(eligible))[:anchor_evaluation_limit].tolist()
        )
    else:
        evaluated_anchor_positions = set(range(len(eligible)))

    negative_indices_tensor = ranked_similarity.argmax(dim=1)
    negative_indices = [int(negative_indices_tensor[index].item()) for index in eligible]
    pair_weights = torch.stack(
        [
            class_pair_wl_separability[
                int(labels[anchor].item()), int(labels[negative].item()), :2
            ]
            for anchor, negative in zip(eligible, negative_indices)
        ]
    ).detach().float().cpu()
    pair_information = pair_weights.max(dim=1).values

    evaluated_graph_indices = {
        graph_index
        for position in evaluated_anchor_positions
        for graph_index in (eligible[position], negative_indices[position])
    }
    original_wl1_histograms = {
        index: _terminal_histogram(wl_histogram(originals[index], wl_iterations), wl_iterations)
        for index in evaluated_graph_indices
    }
    candidates = []
    target_similarities: list[float] = []
    anchor_similarities: list[float] = []
    target_wl1_similarities: list[float] = []
    target_wl2_similarities: list[float] = []
    anchor_wl1_similarities: list[float] = []
    anchor_wl2_similarities: list[float] = []
    wl1_weights: list[float] = []
    wl2_weights: list[float] = []
    evaluated: list[bool] = []
    ratios: list[float] = []
    node_counts: list[int] = []
    edge_counts: list[int] = []
    evaluation_limit = int(num_candidates)
    if int(max_wl_candidates_per_anchor) > 0:
        evaluation_limit = min(evaluation_limit, int(max_wl_candidates_per_anchor))

    for candidate_id in range(int(num_candidates)):
        for anchor_position, (anchor_index, negative_index) in enumerate(
            zip(eligible, negative_indices)
        ):
            candidate, nodes, edges, actual_ratio = add_labeled_nodes(
                originals[negative_index],
                edge_ratio=edge_ratio,
                sampling_table=sampling_table,
            )
            candidates.append(candidate)
            raw_weights = pair_weights[anchor_position].clamp_min(0.0)
            weight_sum = float(raw_weights.sum())
            should_evaluate = (
                candidate_id < evaluation_limit
                and anchor_position in evaluated_anchor_positions
                and weight_sum > 1.0e-12
            )
            if should_evaluate:
                weight_1wl = float(raw_weights[0] / weight_sum)
                weight_2wl = float(raw_weights[1] / weight_sum)
                candidate_wl1 = _terminal_histogram(
                    wl_histogram(candidate, wl_iterations), wl_iterations
                )
                target_wl1 = histogram_cosine(
                    original_wl1_histograms[negative_index], candidate_wl1
                )
                anchor_wl1 = histogram_cosine(
                    original_wl1_histograms[anchor_index], candidate_wl1
                )
                target_wl2 = wl2_histogram_similarity(
                    originals[negative_index],
                    candidate,
                    wl2_iterations,
                    pair_mode=wl2_pair_mode,
                )
                anchor_wl2 = wl2_histogram_similarity(
                    originals[anchor_index],
                    candidate,
                    wl2_iterations,
                    pair_mode=wl2_pair_mode,
                )
                target_similarity = weight_1wl * target_wl1 + weight_2wl * target_wl2
                anchor_similarity = weight_1wl * anchor_wl1 + weight_2wl * anchor_wl2
            else:
                # Fail closed: unevaluated candidates cannot satisfy either WL gate.
                weight_1wl = 0.0
                weight_2wl = 0.0
                target_wl1 = 0.0
                target_wl2 = 0.0
                anchor_wl1 = 1.0
                anchor_wl2 = 1.0
                target_similarity = 0.0
                anchor_similarity = 1.0
            target_similarities.append(target_similarity)
            anchor_similarities.append(anchor_similarity)
            target_wl1_similarities.append(target_wl1)
            target_wl2_similarities.append(target_wl2)
            anchor_wl1_similarities.append(anchor_wl1)
            anchor_wl2_similarities.append(anchor_wl2)
            wl1_weights.append(weight_1wl)
            wl2_weights.append(weight_2wl)
            evaluated.append(should_evaluate)
            ratios.append(actual_ratio)
            node_counts.append(nodes)
            edge_counts.append(edges)

    device = batch.edge_index.device
    shape = (int(num_candidates), len(eligible))

    def matrix(values: list[float]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.float32, device=device).view(shape)

    return CrossClassNodeAdditionCandidates(
        batch=Batch.from_data_list(candidates),
        anchor_indices=torch.tensor(eligible, dtype=torch.long, device=device),
        negative_indices=torch.tensor(negative_indices, dtype=torch.long, device=device),
        pair_informativeness=pair_information.to(device=device),
        target_wl_similarities=matrix(target_similarities),
        anchor_wl_similarities=matrix(anchor_similarities),
        target_wl1_similarities=matrix(target_wl1_similarities),
        target_wl2_similarities=matrix(target_wl2_similarities),
        anchor_wl1_similarities=matrix(anchor_wl1_similarities),
        anchor_wl2_similarities=matrix(anchor_wl2_similarities),
        wl1_weights=matrix(wl1_weights),
        wl2_weights=matrix(wl2_weights),
        wl_evaluated=torch.tensor(evaluated, dtype=torch.bool, device=device).view(shape),
        actual_edge_ratios=matrix(ratios),
        added_nodes=matrix(node_counts),
        added_edges=matrix(edge_counts),
        num_candidates=int(num_candidates),
    )


def node_addition_hard_negative_loss(
    model,
    batch: Batch,
    original_z: torch.Tensor,
    *,
    sampling_table: NodeLabelSamplingTable,
    class_informativeness: torch.Tensor,
    class_wl_scalers: torch.Tensor,
    informative_threshold: float,
    edge_ratio: float,
    num_candidates: int,
    wl_iterations: int,
    wl2_iterations: int = 1,
    wl2_pair_mode: str = "ordered",
    max_wl_candidates_per_anchor: int = 0,
    max_wl_anchors_per_batch: int = 0,
    minimum_embedding_similarity: float,
    minimum_wl_dissimilarity: float,
    negative_margin: float,
    temperature: float,
    validation_gradient_reference: ValidationGradientReference | None = None,
    validation_gradient_threshold: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mine GNN-close/WL-far candidates and optimize aligned ones as negatives.

    If a validation-gradient reference is supplied, the structural gate is
    followed by a per-candidate gradient gate. A positive cosine means that a
    gradient-descent step on the candidate loss is predicted, to first order,
    to decrease validation cross-entropy as well.
    """

    candidate_set = generate_node_addition_candidates(
        batch,
        sampling_table=sampling_table,
        class_informativeness=class_informativeness,
        class_wl_scalers=class_wl_scalers,
        informative_threshold=informative_threshold,
        edge_ratio=edge_ratio,
        num_candidates=num_candidates,
        wl_iterations=wl_iterations,
        wl2_iterations=wl2_iterations,
        wl2_pair_mode=wl2_pair_mode,
        max_wl_candidates_per_anchor=max_wl_candidates_per_anchor,
        max_wl_anchors_per_batch=max_wl_anchors_per_batch,
    )
    zero = original_z.sum() * 0.0
    if candidate_set is None:
        return zero, {
            "node_add_hard_negative_generated_count": 0.0,
            "node_add_hard_negative_wl_evaluated_count": 0.0,
            "node_add_hard_negative_wl_ignored_count": 0.0,
            "node_add_hard_negative_pre_alignment_selected_count": 0.0,
            "node_add_hard_negative_selected_count": 0.0,
            "node_add_hard_negative_gradient_rejected_count": 0.0,
            "node_add_hard_negative_eligible_anchor_count": 0.0,
        }

    # Mine structural disagreement with dropout disabled and frozen BN state;
    # otherwise two stochastic forward passes masquerade as graph changes.
    originals = batch.to_data_list()
    anchor_graphs = [
        originals[int(index)]
        for index in candidate_set.anchor_indices.detach().cpu().tolist()
    ]
    flat_evaluated = candidate_set.wl_evaluated.reshape(-1)
    flat_evaluated_cpu = flat_evaluated.detach().cpu().tolist()
    candidate_graphs = candidate_set.batch.to_data_list()
    evaluated_graphs = [
        graph
        for graph, is_evaluated in zip(candidate_graphs, flat_evaluated_cpu)
        if is_evaluated
    ]
    # Fail-closed candidates are not merely masked from selection: skip their
    # GNN forward as well. This makes the joint-WL budget a real compute bound.
    joint_batch = Batch.from_data_list(anchor_graphs + evaluated_graphs)
    was_training = model.training
    model.eval()
    _, joint_z, _ = model(joint_batch)
    model.train(was_training)
    anchor_count = int(candidate_set.anchor_indices.numel())
    anchor_z = F.normalize(joint_z[:anchor_count], dim=-1)
    evaluated_z = F.normalize(joint_z[anchor_count:], dim=-1)
    evaluated_cursor = 0
    flat_candidate_z = []
    for flat_index, is_evaluated in enumerate(flat_evaluated_cpu):
        if is_evaluated:
            flat_candidate_z.append(evaluated_z[evaluated_cursor])
            evaluated_cursor += 1
        else:
            # The value is irrelevant because mining masks this position to
            # -inf; using the anchor preserves a well-defined tensor shape.
            flat_candidate_z.append(anchor_z[flat_index % anchor_count])
    candidate_z = torch.stack(flat_candidate_z).view(
        candidate_set.num_candidates, anchor_count, -1
    )
    embedding_similarity = (candidate_z * anchor_z.unsqueeze(0)).sum(dim=-1).clamp(-1.0, 1.0)
    wl_similarity = candidate_set.wl_similarities
    mining_score = (embedding_similarity.detach() - wl_similarity).masked_fill(
        ~candidate_set.wl_evaluated, float("-inf")
    )
    selected_candidate = mining_score.argmax(dim=0)
    anchor_ids = torch.arange(int(anchor_z.size(0)), device=original_z.device)
    selected_embedding = embedding_similarity[selected_candidate, anchor_ids]
    selected_wl = candidate_set.wl_similarities[selected_candidate, anchor_ids]
    selected_wl1 = candidate_set.wl1_similarities[selected_candidate, anchor_ids]
    selected_wl2 = candidate_set.wl2_similarities[selected_candidate, anchor_ids]
    selected_wl1_weight = candidate_set.wl1_weights[selected_candidate, anchor_ids]
    selected_wl2_weight = candidate_set.wl2_weights[selected_candidate, anchor_ids]
    selected_evaluated = candidate_set.wl_evaluated[selected_candidate, anchor_ids]
    pre_alignment_active = (
        selected_evaluated
        & (selected_embedding.detach() >= float(minimum_embedding_similarity))
        & ((1.0 - selected_wl) >= float(minimum_wl_dissimilarity))
    )
    tau = max(1.0e-6, float(temperature))
    per_anchor_loss = F.softplus(
        (selected_embedding - float(negative_margin)) / tau
    ) * tau
    active = pre_alignment_active.clone()
    alignment_values = selected_embedding.new_empty((0,))
    positive_alignment_count = 0
    if validation_gradient_reference is not None and bool(pre_alignment_active.any()):
        initial_indices = torch.nonzero(pre_alignment_active, as_tuple=False).view(-1)
        alignment_values = torch.stack(
            [
                _gradient_alignment_cosine(
                    per_anchor_loss[int(index)],
                    validation_gradient_reference,
                )
                for index in initial_indices.detach().cpu().tolist()
            ]
        )
        alignment_accept = alignment_values >= float(validation_gradient_threshold)
        active[initial_indices] = alignment_accept
        positive_alignment_count = int((alignment_values >= 0.0).sum().detach().cpu())
    if bool(active.any()):
        # Candidates are not assigned graph classes; accepted candidates only
        # act as negatives in projection space.
        loss = per_anchor_loss[active].mean()
    else:
        loss = zero

    selected_ratio = candidate_set.actual_edge_ratios[selected_candidate, anchor_ids]
    selected_nodes = candidate_set.added_nodes[selected_candidate, anchor_ids]
    selected_edges = candidate_set.added_edges[selected_candidate, anchor_ids]
    pre_alignment_count = int(pre_alignment_active.sum().detach().cpu())
    active_count = int(active.sum().detach().cpu())
    gradient_rejected_count = pre_alignment_count - active_count
    alignment_enabled = validation_gradient_reference is not None
    metrics = {
        "node_add_hard_negative_loss": float(loss.detach().cpu()),
        "node_add_hard_negative_generated_count": float(
            candidate_set.num_candidates * int(anchor_z.size(0))
        ),
        "node_add_hard_negative_wl_evaluated_count": float(
            candidate_set.wl_evaluated.sum().detach().cpu()
        ),
        "node_add_hard_negative_wl_ignored_count": float(
            (~candidate_set.wl_evaluated).sum().detach().cpu()
        ),
        "node_add_hard_negative_pre_alignment_selected_count": float(pre_alignment_count),
        "node_add_hard_negative_selected_count": float(active_count),
        "node_add_hard_negative_rejected_count": float(int(anchor_z.size(0)) - active_count),
        "node_add_hard_negative_gradient_rejected_count": float(gradient_rejected_count),
        "node_add_hard_negative_eligible_anchor_count": float(int(anchor_z.size(0))),
        "node_add_hard_negative_embedding_similarity": float(selected_embedding.detach().mean().cpu()),
        "node_add_hard_negative_wl_similarity": float(selected_wl.mean().detach().cpu()),
        "node_add_hard_negative_wl_dissimilarity": float((1.0 - selected_wl).mean().detach().cpu()),
        "node_add_hard_negative_wl1_similarity": float(selected_wl1.mean().detach().cpu()),
        "node_add_hard_negative_wl1_dissimilarity": float(
            (1.0 - selected_wl1).mean().detach().cpu()
        ),
        "node_add_hard_negative_wl2_similarity": float(selected_wl2.mean().detach().cpu()),
        "node_add_hard_negative_wl2_dissimilarity": float(
            (1.0 - selected_wl2).mean().detach().cpu()
        ),
        "node_add_hard_negative_wl1_weight": float(selected_wl1_weight.mean().cpu()),
        "node_add_hard_negative_wl2_weight": float(selected_wl2_weight.mean().cpu()),
        "node_add_hard_negative_mining_gap": float(
            (selected_embedding.detach() - selected_wl).mean().cpu()
        ),
        "node_add_hard_negative_actual_edge_ratio": float(selected_ratio.mean().detach().cpu()),
        "node_add_hard_negative_added_nodes": float(selected_nodes.mean().detach().cpu()),
        "node_add_hard_negative_added_edges": float(selected_edges.mean().detach().cpu()),
        "node_add_hard_negative_validation_alignment_enabled": float(alignment_enabled),
        "node_add_hard_negative_validation_alignment": float(
            alignment_values.mean().cpu() if alignment_values.numel() else 0.0
        ),
        "node_add_hard_negative_validation_alignment_min": float(
            alignment_values.min().cpu() if alignment_values.numel() else 0.0
        ),
        "node_add_hard_negative_validation_alignment_max": float(
            alignment_values.max().cpu() if alignment_values.numel() else 0.0
        ),
        "node_add_hard_negative_positive_alignment_count": float(positive_alignment_count),
        "node_add_hard_negative_validation_gradient_norm": float(
            validation_gradient_reference.norm if alignment_enabled else 0.0
        ),
    }
    selected_labels = batch.y.view(-1).long()[candidate_set.anchor_indices]
    for label in torch.unique(selected_labels).detach().cpu().tolist():
        label_mask = selected_labels == int(label)
        metrics[f"node_add_hard_negative_eligible_class_{int(label)}_count"] = float(
            label_mask.sum().detach().cpu()
        )
        metrics[f"node_add_hard_negative_selected_class_{int(label)}_count"] = float(
            (label_mask & active).sum().detach().cpu()
        )
        metrics[f"node_add_hard_negative_pre_alignment_selected_class_{int(label)}_count"] = float(
            (label_mask & pre_alignment_active).sum().detach().cpu()
        )
    return loss, metrics


def cross_class_node_addition_hard_negative_loss(
    model,
    batch: Batch,
    original_z: torch.Tensor,
    *,
    sampling_table: NodeLabelSamplingTable,
    class_pair_wl_separability: torch.Tensor,
    informative_threshold: float,
    edge_ratio: float,
    num_candidates: int,
    wl_iterations: int,
    wl2_iterations: int = 1,
    wl2_pair_mode: str = "ordered",
    max_wl_candidates_per_anchor: int = 0,
    max_wl_anchors_per_batch: int = 0,
    minimum_embedding_similarity: float,
    minimum_target_wl_similarity: float,
    minimum_anchor_wl_dissimilarity: float,
    minimum_target_wl_advantage: float,
    negative_margin: float,
    temperature: float,
    validation_gradient_reference: ValidationGradientReference | None = None,
    validation_gradient_threshold: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Generate negatives from WL-separable, GNN-close other-class graphs."""

    prefix = "cross_class_node_add_hard_negative_"
    candidate_set = generate_cross_class_node_addition_candidates(
        batch,
        original_z,
        sampling_table=sampling_table,
        class_pair_wl_separability=class_pair_wl_separability,
        informative_threshold=informative_threshold,
        edge_ratio=edge_ratio,
        num_candidates=num_candidates,
        wl_iterations=wl_iterations,
        wl2_iterations=wl2_iterations,
        wl2_pair_mode=wl2_pair_mode,
        max_wl_candidates_per_anchor=max_wl_candidates_per_anchor,
        max_wl_anchors_per_batch=max_wl_anchors_per_batch,
    )
    zero = original_z.sum() * 0.0
    if candidate_set is None:
        return zero, {
            prefix + "generated_count": 0.0,
            prefix + "wl_evaluated_count": 0.0,
            prefix + "wl_ignored_count": 0.0,
            prefix + "pre_alignment_selected_count": 0.0,
            prefix + "selected_count": 0.0,
            prefix + "gradient_rejected_count": 0.0,
            prefix + "eligible_anchor_count": 0.0,
        }

    originals = batch.to_data_list()
    anchor_graphs = [
        originals[int(index)]
        for index in candidate_set.anchor_indices.detach().cpu().tolist()
    ]
    flat_evaluated = candidate_set.wl_evaluated.reshape(-1)
    flat_evaluated_cpu = flat_evaluated.detach().cpu().tolist()
    candidate_graphs = candidate_set.batch.to_data_list()
    evaluated_graphs = [
        graph
        for graph, is_evaluated in zip(candidate_graphs, flat_evaluated_cpu)
        if is_evaluated
    ]
    joint_batch = Batch.from_data_list(anchor_graphs + evaluated_graphs)
    was_training = model.training
    model.eval()
    _, joint_z, _ = model(joint_batch)
    model.train(was_training)
    anchor_count = int(candidate_set.anchor_indices.numel())
    anchor_z = F.normalize(joint_z[:anchor_count], dim=-1)
    evaluated_z = F.normalize(joint_z[anchor_count:], dim=-1)
    evaluated_cursor = 0
    flat_candidate_z = []
    for flat_index, is_evaluated in enumerate(flat_evaluated_cpu):
        if is_evaluated:
            flat_candidate_z.append(evaluated_z[evaluated_cursor])
            evaluated_cursor += 1
        else:
            flat_candidate_z.append(anchor_z[flat_index % anchor_count])
    candidate_z = torch.stack(flat_candidate_z).view(
        candidate_set.num_candidates, anchor_count, -1
    )
    embedding_similarity = (candidate_z * anchor_z.unsqueeze(0)).sum(dim=-1).clamp(
        -1.0, 1.0
    )
    mining_score = (
        embedding_similarity.detach()
        + candidate_set.target_wl_similarities
        - candidate_set.anchor_wl_similarities
    ).masked_fill(~candidate_set.wl_evaluated, float("-inf"))
    selected_candidate = mining_score.argmax(dim=0)
    anchor_ids = torch.arange(anchor_count, device=original_z.device)
    selected_embedding = embedding_similarity[selected_candidate, anchor_ids]
    selected_target_wl = candidate_set.target_wl_similarities[
        selected_candidate, anchor_ids
    ]
    selected_anchor_wl = candidate_set.anchor_wl_similarities[
        selected_candidate, anchor_ids
    ]
    selected_target_wl1 = candidate_set.target_wl1_similarities[
        selected_candidate, anchor_ids
    ]
    selected_target_wl2 = candidate_set.target_wl2_similarities[
        selected_candidate, anchor_ids
    ]
    selected_anchor_wl1 = candidate_set.anchor_wl1_similarities[
        selected_candidate, anchor_ids
    ]
    selected_anchor_wl2 = candidate_set.anchor_wl2_similarities[
        selected_candidate, anchor_ids
    ]
    selected_wl1_weight = candidate_set.wl1_weights[selected_candidate, anchor_ids]
    selected_wl2_weight = candidate_set.wl2_weights[selected_candidate, anchor_ids]
    selected_evaluated = candidate_set.wl_evaluated[selected_candidate, anchor_ids]
    pre_alignment_active = (
        selected_evaluated
        & (selected_embedding.detach() >= float(minimum_embedding_similarity))
        & (selected_target_wl >= float(minimum_target_wl_similarity))
        & ((1.0 - selected_anchor_wl) >= float(minimum_anchor_wl_dissimilarity))
        & (
            (selected_target_wl - selected_anchor_wl)
            >= float(minimum_target_wl_advantage)
        )
    )
    tau = max(1.0e-6, float(temperature))
    per_anchor_loss = F.softplus(
        (selected_embedding - float(negative_margin)) / tau
    ) * tau
    active = pre_alignment_active.clone()
    alignment_values = selected_embedding.new_empty((0,))
    positive_alignment_count = 0
    if validation_gradient_reference is not None and bool(pre_alignment_active.any()):
        initial_indices = torch.nonzero(pre_alignment_active, as_tuple=False).view(-1)
        alignment_values = torch.stack(
            [
                _gradient_alignment_cosine(
                    per_anchor_loss[int(index)], validation_gradient_reference
                )
                for index in initial_indices.detach().cpu().tolist()
            ]
        )
        alignment_accept = alignment_values >= float(validation_gradient_threshold)
        active[initial_indices] = alignment_accept
        positive_alignment_count = int((alignment_values >= 0.0).sum().detach().cpu())
    loss = per_anchor_loss[active].mean() if bool(active.any()) else zero

    selected_ratio = candidate_set.actual_edge_ratios[selected_candidate, anchor_ids]
    selected_nodes = candidate_set.added_nodes[selected_candidate, anchor_ids]
    selected_edges = candidate_set.added_edges[selected_candidate, anchor_ids]
    normalized_original = F.normalize(original_z.detach(), dim=-1)
    base_negative_embedding = (
        normalized_original[candidate_set.anchor_indices]
        * normalized_original[candidate_set.negative_indices]
    ).sum(dim=-1)
    metric_mask = selected_evaluated

    def selected_mean(values: torch.Tensor, mask: torch.Tensor = metric_mask) -> float:
        return float(values[mask].detach().mean().cpu()) if bool(mask.any()) else 0.0

    def selected_sum(values: torch.Tensor, mask: torch.Tensor = active) -> float:
        return float(values[mask].detach().sum().cpu()) if bool(mask.any()) else 0.0

    pre_alignment_count = int(pre_alignment_active.sum().detach().cpu())
    active_count = int(active.sum().detach().cpu())
    alignment_enabled = validation_gradient_reference is not None
    metrics = {
        prefix + "loss": float(loss.detach().cpu()),
        prefix + "generated_count": float(candidate_set.num_candidates * anchor_count),
        prefix + "wl_evaluated_count": float(
            candidate_set.wl_evaluated.sum().detach().cpu()
        ),
        prefix + "wl_ignored_count": float(
            (~candidate_set.wl_evaluated).sum().detach().cpu()
        ),
        prefix + "pre_alignment_selected_count": float(pre_alignment_count),
        prefix + "selected_count": float(active_count),
        prefix + "rejected_count": float(anchor_count - active_count),
        prefix + "gradient_rejected_count": float(pre_alignment_count - active_count),
        prefix + "eligible_anchor_count": float(anchor_count),
        prefix + "base_negative_embedding_similarity": selected_mean(
            base_negative_embedding
        ),
        prefix + "pair_informativeness": selected_mean(
            candidate_set.pair_informativeness
        ),
        prefix + "embedding_similarity": selected_mean(selected_embedding),
        prefix + "target_wl_similarity": selected_mean(selected_target_wl),
        prefix + "anchor_wl_similarity": selected_mean(selected_anchor_wl),
        prefix + "anchor_wl_dissimilarity": selected_mean(1.0 - selected_anchor_wl),
        prefix + "target_wl_advantage": selected_mean(
            selected_target_wl - selected_anchor_wl
        ),
        prefix + "target_wl1_similarity": selected_mean(selected_target_wl1),
        prefix + "target_wl2_similarity": selected_mean(selected_target_wl2),
        prefix + "anchor_wl1_similarity": selected_mean(selected_anchor_wl1),
        prefix + "anchor_wl2_similarity": selected_mean(selected_anchor_wl2),
        prefix + "wl1_weight": selected_mean(selected_wl1_weight),
        prefix + "wl2_weight": selected_mean(selected_wl2_weight),
        prefix + "actual_edge_ratio": selected_mean(selected_ratio),
        prefix + "added_nodes": selected_mean(selected_nodes),
        prefix + "added_edges": selected_mean(selected_edges),
        prefix + "accepted_embedding_similarity": selected_mean(selected_embedding, active),
        prefix + "accepted_target_wl_similarity": selected_mean(selected_target_wl, active),
        prefix + "accepted_anchor_wl_dissimilarity": selected_mean(
            1.0 - selected_anchor_wl, active
        ),
        prefix + "accepted_target_wl_advantage": selected_mean(
            selected_target_wl - selected_anchor_wl, active
        ),
        prefix + "accepted_embedding_similarity_sum": selected_sum(selected_embedding),
        prefix + "accepted_target_wl_similarity_sum": selected_sum(selected_target_wl),
        prefix + "accepted_anchor_wl_dissimilarity_sum": selected_sum(
            1.0 - selected_anchor_wl
        ),
        prefix + "accepted_target_wl_advantage_sum": selected_sum(
            selected_target_wl - selected_anchor_wl
        ),
        prefix + "validation_alignment_enabled": float(alignment_enabled),
        prefix + "validation_alignment": float(
            alignment_values.mean().cpu() if alignment_values.numel() else 0.0
        ),
        prefix + "positive_alignment_count": float(positive_alignment_count),
        prefix + "validation_gradient_norm": float(
            validation_gradient_reference.norm if alignment_enabled else 0.0
        ),
    }
    anchor_labels = batch.y.view(-1).long()[candidate_set.anchor_indices]
    negative_labels = batch.y.view(-1).long()[candidate_set.negative_indices]
    for anchor_label, negative_label in torch.unique(
        torch.stack([anchor_labels, negative_labels], dim=1), dim=0
    ).detach().cpu().tolist():
        pair_mask = (anchor_labels == int(anchor_label)) & (
            negative_labels == int(negative_label)
        )
        pair_name = f"anchor_{int(anchor_label)}_negative_{int(negative_label)}"
        metrics[prefix + "eligible_" + pair_name + "_count"] = float(
            pair_mask.sum().cpu()
        )
        metrics[prefix + "selected_" + pair_name + "_count"] = float(
            (pair_mask & active).sum().cpu()
        )
    return loss, metrics
