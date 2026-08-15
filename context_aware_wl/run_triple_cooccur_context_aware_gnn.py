#!/usr/bin/env python3
"""Add a three-color co-occurrence objective to the best context-aware GNN.

This is an isolated follow-up runner.  It imports the historical context-aware
GNN pipeline, fixes every dataset to ``gnn_context_aware_best.csv``, and changes
only the base-color embedding trainer for configurations whose historical base
mode is ``cooccur``.  Historical ``random`` base configurations remain exact
no-op controls.

The old positive objective acts on a sampled co-occurring pair ``(a, b)``.  In
addition, this runner samples three *distinct* colors ``(a, b, c)`` from a
graph and minimizes

    mean_i softplus(-cos(e_i, normalize(sum_{j != i} e_j)) / temperature).

Unlike merely expanding a triple into its three pairs, each term depends on
the other two colors jointly.  The original pair negative-sampling loss stays
in place and supplies the anti-collapse pressure.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
CONTEXT_DIR = ROOT / "context_aware_wl"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(CONTEXT_DIR))

import run_context_aware_gnn_search as historical_runner  # noqa: E402
import run_context_aware_small3 as historical_context  # noqa: E402
from train_gin_gine_wl_node_labels import (  # noqa: E402
    initialize_soft_wl_embeddings,
    sample_soft_wl_pairs,
    soft_wl_dot_product_stats,
    train_soft_wl_color_embeddings,
)


def sample_soft_wl_triples(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    *,
    samples_per_graph: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample weighted, distinct, same-graph color triples.

    Sampling is with replacement initially, followed by bounded resampling of
    collisions.  Any unresolved collision is discarded, so every returned row
    contains three different color IDs.
    """
    if samples_per_graph <= 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), empty.copy()

    parts: list[list[np.ndarray]] = [[], [], []]
    for ids, weights in zip(graph_ids, graph_weights):
        if ids.size < 3:
            continue
        probs = weights.astype(np.float64)
        probs = probs / np.sum(probs)
        sampled = [
            rng.choice(ids, size=samples_per_graph, replace=True, p=probs)
            for _ in range(3)
        ]
        collision = (sampled[0] == sampled[1]) | (sampled[0] == sampled[2]) | (sampled[1] == sampled[2])
        attempts = 0
        while np.any(collision) and attempts < 8:
            count = int(np.sum(collision))
            sampled[1][collision] = rng.choice(ids, size=count, replace=True, p=probs)
            sampled[2][collision] = rng.choice(ids, size=count, replace=True, p=probs)
            collision = (sampled[0] == sampled[1]) | (sampled[0] == sampled[2]) | (sampled[1] == sampled[2])
            attempts += 1
        keep = ~collision
        if np.any(keep):
            for column in range(3):
                parts[column].append(sampled[column][keep])

    if not parts[0]:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    return tuple(np.concatenate(column).astype(np.int64) for column in parts)  # type: ignore[return-value]


def three_color_joint_loss(
    embedding: nn.Embedding,
    first: torch.Tensor,
    second: torch.Tensor,
    third: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Joint three-color compactness loss used by the new objective."""
    vectors = F.normalize(
        torch.stack([embedding(first), embedding(second), embedding(third)], dim=1),
        dim=-1,
        eps=1.0e-12,
    )
    total = vectors.sum(dim=1, keepdim=True)
    other_centers = F.normalize(total - vectors, dim=-1, eps=1.0e-12)
    joint_scores = torch.sum(vectors * other_centers, dim=-1)
    temp = max(float(temperature), 1.0e-6)
    return F.softplus(-joint_scores / temp).mean()


def sampled_triple_cosine(
    embedding: torch.Tensor,
    triples: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> float:
    """Mean of the three pairwise cosines for fixed diagnostic triples."""
    if triples[0].size == 0:
        return math.nan
    ids = [torch.as_tensor(column, dtype=torch.long, device=embedding.device) for column in triples]
    unit = F.normalize(embedding, dim=-1, eps=1.0e-12)
    with torch.no_grad():
        ab = torch.sum(unit[ids[0]] * unit[ids[1]], dim=-1)
        ac = torch.sum(unit[ids[0]] * unit[ids[2]], dim=-1)
        bc = torch.sum(unit[ids[1]] * unit[ids[2]], dim=-1)
        return float(torch.stack([ab, ac, bc], dim=1).mean().detach().cpu())


def train_pair_triple_color_embeddings(
    graph_ids: list[np.ndarray],
    graph_weights: list[np.ndarray],
    total_counts: np.ndarray,
    *,
    dim: int,
    epochs: int,
    samples_per_graph: int,
    negative_samples: int,
    batch_size: int,
    lr: float,
    temperature: float,
    weight_decay: float,
    seed: int,
    device: torch.device,
    init_mode: str,
    triple_weight: float,
    triple_samples_per_graph: int,
    triple_temperature: float,
) -> tuple[torch.Tensor, dict]:
    """Train with the historical pair SGNS plus joint three-color loss."""
    if triple_weight <= 0 or triple_samples_per_graph <= 0:
        emb, metadata = train_soft_wl_color_embeddings(
            graph_ids,
            graph_weights,
            total_counts,
            dim=dim,
            epochs=epochs,
            samples_per_graph=samples_per_graph,
            negative_samples=negative_samples,
            batch_size=batch_size,
            lr=lr,
            temperature=temperature,
            weight_decay=weight_decay,
            seed=seed,
            device=device,
            init_mode=init_mode,
        )
        metadata.update(
            {
                "training_objective": "historical_pair_only",
                "triple_weight": 0.0,
                "triple_samples_per_graph": 0,
                "positive_triples_sampled": 0,
            }
        )
        return emb, metadata

    num_colors = int(total_counts.shape[0])
    if num_colors == 0:
        raise RuntimeError("cannot train pair+triple WL embeddings without colors")
    if dim <= 0:
        raise ValueError("context embedding dimension must be positive")

    torch_generator = torch.Generator(device=device)
    torch_generator.manual_seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    embedding = nn.Embedding(num_colors, dim, device=device)
    init_metadata = initialize_soft_wl_embeddings(embedding, init_mode=init_mode)
    initial_dot_metadata = soft_wl_dot_product_stats(embedding, seed=seed + 7919)

    # Separate RNGs keep the pair stream independent of the new triple stream.
    pair_rng = np.random.default_rng(seed)
    triple_rng = np.random.default_rng(seed + 324_528_43)
    diagnostic_rng = np.random.default_rng(seed + 499_796_87)
    diagnostic_triples = sample_soft_wl_triples(
        graph_ids,
        graph_weights,
        samples_per_graph=min(32, max(1, triple_samples_per_graph)),
        rng=diagnostic_rng,
    )
    initial_triple_cosine = sampled_triple_cosine(embedding.weight.detach(), diagnostic_triples)

    counts = np.maximum(total_counts.astype(np.float64), 1.0e-12)
    neg_probs = np.power(counts, 0.75)
    neg_probs = neg_probs / np.sum(neg_probs)
    neg_probs_t = torch.tensor(neg_probs, dtype=torch.float32, device=device)
    multinomial_category_limit = 2**24
    neg_cdf_t = None
    negative_sampler = "torch.multinomial"
    if num_colors > multinomial_category_limit:
        neg_cdf_t = torch.cumsum(neg_probs_t.to(torch.float64), dim=0)
        neg_cdf_t[-1] = 1.0
        negative_sampler = "cdf_searchsorted"

    optimizer = torch.optim.AdamW(embedding.parameters(), lr=lr, weight_decay=weight_decay)
    pair_temp = max(float(temperature), 1.0e-6)
    negative_samples = max(0, int(negative_samples))
    batch_size = max(1, int(batch_size))
    total_positive_pairs = 0
    total_positive_triples = 0
    final_pair_loss = 0.0
    final_triple_loss = 0.0
    final_total_loss = 0.0
    start = time.time()

    if num_colors > 1 and epochs > 0 and samples_per_graph > 0:
        for _epoch in range(epochs):
            left, right = sample_soft_wl_pairs(
                graph_ids,
                graph_weights,
                samples_per_graph=samples_per_graph,
                rng=pair_rng,
            )
            first, second, third = sample_soft_wl_triples(
                graph_ids,
                graph_weights,
                samples_per_graph=triple_samples_per_graph,
                rng=triple_rng,
            )
            if left.size == 0:
                break
            total_positive_pairs += int(left.size)
            total_positive_triples += int(first.size)
            pair_permutation = pair_rng.permutation(left.size)
            triple_permutation = triple_rng.permutation(first.size) if first.size else np.empty(0, dtype=np.int64)
            steps = math.ceil(left.size / batch_size)
            triple_batch_size = math.ceil(first.size / steps) if first.size else 0
            for step in range(steps):
                pair_idx = pair_permutation[step * batch_size : (step + 1) * batch_size]
                src = torch.as_tensor(left[pair_idx], dtype=torch.long, device=device)
                dst = torch.as_tensor(right[pair_idx], dtype=torch.long, device=device)
                src_emb = embedding(src)
                dst_emb = embedding(dst)
                pos_logits = torch.sum(src_emb * dst_emb, dim=-1) / pair_temp
                pair_loss = -F.logsigmoid(pos_logits).mean()
                if negative_samples > 0:
                    num_neg = int(src.numel()) * negative_samples
                    if neg_cdf_t is None:
                        neg = torch.multinomial(
                            neg_probs_t,
                            num_samples=num_neg,
                            replacement=True,
                            generator=torch_generator,
                        )
                    else:
                        draws = torch.rand(num_neg, dtype=neg_cdf_t.dtype, device=device, generator=torch_generator)
                        neg = torch.searchsorted(neg_cdf_t, draws, right=False).clamp_(max=num_colors - 1)
                    neg = neg.view(-1, negative_samples)
                    neg_logits = torch.sum(src_emb.unsqueeze(1) * embedding(neg), dim=-1) / pair_temp
                    pair_loss = pair_loss - F.logsigmoid(-neg_logits).mean()

                if first.size:
                    # Spread every triple over the non-empty historical pair
                    # batches.  This also supports triple sample counts larger
                    # than the pair sample count without creating an empty
                    # pair batch (and hence a NaN mean).
                    triple_idx = triple_permutation[
                        step * triple_batch_size : (step + 1) * triple_batch_size
                    ]
                    if triple_idx.size:
                        triple_loss = three_color_joint_loss(
                            embedding,
                            torch.as_tensor(first[triple_idx], dtype=torch.long, device=device),
                            torch.as_tensor(second[triple_idx], dtype=torch.long, device=device),
                            torch.as_tensor(third[triple_idx], dtype=torch.long, device=device),
                            temperature=triple_temperature,
                        )
                    else:
                        triple_loss = pair_loss.new_zeros(())
                else:
                    triple_loss = pair_loss.new_zeros(())
                loss = pair_loss + float(triple_weight) * triple_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                final_pair_loss = float(pair_loss.detach().cpu())
                final_triple_loss = float(triple_loss.detach().cpu())
                final_total_loss = float(loss.detach().cpu())

    with torch.no_grad():
        emb = F.normalize(embedding.weight.detach(), dim=-1, eps=1.0e-12)
    final_dot_metadata = soft_wl_dot_product_stats(embedding, seed=seed + 7919)
    final_triple_cosine = sampled_triple_cosine(emb, diagnostic_triples)
    metadata = {
        "num_colors": num_colors,
        "dim": int(dim),
        "epochs": int(epochs),
        "samples_per_graph": int(samples_per_graph),
        "negative_samples": int(negative_samples),
        "negative_sampler": negative_sampler,
        "batch_size": int(batch_size),
        "lr": float(lr),
        "temperature": float(temperature),
        "weight_decay": float(weight_decay),
        "seed": int(seed),
        "device": str(device),
        **init_metadata,
        **initial_dot_metadata,
        "training_objective": "historical_pair_sgns_plus_joint_three_color",
        "triple_formula": "mean_i softplus(-cos(e_i, normalize(sum_{j!=i} e_j))/triple_temperature)",
        "triple_weight": float(triple_weight),
        "triple_samples_per_graph": int(triple_samples_per_graph),
        "triple_temperature": float(triple_temperature),
        "positive_pairs_sampled": int(total_positive_pairs),
        "positive_triples_sampled": int(total_positive_triples),
        "final_pair_loss": float(final_pair_loss),
        "final_triple_loss": float(final_triple_loss),
        "final_loss": float(final_total_loss),
        "diagnostic_triples": int(diagnostic_triples[0].size),
        "diagnostic_triple_cosine_initial": float(initial_triple_cosine),
        "diagnostic_triple_cosine_final": float(final_triple_cosine),
        "diagnostic_triple_cosine_delta": float(final_triple_cosine - initial_triple_cosine),
        "final_random_dot_mean": float(final_dot_metadata["random_dot_mean"]),
        "final_random_dot_std": float(final_dot_metadata["random_dot_std"]),
        "seconds": float(time.time() - start),
    }
    return emb, metadata


def install_triple_builder(args: argparse.Namespace) -> None:
    """Patch only this process's historical base-embedding hook."""
    historical_builder = historical_context.build_base_embeddings

    def build_base_embeddings_with_triples(
        graph_ids: list[np.ndarray],
        graph_weights: list[np.ndarray],
        total_counts: np.ndarray,
        *,
        variant,
        dim: int,
        epochs: int,
        samples_per_graph: int,
        negative_samples: int,
        batch_size: int,
        lr: float,
        temperature: float,
        weight_decay: float,
        seed: int,
        device: torch.device,
        init_mode: str,
    ) -> tuple[torch.Tensor, dict]:
        if variant.base_mode != "cooccur":
            emb, metadata = historical_builder(
                graph_ids,
                graph_weights,
                total_counts,
                variant=variant,
                dim=dim,
                epochs=epochs,
                samples_per_graph=samples_per_graph,
                negative_samples=negative_samples,
                batch_size=batch_size,
                lr=lr,
                temperature=temperature,
                weight_decay=weight_decay,
                seed=seed,
                device=device,
                init_mode=init_mode,
            )
            metadata.update(
                {
                    "training_objective": "historical_random_noop_control",
                    "triple_weight": 0.0,
                    "triple_samples_per_graph": 0,
                    "positive_triples_sampled": 0,
                }
            )
            return emb, metadata

        emb, metadata = train_pair_triple_color_embeddings(
            graph_ids,
            graph_weights,
            total_counts,
            dim=dim,
            epochs=epochs,
            samples_per_graph=samples_per_graph,
            negative_samples=negative_samples,
            batch_size=batch_size,
            lr=lr,
            temperature=temperature,
            weight_decay=weight_decay,
            seed=seed,
            device=device,
            init_mode=init_mode,
            triple_weight=args.triple_weight,
            triple_samples_per_graph=args.triple_samples_per_graph,
            triple_temperature=args.triple_temperature,
        )
        metadata["base_mode"] = "cooccur_pair_triple" if args.triple_weight > 0 else "cooccur_pair_only"
        return emb, metadata

    historical_context.build_base_embeddings = build_base_embeddings_with_triples


def parse_args() -> argparse.Namespace:
    triple_parser = argparse.ArgumentParser(add_help=False)
    triple_parser.add_argument("--triple-weight", type=float, default=0.5)
    triple_parser.add_argument("--triple-samples-per-graph", type=int, default=64)
    triple_parser.add_argument("--triple-temperature", type=float, default=0.5)
    triple_args, historical_argv = triple_parser.parse_known_args()
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *historical_argv]
        args = historical_runner.parse_args()
    finally:
        sys.argv = original_argv
    if triple_args.triple_weight < 0:
        raise ValueError("--triple-weight must be >= 0")
    if triple_args.triple_samples_per_graph < 0:
        raise ValueError("--triple-samples-per-graph must be >= 0")
    if triple_args.triple_temperature <= 0:
        raise ValueError("--triple-temperature must be > 0")
    if args.jobs != 1:
        raise ValueError("this isolated runner requires --jobs 1; launch dataset processes externally for parallelism")
    args.triple_weight = float(triple_args.triple_weight)
    args.triple_samples_per_graph = int(triple_args.triple_samples_per_graph)
    args.triple_temperature = float(triple_args.triple_temperature)
    # This follow-up is deliberately anchored to the saved per-dataset best
    # context-GNN architecture/configuration unless the CSV path is replaced.
    args.use_best_gnn_configs = True
    return args


def main() -> None:
    args = parse_args()
    install_triple_builder(args)
    run_dir = args.runs_dir / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "runner": str(Path(__file__).resolve()),
        "historical_runner": str(Path(historical_runner.__file__).resolve()),
        "best_gnn_config_csv": str(args.best_gnn_config_csv),
        "triple_weight": args.triple_weight,
        "triple_samples_per_graph": args.triple_samples_per_graph,
        "triple_temperature": args.triple_temperature,
        "scope": "cooccur historical bases only; random bases are no-op controls",
    }
    (run_dir / "triple_cooccur_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    historical_runner.run_sequential(args)


if __name__ == "__main__":
    main()
