#!/usr/bin/env python3
"""Plot synthetic 1-WL/2-WL hard and soft matching scores.

This script reproduces the synthetic path-graph experiment discussed in the
project notes:

    G1 = A-c-c-c-c-c-B
    G2 = A-d-d-d-d-d-B
    G3 = c-e-e-e-e-e-e
    G4 = d-f-f-f-f-f-f

Node letters are treated as node labels. Repeated letters denote distinct
nodes with the same label. For each h, features are cumulative WL color counts
from t=0 through t=h.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


GRAPH_SPECS = [
    ("G1", ["A", "c", "c", "c", "c", "c", "B"]),
    ("G2", ["A", "d", "d", "d", "d", "d", "B"]),
    ("G3", ["c", "e", "e", "e", "e", "e", "e"]),
    ("G4", ["d", "f", "f", "f", "f", "f", "f"]),
]

PAIRS = [(0, 1, "G1-G2"), (0, 2, "G1-G3"), (0, 3, "G1-G4")]
PULL_STEP = 0.2


def build_path(labels: list[str]) -> dict:
    adj = {idx: set() for idx in range(len(labels))}
    for idx in range(len(labels) - 1):
        adj[idx].add(idx + 1)
        adj[idx + 1].add(idx)
    return {"labels": dict(enumerate(labels)), "adj": adj}


def compress(signature, mapping: dict) -> int:
    if signature not in mapping:
        mapping[signature] = len(mapping)
    return mapping[signature]


def initial_1wl_colors(graphs: list[dict]) -> list[dict[int, int]]:
    mapping: dict = {}
    colors = []
    for graph in graphs:
        colors.append(
            {
                node: compress(graph["labels"][node], mapping)
                for node in sorted(graph["labels"])
            }
        )
    return colors


def step_1wl(graphs: list[dict], colors: list[dict[int, int]]) -> list[dict[int, int]]:
    mapping: dict = {}
    next_colors = []
    for graph, graph_colors in zip(graphs, colors):
        next_graph_colors = {}
        for node in sorted(graph["labels"]):
            neigh_colors = tuple(
                sorted(graph_colors[neigh] for neigh in graph["adj"][node])
            )
            signature = (graph_colors[node], neigh_colors)
            next_graph_colors[node] = compress(signature, mapping)
        next_colors.append(next_graph_colors)
    return next_colors


def initial_2wl_colors(graphs: list[dict]) -> list[dict[tuple[int, int], int]]:
    mapping: dict = {}
    colors = []
    for graph in graphs:
        nodes = sorted(graph["labels"])
        graph_colors = {}
        for left in nodes:
            for right in nodes:
                signature = (
                    graph["labels"][left],
                    graph["labels"][right],
                    left == right,
                    right in graph["adj"][left],
                )
                graph_colors[(left, right)] = compress(signature, mapping)
        colors.append(graph_colors)
    return colors


def step_2wl(
    graphs: list[dict], colors: list[dict[tuple[int, int], int]]
) -> list[dict[tuple[int, int], int]]:
    mapping: dict = {}
    next_colors = []
    for graph, graph_colors in zip(graphs, colors):
        nodes = sorted(graph["labels"])
        next_graph_colors = {}
        for left in nodes:
            for right in nodes:
                pair_counts = Counter(
                    (graph_colors[(left, mid)], graph_colors[(mid, right)])
                    for mid in nodes
                )
                signature = (
                    graph_colors[(left, right)],
                    tuple(sorted(pair_counts.items())),
                )
                next_graph_colors[(left, right)] = compress(signature, mapping)
        next_colors.append(next_graph_colors)
    return next_colors


def cumulative_features(graphs: list[dict], order: int, h: int) -> list[Counter]:
    if order == 1:
        colors = initial_1wl_colors(graphs)
        step_fn = step_1wl
    elif order == 2:
        colors = initial_2wl_colors(graphs)
        step_fn = step_2wl
    else:
        raise ValueError(f"unsupported WL order: {order}")

    features = [Counter() for _ in graphs]
    for iteration in range(h + 1):
        for graph_idx, graph_colors in enumerate(colors):
            for color, count in Counter(graph_colors.values()).items():
                features[graph_idx][(iteration, color)] += count
        if iteration < h:
            colors = step_fn(graphs, colors)
    return features


def hard_kernel(features: list[Counter]) -> tuple[np.ndarray, np.ndarray]:
    ngraphs = len(features)
    raw = np.zeros((ngraphs, ngraphs), dtype=np.float64)
    for left in range(ngraphs):
        for right in range(ngraphs):
            raw[left, right] = sum(
                value * features[right].get(key, 0)
                for key, value in features[left].items()
            )
    denom = np.sqrt(np.outer(np.diag(raw), np.diag(raw)))
    norm = np.divide(raw, denom, out=np.zeros_like(raw), where=denom > 0)
    return raw, norm


def matrix_soft_similarity(
    features: list[Counter], step: float = PULL_STEP
) -> tuple[list[tuple[int, int]], np.ndarray]:
    color_keys = sorted(set().union(*(set(feature.keys()) for feature in features)))
    color_to_idx = {key: idx for idx, key in enumerate(color_keys)}
    sim = np.zeros((len(color_keys), len(color_keys)), dtype=np.float64)
    np.fill_diagonal(sim, 1.0)

    for feature in features:
        present = list(feature.keys())
        for left_pos, left_color in enumerate(present):
            left_idx = color_to_idx[left_color]
            for right_color in present[left_pos + 1 :]:
                right_idx = color_to_idx[right_color]
                sim[left_idx, right_idx] += step
                sim[right_idx, left_idx] += step
    return color_keys, sim


def matrix_soft_kernel(
    features: list[Counter], color_keys: list[tuple[int, int]], sim: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    color_to_idx = {key: idx for idx, key in enumerate(color_keys)}
    ngraphs = len(features)
    raw = np.zeros((ngraphs, ngraphs), dtype=np.float64)
    for left_graph in range(ngraphs):
        for right_graph in range(ngraphs):
            total = 0.0
            for left_color, left_count in features[left_graph].items():
                left_idx = color_to_idx[left_color]
                for right_color, right_count in features[right_graph].items():
                    total += (
                        left_count
                        * sim[left_idx, color_to_idx[right_color]]
                        * right_count
                    )
            raw[left_graph, right_graph] = total

    denom = np.sqrt(np.outer(np.diag(raw), np.diag(raw)))
    norm = np.divide(raw, denom, out=np.zeros_like(raw), where=denom > 0)
    return raw, norm


def pull_pair_unit(embeddings: np.ndarray, left: int, right: int, step: float) -> None:
    left_vec = embeddings[left].copy()
    right_vec = embeddings[right].copy()
    dist = float(np.linalg.norm(left_vec - right_vec))
    if dist <= 1.0e-12:
        return

    target_dist = max(0.0, dist - step)
    if target_dist <= 1.0e-12:
        merged = left_vec + right_vec
        merged_norm = float(np.linalg.norm(merged))
        if merged_norm <= 1.0e-12:
            merged = left_vec
            merged_norm = float(np.linalg.norm(merged))
        embeddings[left] = merged / merged_norm
        embeddings[right] = embeddings[left]
        return

    midpoint = left_vec + right_vec
    midpoint_norm = float(np.linalg.norm(midpoint))
    if midpoint_norm <= 1.0e-12:
        midpoint = left_vec
        midpoint_norm = float(np.linalg.norm(midpoint))
    center = midpoint / midpoint_norm

    side = left_vec - float(np.dot(left_vec, center)) * center
    side_norm = float(np.linalg.norm(side))
    if side_norm <= 1.0e-12:
        embeddings[left] = center
        embeddings[right] = center
        return
    side = side / side_norm

    half_angle = np.arcsin(np.clip(target_dist / 2.0, 0.0, 1.0))
    center_scale = np.cos(half_angle)
    side_scale = np.sin(half_angle)
    embeddings[left] = center_scale * center + side_scale * side
    embeddings[right] = center_scale * center - side_scale * side


def embedding_pull_kernel(
    features: list[Counter], pull_step: float = PULL_STEP
) -> tuple[np.ndarray, int, int]:
    color_keys = sorted(set().union(*(set(feature.keys()) for feature in features)))
    color_to_idx = {key: idx for idx, key in enumerate(color_keys)}
    num_colors = len(color_keys)
    embeddings = np.eye(num_colors, dtype=np.float64)

    update_count = 0
    for feature in features:
        present = sorted(color_to_idx[key] for key in feature)
        for left_pos, left_idx in enumerate(present):
            for right_idx in present[left_pos + 1 :]:
                pull_pair_unit(embeddings, left_idx, right_idx, pull_step)
                update_count += 1

    counts = np.zeros((len(features), num_colors), dtype=np.float64)
    for graph_idx, feature in enumerate(features):
        for key, count in feature.items():
            counts[graph_idx, color_to_idx[key]] = float(count)

    graph_repr = counts @ embeddings
    norms = np.linalg.norm(graph_repr, axis=1, keepdims=True)
    graph_repr = np.divide(
        graph_repr, norms, out=np.zeros_like(graph_repr), where=norms > 0
    )
    kernel = np.clip(graph_repr @ graph_repr.T, -1.0, 1.0)
    return kernel, num_colors, update_count


def scores_for_order(
    order: int, h_values: list[int], pull_step: float
) -> tuple[list[dict], list[dict], dict]:
    graphs = [build_path(labels) for _, labels in GRAPH_SPECS]
    matrix_rows = []
    embedding_rows = []
    matrix_series = {
        "hard": {label: [] for _, _, label in PAIRS},
        "soft": {label: [] for _, _, label in PAIRS},
    }
    embedding_series = {
        "hard": {label: [] for _, _, label in PAIRS},
        "embedding_pull": {label: [] for _, _, label in PAIRS},
    }
    metadata = []

    for h in h_values:
        features = cumulative_features(graphs, order, h)
        hard_raw, hard_norm = hard_kernel(features)

        matrix_keys, sim = matrix_soft_similarity(features, step=pull_step)
        matrix_soft_raw, matrix_soft_norm = matrix_soft_kernel(features, matrix_keys, sim)

        embedding_soft_norm, num_colors, update_count = embedding_pull_kernel(
            features, pull_step=pull_step
        )
        metadata.append(
            {
                "order": f"{order}-WL",
                "h": h,
                "num_colors": num_colors,
                "pull_updates": update_count,
            }
        )

        for left, right, label in PAIRS:
            matrix_series["hard"][label].append(float(hard_norm[left, right]))
            matrix_series["soft"][label].append(float(matrix_soft_norm[left, right]))
            embedding_series["hard"][label].append(float(hard_norm[left, right]))
            embedding_series["embedding_pull"][label].append(
                float(embedding_soft_norm[left, right])
            )
            matrix_rows.append(
                {
                    "order": f"{order}-WL",
                    "h": h,
                    "pair": label,
                    "hard_raw": float(hard_raw[left, right]),
                    "hard_norm": float(hard_norm[left, right]),
                    "soft_raw": float(matrix_soft_raw[left, right]),
                    "soft_norm": float(matrix_soft_norm[left, right]),
                }
            )
            embedding_rows.append(
                {
                    "order": f"{order}-WL",
                    "h": h,
                    "pair": label,
                    "num_colors": num_colors,
                    "pull_updates": update_count,
                    "pull_step": pull_step,
                    "hard_raw": float(hard_raw[left, right]),
                    "hard_norm": float(hard_norm[left, right]),
                    "embedding_pull_soft_norm": float(
                        embedding_soft_norm[left, right]
                    ),
                }
            )

    return matrix_rows, embedding_rows, {
        "matrix": matrix_series,
        "embedding": embedding_series,
        "metadata": metadata,
    }


def plot_series(
    order: int,
    h_values: list[int],
    series: dict,
    soft_key: str,
    soft_title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), sharex=True)
    title_suffix = "cumulative t=0..h"
    fig.suptitle(
        f"{order}-WL Synthetic Matching Scores ({title_suffix})",
        fontsize=12.8,
        fontweight="bold",
    )
    styles = {
        "G1-G2": {"color": "#2563eb", "marker": "o"},
        "G1-G3": {"color": "#d97706", "marker": "s"},
        "G1-G4": {"color": "#059669", "marker": "^"},
    }
    panels = [
        (axes[0], "hard", "Hard normalized"),
        (axes[1], soft_key, soft_title),
    ]
    for ax, mode, panel_title in panels:
        for label in ["G1-G2", "G1-G3", "G1-G4"]:
            ax.plot(
                h_values,
                series[mode][label],
                linewidth=2.2,
                markersize=6,
                label=label,
                **styles[label],
            )
        ax.set_title(panel_title)
        ax.set_xlabel("h")
        ax.set_xticks(h_values)
        ax.grid(True, alpha=0.28)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("normalized score")
    axes[1].legend(frameon=False, loc="best")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/synthetic_wl_score_plots"),
        help="Directory where plots and CSV files are written.",
    )
    parser.add_argument(
        "--max-h",
        type=int,
        default=4,
        help="Maximum h value. The script plots h=0..max_h.",
    )
    parser.add_argument(
        "--pull-step",
        type=float,
        default=PULL_STEP,
        help="Distance reduction applied to co-occurring embedding colors.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    h_values = list(range(args.max_h + 1))

    all_matrix_rows = []
    all_embedding_rows = []
    all_metadata = []
    for order in (1, 2):
        matrix_rows, embedding_rows, bundle = scores_for_order(
            order, h_values, args.pull_step
        )
        all_matrix_rows.extend(matrix_rows)
        all_embedding_rows.extend(embedding_rows)
        all_metadata.extend(bundle["metadata"])

        plot_series(
            order,
            h_values,
            bundle["matrix"],
            "soft",
            "Matrix soft normalized",
            args.out_dir / f"synthetic_{order}wl_scores_h0_{args.max_h}.png",
        )
        plot_series(
            order,
            h_values,
            bundle["embedding"],
            "embedding_pull",
            "Embedding-pull soft normalized",
            args.out_dir
            / f"synthetic_{order}wl_embedding_pull_scores_h0_{args.max_h}.png",
        )

    write_csv(
        args.out_dir / f"synthetic_wl_scores_h0_{args.max_h}.csv",
        all_matrix_rows,
        ["order", "h", "pair", "hard_raw", "hard_norm", "soft_raw", "soft_norm"],
    )
    write_csv(
        args.out_dir / f"synthetic_wl_embedding_pull_scores_h0_{args.max_h}.csv",
        all_embedding_rows,
        [
            "order",
            "h",
            "pair",
            "num_colors",
            "pull_updates",
            "pull_step",
            "hard_raw",
            "hard_norm",
            "embedding_pull_soft_norm",
        ],
    )
    write_csv(
        args.out_dir / "synthetic_wl_embedding_pull_metadata.csv",
        all_metadata,
        ["order", "h", "num_colors", "pull_updates"],
    )

    print(f"Wrote synthetic WL plots and CSV files to {args.out_dir}")


if __name__ == "__main__":
    main()
