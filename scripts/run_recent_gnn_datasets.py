#!/usr/bin/env python3
"""Run WL-kernel label analysis on common graph-classification benchmarks.

The script intentionally uses bounded, class-balanced samples. Higher-order WL is
expensive on large graphs, so selected graphs are filtered by ``--max-nodes``.
"""
import argparse
import math
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


DATASETS = [
    "MUTAG",
    "PTC_MR",
    "NCI1",
    "PROTEINS",
    "ENZYMES",
    "COLLAB",
    "IMDB-BINARY",
    "IMDB-MULTI",
    "REDDIT-BINARY",
    "REDDIT-MULTI-5K",
]


def build_adj_list(data):
    edge_index = data.edge_index.numpy()
    n = int(data.num_nodes)
    graph = {i: set() for i in range(n)}
    for u, v in edge_index.T:
        u = int(u)
        v = int(v)
        if u != v:
            graph[u].add(v)
            graph[v].add(u)
    return {k: sorted(v) for k, v in graph.items()}


def normalize_kernel(K):
    diag = np.diag(K)
    denom = np.sqrt(np.outer(diag, diag))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom == 0, 0.0, K / denom)


def dot_features(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0) for k, v in a.items())


def kernel_from_features(features):
    n = len(features)
    K = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            value = dot_features(features[i], features[j])
            K[i, j] = value
            K[j, i] = value
    return K, normalize_kernel(K)


def compress_one(signature, mapping):
    color = mapping.get(signature)
    if color is None:
        color = len(mapping)
        mapping[signature] = color
    return color


def wl1_features(graphs, h):
    colors = [{v: 0 for v in graph} for graph in graphs]
    features = [Counter({(0, 0): len(graph)}) for graph in graphs]

    for t in range(1, h + 1):
        mapping = {}
        new_colors = []
        for graph, graph_colors in zip(graphs, colors):
            next_colors = {}
            for v in sorted(graph):
                signature = (graph_colors[v], tuple(sorted(graph_colors[u] for u in graph[v])))
                next_colors[v] = compress_one(signature, mapping)
            new_colors.append(next_colors)
        colors = new_colors
        for idx, graph_colors in enumerate(colors):
            for color, count in Counter(graph_colors.values()).items():
                features[idx][(t, color)] += count
    return [dict(feature) for feature in features]


def initial_wl2_colors(graphs):
    mapping = {}
    colors = []
    for graph in graphs:
        graph_colors = {}
        for u in sorted(graph):
            neigh = set(graph[u])
            for v in sorted(graph):
                signature = (u == v, v in neigh)
                graph_colors[(u, v)] = compress_one(signature, mapping)
        colors.append(graph_colors)
    return colors


def wl2_features(graphs, h):
    colors = initial_wl2_colors(graphs)
    features = []
    for graph_colors in colors:
        feature = Counter()
        for color, count in Counter(graph_colors.values()).items():
            feature[(0, color)] += count
        features.append(feature)

    for t in range(1, h + 1):
        mapping = {}
        new_colors = []
        for graph, graph_colors in zip(graphs, colors):
            nodes = sorted(graph)
            next_colors = {}
            for u in nodes:
                for v in nodes:
                    pair_counts = Counter((graph_colors[(u, w)], graph_colors[(w, v)]) for w in nodes)
                    signature = (graph_colors[(u, v)], tuple(sorted(pair_counts.items())))
                    next_colors[(u, v)] = compress_one(signature, mapping)
            new_colors.append(next_colors)
        colors = new_colors
        for idx, graph_colors in enumerate(colors):
            for color, count in Counter(graph_colors.values()).items():
                features[idx][(t, color)] += count
    return [dict(feature) for feature in features]


def initial_wl3_colors(graphs):
    mapping = {}
    colors = []
    for graph in graphs:
        graph_colors = {}
        nodes = sorted(graph)
        adjacency = {u: set(graph[u]) for u in nodes}
        for a in nodes:
            for b in nodes:
                for c in nodes:
                    signature = (
                        a == b,
                        a == c,
                        b == c,
                        b in adjacency[a],
                        c in adjacency[a],
                        c in adjacency[b],
                    )
                    graph_colors[(a, b, c)] = compress_one(signature, mapping)
        colors.append(graph_colors)
    return colors


def wl3_features(graphs, h):
    """Compute 3-WL ordered-triple histogram features.

    For each triple (a,b,c), the refinement signature uses the multiset over all
    replacement nodes x of colors for (x,b,c), (a,x,c), and (a,b,x).
    """
    colors = initial_wl3_colors(graphs)
    features = []
    for graph_colors in colors:
        feature = Counter()
        for color, count in Counter(graph_colors.values()).items():
            feature[(0, color)] += count
        features.append(feature)

    for t in range(1, h + 1):
        mapping = {}
        new_colors = []
        for graph, graph_colors in zip(graphs, colors):
            nodes = sorted(graph)
            next_colors = {}
            for a in nodes:
                for b in nodes:
                    for c in nodes:
                        replacement_counts = Counter(
                            (
                                graph_colors[(x, b, c)],
                                graph_colors[(a, x, c)],
                                graph_colors[(a, b, x)],
                            )
                            for x in nodes
                        )
                        signature = (graph_colors[(a, b, c)], tuple(sorted(replacement_counts.items())))
                        next_colors[(a, b, c)] = compress_one(signature, mapping)
            new_colors.append(next_colors)
        colors = new_colors
        for idx, graph_colors in enumerate(colors):
            for color, count in Counter(graph_colors.values()).items():
                features[idx][(t, color)] += count
    return [dict(feature) for feature in features]


def balanced_indices(labels, sizes, max_graphs, max_nodes, seed):
    rng = np.random.default_rng(seed)
    unique = np.unique(labels)
    per_class = max(1, max_graphs // len(unique))
    selected = []
    skipped_by_size = 0

    for label in unique:
        candidates = np.where(labels == label)[0]
        if max_nodes is not None:
            before = len(candidates)
            candidates = np.array([idx for idx in candidates if sizes[idx] <= max_nodes], dtype=int)
            skipped_by_size += before - len(candidates)
        if len(candidates) == 0:
            continue
        take = min(per_class, len(candidates))
        selected.extend(rng.choice(candidates, size=take, replace=False).tolist())

    if len(selected) < max_graphs:
        chosen = set(selected)
        candidates = np.array([idx for idx in range(len(labels)) if idx not in chosen], dtype=int)
        if max_nodes is not None:
            candidates = np.array([idx for idx in candidates if sizes[idx] <= max_nodes], dtype=int)
        if len(candidates) > 0:
            take = min(max_graphs - len(selected), len(candidates))
            selected.extend(rng.choice(candidates, size=take, replace=False).tolist())

    selected = np.array(sorted(selected), dtype=int)
    return selected, skipped_by_size


def analyze_kernel(K, labels, kernel_name):
    same = []
    diff = []
    n = len(labels)
    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] == labels[j]:
                same.append(K[i, j])
            else:
                diff.append(K[i, j])
    same = np.asarray(same, dtype=float)
    diff = np.asarray(diff, dtype=float)
    mean_same = float(np.mean(same)) if len(same) else math.nan
    mean_diff = float(np.mean(diff)) if len(diff) else math.nan
    p_value = math.nan
    if len(same) and len(diff):
        _, p_value = stats.ttest_ind(same, diff, equal_var=False)
        p_value = float(p_value)
    return {
        "kernel": kernel_name,
        "same_count": int(len(same)),
        "diff_count": int(len(diff)),
        "same_mean": mean_same,
        "diff_mean": mean_diff,
        "mean_diff": mean_same - mean_diff,
        "ratio": mean_same / mean_diff if mean_diff else math.nan,
        "p_value": p_value,
    }


def covariance_matrix(K, labels):
    unique = np.unique(labels)
    cov = np.zeros((len(unique), len(unique)), dtype=float)
    for i, label_i in enumerate(unique):
        idx_i = np.where(labels == label_i)[0]
        for j, label_j in enumerate(unique):
            idx_j = np.where(labels == label_j)[0]
            cov[i, j] = np.mean(K[np.ix_(idx_i, idx_j)])
    return unique, cov


def fmt(value, digits=4):
    if value is None or not np.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}"


def fmt_p(value):
    if value is None or not np.isfinite(value):
        return "NA"
    return f"{value:.2e}"


def distribution_text(labels):
    unique, counts = np.unique(labels, return_counts=True)
    return ", ".join(f"{int(label)}:{int(count)}" for label, count in zip(unique, counts))


def matrix_block(classes, cov):
    header = "     " + " ".join(f"{int(c):>8}" for c in classes)
    rows = [header]
    for label, row in zip(classes, cov):
        rows.append(f"{int(label):>4} " + " ".join(f"{v:>8.3f}" for v in row))
    return "\n".join(rows)


def safe_filename(name):
    return name.lower().replace("-", "_")


def plot_covariance_matrices(result, out_path):
    names = result["kernel_names"]
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4))
    if len(names) == 1:
        axes = [axes]

    all_values = np.concatenate([result["covariances"][name][1].ravel() for name in names])
    vmin = float(np.min(all_values))
    vmax = float(np.max(all_values))

    for ax, name in zip(axes, names):
        classes, cov = result["covariances"][name]
        im = ax.imshow(cov, cmap="viridis", aspect="auto", vmin=vmin, vmax=vmax)
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Mean K")

        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([str(int(c)) for c in classes])
        ax.set_yticklabels([str(int(c)) for c in classes])
        ax.set_xlabel("Class")
        ax.set_ylabel("Class")
        ax.set_title(name, fontsize=11, fontweight="bold")

        threshold = (vmin + vmax) / 2.0
        for i in range(len(classes)):
            for j in range(len(classes)):
                color = "black" if cov[i, j] > threshold else "white"
                ax.text(
                    j,
                    i,
                    f"{cov[i, j]:.3f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9,
                    fontweight="bold",
                )

    fig.suptitle(f"{result['name']} - Covariance Matrices", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_dataset(name, args):
    from torch_geometric.datasets import TUDataset

    dataset = TUDataset(root=str(args.data_root), name=name)
    labels = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
    sizes = np.array([int(dataset[i].num_nodes) for i in range(len(dataset))], dtype=int)
    indices, skipped_by_size = balanced_indices(
        labels,
        sizes,
        max_graphs=args.max_graphs,
        max_nodes=args.max_nodes,
        seed=args.seed,
    )
    if len(indices) < 2 or len(np.unique(labels[indices])) < 2:
        raise RuntimeError(f"not enough selected graphs/classes after max_nodes={args.max_nodes}")

    selected_labels = labels[indices]
    graphs = [build_adj_list(dataset[int(i)]) for i in indices]
    print(f"{name}: selected {len(indices)} / {len(dataset)} graphs; labels {distribution_text(selected_labels)}")

    features_1wl = wl1_features(graphs, args.h1)
    K1, K1n = kernel_from_features(features_1wl)
    features_2wl = wl2_features(graphs, args.h2)
    K2, K2n = kernel_from_features(features_2wl)

    kernel_items = [("1-WL", K1, K1n), ("2-WL", K2, K2n)]
    if args.include_3wl:
        features_3wl = wl3_features(graphs, args.h3)
        K3, K3n = kernel_from_features(features_3wl)
        kernel_items.append(("3-WL", K3, K3n))

    combined_name = "+".join(name for name, _, _ in kernel_items)
    Kc = normalize_kernel(sum(Kn for _, _, Kn in kernel_items) / len(kernel_items))
    kernel_items.append((combined_name, Kc, Kc))

    analyses = [
        analyze_kernel(Kn, selected_labels, kernel_name)
        for kernel_name, _, Kn in kernel_items
    ]
    covariances = {}
    for kernel_name, _, Kn in kernel_items:
        classes, cov = covariance_matrix(Kn, selected_labels)
        covariances[kernel_name] = (classes, cov)

    out_npz = args.results_dir / f"wl_{args.prefix}_{safe_filename(name)}.npz"
    save_dict = dict(
        ids=indices,
        labels=selected_labels,
        K_1wl=K1,
        Knorm_1wl=K1n,
        K_2wl=K2,
        Knorm_2wl=K2n,
        Knorm_combined=Kc,
    )
    if args.include_3wl:
        save_dict["K_3wl"] = K3
        save_dict["Knorm_3wl"] = K3n
    np.savez_compressed(out_npz, **save_dict)

    out_png = args.results_dir / f"wl_cov_{args.prefix}_{safe_filename(name)}.png"
    result = {
        "name": name,
        "total_graphs": len(dataset),
        "selected_graphs": len(indices),
        "skipped_by_size": skipped_by_size,
        "total_distribution": distribution_text(labels),
        "selected_distribution": distribution_text(selected_labels),
        "avg_nodes_selected": float(np.mean([len(graph) for graph in graphs])),
        "analyses": analyses,
        "covariances": covariances,
        "kernel_names": [kernel_name for kernel_name, _, _ in kernel_items],
        "npz": out_npz,
        "png": out_png,
    }
    plot_covariance_matrices(result, out_png)

    return result


def write_report(results, args):
    report_path = args.report
    lines = [
        "# WL Kernel Analysis Report: Common Recent GNN Datasets",
        "",
        "## Dataset Selection",
        "",
        "Recent graph-level GNN papers still commonly mix classic TUDataset graph-classification benchmarks with newer suites such as OGB, LRGB, and Benchmarking GNNs. This run uses selected TUDataset graph-classification datasets so the existing WL-kernel pipeline can be applied consistently.",
        "",
        "References used for dataset choice:",
        "- GIN / classic GNN graph classification benchmark set: https://cs.stanford.edu/people/jure/pubs/gin-iclr19.pdf",
        "- TUDataset collection for graph kernels and graph neural networks: https://chrsmrrs.github.io/datasets/",
        "- Open Graph Benchmark overview: https://snap-stanford.github.io/ogb-web/",
        "- Recent graph-level papers also report OGB/LRGB/ZINC/MNIST/CIFAR10/PATTERN/CLUSTER; see one 2025 example: https://arxiv.org/html/2502.09263",
        "- DD was considered, but excluded from this default batch because only 11 graphs have <=45 nodes and all are from one class, making same-vs-different label analysis invalid under the shared 2-WL configuration.",
        "",
        "## Run Configuration",
        "",
        f"- Datasets requested: {', '.join(args.datasets)}",
        f"- Max graphs per dataset: {args.max_graphs}",
        f"- Class-balanced sampling: yes, then filled from remaining eligible graphs",
        f"- Max nodes per selected graph: {args.max_nodes}",
        f"- 1-WL iterations: h={args.h1}",
        f"- 2-WL iterations: h={args.h2}",
        f"- 3-WL included: {'yes' if args.include_3wl else 'no'}",
        f"- 3-WL iterations: h={args.h3}" if args.include_3wl else "- 3-WL iterations: not run",
        "- Combined kernel: normalize(mean of included normalized WL kernels)",
        "- Significance test: Welch two-sample t-test on upper-triangle same-label vs different-label kernel values",
        "",
        "## Executive Summary",
        "",
    ]

    kernel_names = results[0]["kernel_names"] if results else []
    header = "| Dataset | Graphs Used | Classes | " + " | ".join(
        f"{name} Diff | {name} p" for name in kernel_names
    ) + " |"
    separator = "|---|---:|---:|" + "|".join("---:|---:" for _ in kernel_names) + "|"
    lines.extend([header, separator])

    for result in results:
        classes = len(result["selected_distribution"].split(", "))
        by_kernel = {item["kernel"]: item for item in result["analyses"]}
        cells = [result["name"], str(result["selected_graphs"]), str(classes)]
        for kernel_name in result["kernel_names"]:
            cells.extend([fmt(by_kernel[kernel_name]["mean_diff"]), fmt_p(by_kernel[kernel_name]["p_value"])])
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(["", "---", ""])

    for result in results:
        lines.extend(
            [
                f"## Dataset: {result['name']}",
                "",
                "### Dataset Statistics",
                f"- Total graphs in PyG TUDataset: {result['total_graphs']}",
                f"- Graphs used: {result['selected_graphs']}",
                f"- Total class distribution: {result['total_distribution']}",
                f"- Used class distribution: {result['selected_distribution']}",
                f"- Average selected nodes: {result['avg_nodes_selected']:.1f}",
                f"- Graphs skipped by node cap during balanced pass: {result['skipped_by_size']}",
                f"- Covariance plot: `{result['png'].as_posix()}`",
                "",
                "### Results",
                "",
            ]
        )
        for item in result["analyses"]:
            significant = "YES" if np.isfinite(item["p_value"]) and item["p_value"] < 0.05 else "NO"
            lines.extend(
                [
                    f"#### {item['kernel']} Kernel",
                    "| Metric | Value |",
                    "|---|---:|",
                    f"| Same-Label Pairs | {item['same_count']} |",
                    f"| Different-Label Pairs | {item['diff_count']} |",
                    f"| Same-Label Mean K | {fmt(item['same_mean'])} |",
                    f"| Different-Label Mean K | {fmt(item['diff_mean'])} |",
                    f"| Mean Difference | {fmt(item['mean_diff'])} |",
                    f"| Ratio (same/diff) | {fmt(item['ratio'])}x |",
                    f"| Significant (p<0.05) | {significant} |",
                    f"| p-value | {fmt_p(item['p_value'])} |",
                    "",
                ]
            )
        lines.extend(["### Covariance Matrices", ""])
        for kernel_name, (classes, cov) in result["covariances"].items():
            lines.extend([f"#### {kernel_name}", "```", matrix_block(classes, cov), "```", ""])
        lines.extend(["---", ""])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-graphs", type=int, default=120)
    parser.add_argument("--max-nodes", type=int, default=45)
    parser.add_argument("--h1", type=int, default=3)
    parser.add_argument("--h2", type=int, default=1)
    parser.add_argument("--h3", type=int, default=1)
    parser.add_argument("--include-3wl", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--data-root", type=Path, default=Path("data/TUDataset"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--report", type=Path, default=Path("WL_KERNEL_RECENT_GNN_DATASETS.md"))
    parser.add_argument("--prefix", type=str, default="recent")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    args = parser.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    results = []
    failures = []
    for name in args.datasets:
        try:
            results.append(run_dataset(name, args))
        except Exception as exc:
            print(f"{name}: FAILED: {exc}")
            failures.append((name, str(exc)))

    report_path = write_report(results, args)
    print(f"Saved report to {report_path}")
    if failures:
        print("Failures:")
        for name, message in failures:
            print(f"  {name}: {message}")


if __name__ == "__main__":
    main()
