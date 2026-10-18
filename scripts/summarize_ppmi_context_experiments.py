#!/usr/bin/env python3
"""Combine sampled and exhaustive PPMI artifacts into one experiment report."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def display(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, list):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sampled-performance",
        type=Path,
        default=ROOT
        / "context_aware_wl/ppmi_gin_learned_genneg_analysis/performance/ppmi_class_performance.csv",
    )
    parser.add_argument(
        "--pair-diagnostics",
        type=Path,
        default=ROOT
        / "context_aware_wl/ppmi_gin_learned_genneg_analysis/ppmi_pair_proportions_by_class.csv",
    )
    parser.add_argument(
        "--exhaustive-dir",
        type=Path,
        default=ROOT / "context_aware_wl/ppmi_gin_learned_genneg_exhaustive_analysis",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "context_aware_wl/PPMI_CONTEXT_EXPERIMENT_RESULTS.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sampled = read_csv(args.sampled_performance)
    pairs = read_csv(args.pair_diagnostics)
    macro = read_csv(args.exhaustive_dir / "exhaustive_threshold_macro_summary.csv")
    selected = read_csv(
        args.exhaustive_dir / "exhaustive_validation_selected_by_dataset.csv"
    )
    exhaustive_classes = read_csv(
        args.exhaustive_dir / "exhaustive_class_performance.csv"
    )
    run_args_path = (
        ROOT
        / "context_aware_wl/runs/ppmi_gin_learned_genneg_exhaustive_t0_mutag/run_args.json"
    )
    run_args = json.loads(run_args_path.read_text(encoding="utf-8"))
    dataset_names = [row["dataset"] for row in selected]
    all_configs = read_csv(ROOT / "configs/ppmi_gin_learned_all7.csv")
    configs = [row for row in all_configs if row["dataset"] in dataset_names]

    def hp(
        group: str,
        name: str,
        value: object,
        scope: str,
        note: str = "",
    ) -> dict[str, object]:
        return {
            "group": group,
            "hyperparameter": name,
            "current_value": display(value),
            "scope": scope,
            "note": note,
        }

    common_hyperparameters = [
        hp("evaluation", "seed", run_args["seed"], "all runs"),
        hp("evaluation", "cv_protocol", run_args["cv_protocol"], "all runs"),
        hp("evaluation", "cv_folds", run_args["cv_folds"], "all runs", "outer folds"),
        hp("evaluation", "splits", run_args["splits"], "all runs"),
        hp("evaluation", "train_ratio", run_args["train_ratio"], "nested split"),
        hp("evaluation", "val_ratio", run_args["val_ratio"], "nested split"),
        hp("evaluation", "epochs", run_args["epochs"], "downstream GNN"),
        hp("evaluation", "early_stopping_patience", run_args["early_stopping_patience"], "downstream GNN", "0 = disabled"),
        hp("evaluation", "include_baseline", run_args["include_baseline"], "runner", "historical co-occurrence is run separately"),
        hp("selection", "use_best_gnn_configs", run_args["use_best_gnn_configs"], "all datasets", "reuses configs/ca_gnn_current.csv"),
        hp("selection", "top_configs_per_dataset", run_args["top_configs_per_dataset"], "runner"),
        hp("selection", "config_source", "configs/ppmi_gin_learned_all7.csv", "all datasets", "fixed GIN + ca_sep profile"),
        hp("downstream", "learn_order_scalars", True, "ca_sep", "independent sigmoid learned 1-WL/2-WL scalars in [0,1]; no sum constraint"),
        hp("downstream", "order_scalar_initialization", [0.5, 0.5], "ca_sep", "zero logits initialize both order weights equally"),
        hp("downstream", "optimizer", "Adam", "GNN + contrastive module"),
        hp("downstream", "batch_size", run_args["batch_size"], "GNN"),
        hp("downstream", "learning_rate", run_args["lr"], "GNN"),
        hp("downstream", "weight_decay", run_args["weight_decay"], "GNN"),
        hp("downstream", "lr_scheduler", "StepLR", "GNN"),
        hp("downstream", "lr_decay_step", run_args["lr_decay_step"], "GNN"),
        hp("downstream", "lr_decay_gamma", run_args["lr_decay_gamma"], "GNN"),
        hp("downstream", "pooling", run_args["pooling"], "GNN", "DGCNN uses sort pooling; other backbones resolve auto internally"),
        hp("downstream", "projection_dim", run_args["projection_dim"], "contrastive projector"),
        hp("downstream", "feature_policy", run_args["feature_policy"], "node features"),
        hp("downstream", "degree_cap", run_args["degree_cap"], "feature preprocessing"),
        hp("downstream", "node_label_mask_scope", run_args["node_label_mask_scope"], "WL and GNN"),
        hp("contrastive", "contrastive_weight", run_args["contrastive_weight"], "GNN objective"),
        hp("contrastive", "contrastive_tau", run_args["contrastive_tau"], "GNN objective"),
        hp("contrastive", "wl_tau", run_args["wl_tau"], "WL similarity target"),
        hp("contrastive", "hard_quantile", run_args["hard_quantile"], "hard-pair threshold"),
        hp("contrastive", "hard_logit_boost", run_args["hard_logit_boost"], "hard pairs"),
        hp("contrastive", "hard_margin", run_args["hard_margin"], "hard pairs"),
        hp("contrastive", "hard_margin_weight", run_args["hard_margin_weight"], "hard pairs"),
        hp("context", "context_dim", run_args["context_dim"], "WL1 and WL2 color embeddings"),
        hp("context", "context_alpha", run_args["context_alpha"], "graph-color embedding"),
        hp("context", "color_pair_kernel", run_args["color_pair_kernel"], "WL context kernel"),
        hp("context", "wl2_mode", run_args["wl2_mode"], "WL2 feature construction"),
        hp("context", "context_base_mode", run_args["context_base_mode"], "all seven datasets", "forced override despite some historical ca_random_graph names"),
        hp("context", "context_weight", 0.5, "all selected context variants"),
        hp("context", "scalar_weight", 0.1, "all selected context variants"),
        hp("context", "use_idf", False, "all selected context variants"),
        hp("context", "count_power", 1.0, "all selected context variants"),
        hp("context", "old_soft_blend", 0.0, "all selected context variants"),
        hp("context", "similarity_scale", "cosine01", "all selected context variants"),
        hp("color pretrain", "optimizer", "AdamW", "co-occurrence and PPMI bases"),
        hp("color pretrain", "epochs", run_args["soft_wl_epochs"], "WL1 and WL2"),
        hp("color pretrain", "batch_size", run_args["soft_wl_batch_size"], "WL1 and WL2"),
        hp("color pretrain", "learning_rate", run_args["soft_wl_lr"], "WL1 and WL2"),
        hp("color pretrain", "weight_decay", run_args["soft_wl_weight_decay"], "WL1 and WL2"),
        hp("color pretrain", "temperature", run_args["soft_wl_temperature"], "SGNS logits"),
        hp("color pretrain", "negative_samples", run_args["soft_wl_negatives"], "per positive pair"),
        hp("color pretrain", "negative_distribution_power", 0.75, "negative sampler", "unigram/count distribution exponent"),
        hp("color pretrain", "initialization", run_args["soft_wl_init_mode"], "color embedding"),
        hp("sampled PPMI", "samples_per_graph", run_args["soft_wl_samples_per_graph"], "raw candidate pool per color-pretrain epoch"),
        hp("sampled PPMI", "positive_condition", "PPMI > 0", "resampling pool"),
        hp("sampled PPMI", "update_budget", "same as historical sampled co-occurrence", "positive updates"),
        hp("PPMI", "log_base", 2, "sampled and exhaustive"),
        hp("PPMI", "ppmi_power", run_args["ppmi_power"], "sampled and exhaustive"),
        hp("PPMI", "event_graph_mass", "equal per eligible graph", "joint and marginals"),
        hp("PPMI", "event_color_probability", "graph-local normalized color count", "joint and marginals"),
        hp("PPMI", "distinct_color_conditioning", True, "joint and marginals"),
        hp("PPMI", "base_objectives", "cooccur control; PPMI treatment", "controlled comparison"),
        hp("PPMI", "positive_pair_modes", "sampled; exhaustive", "PPMI treatments"),
        hp("exhaustive PPMI", "thresholds_bits", [0.0, 0.5, 1.0, 2.0], "threshold sweep"),
        hp("exhaustive PPMI", "pair_weight", "C_ij * PPMI_ij ** ppmi_power", "positive objective"),
        hp("exhaustive PPMI", "visits_per_active_pair_per_epoch", 1, "positive objective"),
        hp("disabled", "negative_schemes", run_args["negative_schemes"], "downstream augmentation", "empty = all negative/noise augmentation families disabled"),
        hp("disabled", "early_stopping", False, "downstream GNN", "all folds trained exactly 50 epochs"),
    ]

    per_dataset_hyperparameters: list[dict[str, object]] = []
    for row in configs:
        fusion = row["fusion"]
        model = row["best_model"]
        per_dataset_hyperparameters.append(
            {
                "dataset": row["dataset"],
                "model": model,
                "fusion": fusion,
                "affinity_mode": "learned" if fusion in {"ca_learned", "ca_fused_learned"} else "fixed",
                "hidden_dim": row["hidden_dim"],
                "num_layers": row["num_layers"],
                "dropout": row["dropout"],
                "sortpool_k": row["sortpool_k"] if model == "dgcnn" else "inactive",
                "context_variant_name": row["context_variant"],
                "actual_base_mode": "cooccur/PPMI",
                "h1": row["h1"],
                "h2": row["h2"],
                "wl2_pair_mode": row["wl2_pair_mode"],
                "node_label_mask": row["mask"],
                "learned_order_scalars": "independent sigmoid; init=[0.5,0.5]",
                "config_rank": row["config_rank"],
            }
        )
    write_csv(args.exhaustive_dir / "active_hyperparameters.csv", common_hyperparameters)
    write_csv(
        args.exhaustive_dir / "per_dataset_hyperparameters.csv",
        per_dataset_hyperparameters,
    )
    shared_selected = max(
        macro,
        key=lambda row: (
            f(row, "macro_exhaustive_val_acc"),
            -f(row, "ppmi_threshold"),
        ),
    )
    best_observed_test = max(macro, key=lambda row: f(row, "macro_exhaustive_test_acc"))

    lines = [
        "# PPMI Color-Context Experiment Results",
        "",
        "## Experimental contract",
        "",
        "The controlled arm uses the historical same-graph co-occurrence SGNS objective. "
        "The sampled PPMI arm keeps its update budget fixed and resamples positive pairs "
        "in proportion to positive PMI. The exhaustive arm visits every unique unordered "
        "pair above the stated threshold once per color-pretraining epoch, weighted by "
        "`C_ij * PPMI_ij`. Negative sampling, downstream CA-GNN configuration, nested "
        "five-fold protocol, and seed are held fixed.",
        "",
        "PPMI uses equal graph mass, graph-local color-count probabilities, and conditions "
        "the two draws on distinct colors: "
        "`max(log2(C_ij * G / (C_i * C_j)), 0)`.",
        "",
        "## Sampled PPMI",
        "",
        "Accuracy in this table is pooled over the paired out-of-fold predictions; "
        "the threshold-sweep table below uses the mean of fold accuracies.",
        "",
        "| Dataset | Cooccur pooled OOF acc | PPMI pooled OOF acc | Delta | Cooccur macro-F1 | PPMI macro-F1 | Delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    sampled_all = [row for row in sampled if row["class_label"] == "ALL"]
    for row in sampled_all:
        lines.append(
            f"| {row['dataset']} | {f(row, 'cooccur_accuracy'):.4f} | "
            f"{f(row, 'ppmi_accuracy'):.4f} | {f(row, 'delta_accuracy'):+.4f} | "
            f"{f(row, 'cooccur_f1'):.4f} | {f(row, 'ppmi_f1'):.4f} | "
            f"{f(row, 'delta_f1'):+.4f} |"
        )
    lines.extend(
        [
            "",
            "## Exhaustive PPMI threshold sweep",
            "",
            "Threshold selection below uses validation accuracy only; test accuracy is not "
            "used to choose a threshold.",
            "",
            "| Threshold (bits) | Macro mean-fold validation | Delta | Macro mean-fold test | Delta | Test wins |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in macro:
        lines.append(
            f"| {f(row, 'ppmi_threshold'):g} | "
            f"{f(row, 'macro_exhaustive_val_acc'):.4f} | "
            f"{f(row, 'macro_delta_val_acc'):+.4f} | "
            f"{f(row, 'macro_exhaustive_test_acc'):.4f} | "
            f"{f(row, 'macro_delta_test_acc'):+.4f} | "
            f"{row['test_wins']}/{row['datasets']} |"
        )
    lines.extend(
        [
            "",
            f"Validation selects **{f(shared_selected, 'ppmi_threshold'):g} bits** as the "
            "shared threshold. Separately, the highest observed test macro-average is at "
            f"**{f(best_observed_test, 'ppmi_threshold'):g} bits**; this is descriptive "
            "and was not used for selection.",
            "",
            "### Per-dataset validation-selected threshold",
            "",
            "Selection is among the four PPMI thresholds; the co-occurrence baseline is "
            "reported as a comparator, not as a selectable candidate.",
            "",
            "| Dataset | Threshold | Cooccur mean-fold test | Exhaustive mean-fold test | Delta | Validation delta |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    selected_threshold: dict[str, float] = {}
    for row in selected:
        selected_threshold[row["dataset"]] = f(row, "ppmi_threshold")
        lines.append(
            f"| {row['dataset']} | {f(row, 'ppmi_threshold'):g} | "
            f"{f(row, 'cooccur_test_acc_mean'):.4f} | "
            f"{f(row, 'exhaustive_test_acc_mean'):.4f} | "
            f"{f(row, 'delta_test_acc'):+.4f} | {f(row, 'delta_val_acc'):+.4f} |"
        )

    lines.extend(
        [
            "",
            "### Class-level performance at each validation-selected threshold",
            "",
            "| Dataset | Class | Threshold | Support | Delta precision | Delta recall | Delta F1 | Gained/Lost | Net correct |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in exhaustive_classes:
        if row["class_label"] == "ALL":
            continue
        threshold = f(row, "ppmi_threshold")
        if threshold != selected_threshold.get(row["dataset"]):
            continue
        lines.append(
            f"| {row['dataset']} | {row['class_label']} | {threshold:g} | "
            f"{int(float(row['support']))} | {f(row, 'delta_precision'):+.4f} | "
            f"{f(row, 'delta_recall'):+.4f} | {f(row, 'delta_f1'):+.4f} | "
            f"{row['gained_correct']}/{row['lost_correct']} | {row['net_correct']} |"
        )

    lines.extend(
        [
            "",
            "## Color-pair support by dataset and class",
            "",
            "`Significant` means positive PPMI plus a one-sided graph-presence "
            "Fisher/hypergeometric association passing Benjamini-Hochberg FDR 0.05 "
            "within that dataset/class/feature-bank family.",
            "",
            "| Dataset | Class | Feature bank | PPMI>0 pairs | PPMI>0 / observed | Significant pairs | Significant / observed | PPMI>0 / all possible | Significant / all possible |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in pairs:
        lines.append(
            f"| {row['dataset']} | {row['class_label']} | {row['feature_bank']} | "
            f"{int(float(row['ppmi_nonzero_pairs'])):,} | "
            f"{f(row, 'ppmi_nonzero_fraction_of_observed'):.4f} | "
            f"{int(float(row['ppmi_significant_nonzero_pairs'])):,} | "
            f"{f(row, 'ppmi_significant_fraction_of_observed'):.4f} | "
            f"{f(row, 'ppmi_nonzero_fraction_of_all'):.6f} | "
            f"{f(row, 'ppmi_significant_fraction_of_all'):.6f} |"
        )

    lines.extend(
        [
            "",
            "## Detailed machine-readable artifacts",
            "",
            "- `ppmi_full_analysis/performance/ppmi_class_performance.csv`: sampled PPMI class metrics.",
            "- `ppmi_full_analysis/ppmi_pair_proportions_by_class.csv`: exact pair counts and proportions.",
            "- `ppmi_exhaustive_analysis/exhaustive_threshold_summary.csv`: every dataset/threshold result.",
            "- `ppmi_exhaustive_analysis/exhaustive_class_performance.csv`: every class/threshold performance result.",
            "- `ppmi_exhaustive_analysis/exhaustive_pair_retention.csv`: supported, positive, threshold-retained, and actually visited pair counts for every dataset/bank/threshold.",
            "",
            "## Current Hyperparameters",
            "",
            "These are the parameters that were active in this experiment. Parser defaults belonging to disabled negative/noise augmentation families are intentionally not presented as active settings; the canonical raw `run_args.json` retains every parsed default.",
            "",
            "### Shared settings",
            "",
            "| Group | Hyperparameter | Current value | Scope | Note |",
            "|---|---|---|---|---|",
        ]
    )
    for row in common_hyperparameters:
        lines.append(
            f"| {row['group']} | `{row['hyperparameter']}` | `{row['current_value']}` | "
            f"{row['scope']} | {row['note']} |"
        )
    lines.extend(
        [
            "",
            "### Per-dataset settings",
            "",
            "Every row below uses the fixed `configs/ppmi_gin_learned_all7.csv` profile; none was retuned for PPMI.",
            "",
            "| Dataset | Model | Fusion | Affinity | Hidden | Layers | Dropout | SortPool k | Variant name | Actual base | h1/h2 | WL2 pairs | Mask | Learned order scalars |",
            "|---|---|---|---|---:|---:|---:|---:|---|---|---:|---|---|---|",
        ]
    )
    for row in per_dataset_hyperparameters:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['fusion']} | {row['affinity_mode']} | "
            f"{row['hidden_dim']} | {row['num_layers']} | {row['dropout']} | {row['sortpool_k']} | "
            f"{row['context_variant_name']} | {row['actual_base_mode']} | {row['h1']}/{row['h2']} | "
            f"{row['wl2_pair_mode']} | `{row['node_label_mask']}` | {row['learned_order_scalars']} |"
        )
    lines.extend(
        [
            "",
            "Machine-readable versions: `ppmi_gin_learned_genneg_analysis/active_hyperparameters.csv` and `ppmi_gin_learned_genneg_analysis/per_dataset_hyperparameters.csv`. Full parser state: `runs/ppmi_gin_learned_genneg_exhaustive_t0_mutag/run_args.json`.",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
