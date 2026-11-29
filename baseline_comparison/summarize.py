from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts"
RUN_ROOT = ARTIFACT_ROOT / "runs"
OUTPUT_ROOT = ARTIFACT_ROOT / "summary"
DATASETS = ("bace", "bbbp", "tox21", "clintox", "hiv", "sider")
SEEDS = (42, 43, 44)
MODEL_META = {
    "dmpnn": {
        "display": "D-MPNN (Chemprop)",
        "family": "D-MPNN",
        "initialization": "Scratch",
    },
    "gin_scratch": {
        "display": "GIN (shared scratch)",
        "family": "GIN",
        "initialization": "Scratch",
    },
    "attrmasking": {
        "display": "AttrMasking",
        "family": "GIN",
        "initialization": "Pretrained",
    },
    "mgssl": {
        "display": "MGSSL",
        "family": "GIN",
        "initialization": "Pretrained",
    },
    "molclr_scratch": {
        "display": "MolCLR backbone (scratch)",
        "family": "MolCLR GIN",
        "initialization": "Scratch",
    },
    "molclr": {
        "display": "MolCLR",
        "family": "MolCLR GIN",
        "initialization": "Pretrained",
    },
    "ours": {
        "display": "CCT-Fusion (ours)",
        "family": "GIN+RWSE / FG-PPGN fusion",
        "initialization": "Explore 2",
    },
    "ours_anchor": {
        "display": "GIN+RWSE anchor (Explore 2)",
        "family": "GIN+RWSE",
        "initialization": "Explore 2 mixed",
    },
}


def collect_run_rows(allow_incomplete: bool) -> pd.DataFrame:
    rows = []
    missing = []
    for model in [name for name in MODEL_META if name not in {"ours", "ours_anchor"}]:
        for dataset in DATASETS:
            for seed in SEEDS:
                path = RUN_ROOT / dataset / model / f"seed_{seed}" / "metrics.json"
                if not path.exists():
                    missing.append(str(path.relative_to(PROJECT_ROOT)))
                    continue
                metrics = json.loads(path.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "seed": seed,
                        "test_roc_auc": float(metrics["test_roc_auc"]),
                        "best_epoch": metrics.get("best_epoch"),
                        "training_seconds": metrics.get("training_seconds"),
                    }
                )
    if missing and not allow_incomplete:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"Missing {len(missing)} completed runs:\n{preview}")

    ours = pd.read_csv(ARTIFACT_ROOT / "ours_explore2_filtered" / "per_seed.csv")
    for row in ours.itertuples(index=False):
        rows.append(
            {
                "dataset": row.dataset,
                "model": "ours",
                "seed": int(row.seed),
                "test_roc_auc": float(row.filtered_test_roc_auc),
                "best_epoch": None,
                "training_seconds": None,
            }
        )
        rows.append(
            {
                "dataset": row.dataset,
                "model": "ours_anchor",
                "seed": int(row.seed),
                "test_roc_auc": float(row.filtered_student_roc_auc),
                "best_epoch": None,
                "training_seconds": None,
            }
        )
    frame = pd.DataFrame(rows)
    if missing:
        print(f"WARNING: {len(missing)} incomplete run(s)")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    per_seed = collect_run_rows(args.allow_incomplete)
    for column in ("display", "family", "initialization"):
        per_seed[column] = per_seed["model"].map(
            {name: meta[column] for name, meta in MODEL_META.items()}
        )
    per_seed.to_csv(OUTPUT_ROOT / "per_seed_results.csv", index=False)

    summary = (
        per_seed.groupby(
            ["dataset", "model", "display", "family", "initialization"], sort=False
        )["test_roc_auc"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(
            columns={
                "mean": "test_roc_auc_mean",
                "std": "test_roc_auc_std",
                "count": "seed_count",
            }
        )
    )
    summary["formatted"] = summary.apply(
        lambda row: f"{row.test_roc_auc_mean:.4f} ± {row.test_roc_auc_std:.4f}"
        if row.seed_count > 1
        else f"{row.test_roc_auc_mean:.4f}",
        axis=1,
    )
    summary.to_csv(OUTPUT_ROOT / "aggregated_results.csv", index=False)

    table = summary.pivot(index=["display", "initialization"], columns="dataset", values="formatted")
    table = table.reindex(columns=list(DATASETS))
    table.to_csv(OUTPUT_ROOT / "paper_table.csv")

    numeric = summary.pivot(index="model", columns="dataset", values="test_roc_auc_mean")
    numeric = numeric.reindex(columns=list(DATASETS))
    ranks = numeric.rank(axis=0, ascending=False, method="average")
    ranking = pd.DataFrame(
        {
            "model": numeric.index,
            "display": [MODEL_META[name]["display"] for name in numeric.index],
            "mean_dataset_roc_auc": numeric.mean(axis=1),
            "average_rank": ranks.mean(axis=1),
            "datasets_reported": numeric.notna().sum(axis=1),
        }
    ).sort_values(["average_rank", "mean_dataset_roc_auc"], ascending=[True, False])
    ranking.to_csv(OUTPUT_ROOT / "model_ranking.csv", index=False)

    effects = []
    for pretrained, scratch in (
        ("attrmasking", "gin_scratch"),
        ("mgssl", "gin_scratch"),
        ("molclr", "molclr_scratch"),
    ):
        left = per_seed.loc[per_seed.model == pretrained, ["dataset", "seed", "test_roc_auc"]]
        right = per_seed.loc[per_seed.model == scratch, ["dataset", "seed", "test_roc_auc"]]
        paired = left.merge(right, on=["dataset", "seed"], suffixes=("_pretrained", "_scratch"))
        paired["delta"] = paired.test_roc_auc_pretrained - paired.test_roc_auc_scratch
        for dataset, group in paired.groupby("dataset", sort=False):
            effects.append(
                {
                    "dataset": dataset,
                    "pretrained_model": MODEL_META[pretrained]["display"],
                    "scratch_model": MODEL_META[scratch]["display"],
                    "paired_delta_mean": group.delta.mean(),
                    "paired_delta_std": group.delta.std(ddof=1),
                    "positive_seed_count": int((group.delta > 0).sum()),
                    "seed_count": len(group),
                }
            )
    pd.DataFrame(effects).to_csv(OUTPUT_ROOT / "pretraining_effects.csv", index=False)

    comparisons = []
    # The Explore 2 anchor is an internal component/ablation of our method,
    # not an external baseline.  Keep it in the main table and ranking, but do
    # not let it define the "best baseline" comparison against CCT-Fusion.
    baseline_models = [
        name for name in MODEL_META if name not in {"ours", "ours_anchor"}
    ]
    for dataset in DATASETS:
        dataset_rows = summary[summary.dataset == dataset]
        baseline_rows = dataset_rows[dataset_rows.model.isin(baseline_models)]
        if baseline_rows.empty or "ours" not in set(dataset_rows.model):
            continue
        best = baseline_rows.loc[baseline_rows.test_roc_auc_mean.idxmax()]
        ours = dataset_rows[dataset_rows.model == "ours"].iloc[0]
        comparisons.append(
            {
                "dataset": dataset,
                "ours_mean": ours.test_roc_auc_mean,
                "best_baseline": best.display,
                "best_baseline_mean": best.test_roc_auc_mean,
                "ours_minus_best_baseline": ours.test_roc_auc_mean - best.test_roc_auc_mean,
            }
        )
    pd.DataFrame(comparisons).to_csv(OUTPUT_ROOT / "ours_vs_best_baseline.csv", index=False)

    manifest = {
        "datasets": list(DATASETS),
        "seeds": list(SEEDS),
        "metric": "macro ROC-AUC over tasks with both classes in the held-out test split",
        "uncertainty": "sample standard deviation across training seeds",
        "split": "existing DeepChem-compatible scaffold 80/10/10 split",
        "filter": "num_atoms <= 100; one unsupported dummy-atom ClinTox molecule also excluded",
        "selection": "validation ROC-AUC only; no test-time model selection",
        "model_metadata": MODEL_META,
    }
    (OUTPUT_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(table.to_string())
    print("\nRanking\n", ranking.to_string(index=False))


if __name__ == "__main__":
    main()
