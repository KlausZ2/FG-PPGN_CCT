from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from run_ppmi_context_full import (  # noqa: E402
    DEFAULT_DATASETS,
    Task,
    task_command,
)


FIXED_DATASETS = [
    "MUTAG",
    "PTC_MR",
    "ENZYMES",
    "IMDB-BINARY",
    "COX2",
    "PROTEINS",
    "NCI1",
]


def test_unified_profile_contains_only_fixed_gin_ca_sep_datasets():
    path = ROOT / "configs/ppmi_gin_learned_all7.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert DEFAULT_DATASETS == FIXED_DATASETS
    assert [row["dataset"] for row in rows] == FIXED_DATASETS
    assert {row["best_model"] for row in rows} == {"gin"}
    assert {row["fusion"] for row in rows} == {"ca_sep"}
    assert not {"weight_1wl", "hard_blend", "gamma"}.intersection(rows[0])
    assert rows[0]["mask"] == "[0, 2, 3]"
    assert rows[1]["mask"] == "[1, 2, 6, 16]"


def test_unified_driver_enables_generative_negative_sampling():
    args = argparse.Namespace(
        best_config_csv=ROOT / "configs/ppmi_gin_learned_all7.csv",
        epochs=50,
        cv_folds=5,
        cv_protocol="nested",
        seed=20260712,
        runs_dir=ROOT / "context_aware_wl/runs",
        disable_generative_negative_sampling=False,
        per_dataset_negative_config=ROOT / "configs/ca_gnn_genaug_negative.json",
    )
    command = task_command(args, Task("MUTAG", "ppmi", "test"))
    assert "contextual_infonce_lcb_sparse_consistent" in command
    assert "node_addition_hard_negative" in command
    assert command[command.index("--node-add-edge-ratio") + 1] == "0.20"
    assert command[command.index("--node-add-validation-gradient-threshold") + 1] == "-0.10"
