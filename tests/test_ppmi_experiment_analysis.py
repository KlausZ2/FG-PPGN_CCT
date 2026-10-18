from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from analyze_ppmi_context_experiment import (  # noqa: E402
    benjamini_hochberg_significant,
    compare_predictions,
    summarize_pair_family,
)


def test_benjamini_hochberg_step_up_rule():
    p_values = np.asarray([0.001, 0.01, 0.04, 0.20])
    rejected = benjamini_hochberg_significant(p_values, q=0.05)
    np.testing.assert_array_equal(rejected, [True, True, False, False])


def test_pair_summary_reports_both_denominators():
    graph_ids = [
        np.asarray([0, 1, 2]),
        np.asarray([0, 1]),
        np.asarray([0, 2]),
    ]
    graph_weights = [
        np.asarray([1, 1, 1], dtype=np.float32),
        np.asarray([1, 1], dtype=np.float32),
        np.asarray([1, 1], dtype=np.float32),
    ]
    row = summarize_pair_family(
        graph_ids,
        graph_weights,
        num_colors=3,
        dataset="TOY",
        class_label="0",
        feature_bank="WL1",
        fdr=0.05,
    )
    assert row["all_possible_distinct_pairs"] == 3
    assert row["observed_cooccur_pairs"] == 3
    assert row["ppmi_nonzero_pairs"] == 2
    assert row["ppmi_nonzero_fraction_of_observed"] == 2 / 3
    assert row["ppmi_nonzero_fraction_of_all"] == 2 / 3


def _write_predictions(path: Path, rows: list[tuple[int, int, int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["graph_id", "fold", "true_label", "predicted_label"])
        for graph_id, truth, prediction in rows:
            writer.writerow([graph_id, graph_id % 2, truth, prediction])


def test_class_performance_uses_paired_oof_predictions(tmp_path):
    control_path = tmp_path / "control.csv"
    ppmi_path = tmp_path / "ppmi.csv"
    _write_predictions(
        control_path,
        [(0, 0, 0), (1, 0, 1), (2, 1, 1), (3, 1, 0)],
    )
    _write_predictions(
        ppmi_path,
        [(0, 0, 0), (1, 0, 0), (2, 1, 1), (3, 1, 0)],
    )
    rows = compare_predictions(
        dataset="TOY",
        cooccur_path=control_path,
        ppmi_path=ppmi_path,
    )
    class_zero = next(row for row in rows if row["class_label"] == "0")
    overall = next(row for row in rows if row["class_label"] == "ALL")
    assert class_zero["delta_recall"] == 0.5
    assert class_zero["gained_correct"] == 1
    assert class_zero["lost_correct"] == 0
    assert overall["delta_accuracy"] == 0.25
