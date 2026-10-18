import csv
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "context_aware_wl"))
from run_ca_gnn_best import profile_args
from run_context_aware_gnn_search import parse_args, read_best_gnn_configs, specialize_args_for_dataset, worker_command


def profile_csv(tmp_path, modes):
    with (ROOT / "configs/ca_gnn_ordered.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["wl2_pair_mode"] = modes.get(row["dataset"], "ordered")
    path = tmp_path / "profiles.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_auto_is_selected_independently_per_dataset_and_forwarded(tmp_path):
    path = profile_csv(tmp_path, {"MUTAG": "unordered", "PTC_MR": "ordered"})
    args = parse_args(["--use-best-gnn-configs", "--best-gnn-config-csv", str(path)])
    for dataset, expected in (("MUTAG", "unordered"), ("PTC_MR", "ordered")):
        selected = specialize_args_for_dataset(args, dataset)
        assert selected.wl2_pair_mode == expected
        command = worker_command(args, dataset, tmp_path / "workers")
        assert command[command.index("--wl2-pair-mode") + 1] == expected
    assert args.wl2_pair_mode == "auto"


def test_explicit_pair_mode_overrides_selected_profile(tmp_path):
    path = profile_csv(tmp_path, {"MUTAG": "unordered"})
    args = parse_args(["--use-best-gnn-configs", "--best-gnn-config-csv", str(path),
                       "--wl2-pair-mode", "ordered"])
    assert specialize_args_for_dataset(args, "MUTAG").wl2_pair_mode == "ordered"


def test_non_profile_runs_keep_ordered():
    args = parse_args([])
    assert specialize_args_for_dataset(args, "MUTAG").wl2_pair_mode == "ordered"


def test_legacy_csv_without_mode_defaults_to_ordered(tmp_path):
    path = profile_csv(tmp_path, {})
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[k for k in rows[0] if k != "wl2_pair_mode"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    assert read_best_gnn_configs(path)["MUTAG"].wl2_pair_mode == "ordered"


def test_invalid_profile_mode_is_rejected(tmp_path):
    path = profile_csv(tmp_path, {"MUTAG": "typo"})
    with pytest.raises(ValueError, match="wl2_pair_mode"):
        read_best_gnn_configs(path)


@pytest.mark.parametrize("mode", ["ordered", "unordered", "auto"])
def test_retained_entry_points_enable_matching_augmentation_profile(mode):
    args = profile_args(mode, ["--datasets", "MUTAG", "NCI1"])
    for dataset in args.datasets:
        selected = specialize_args_for_dataset(args, dataset)
        if mode != "auto":
            assert selected.wl2_pair_mode == mode
        assert selected.negative_schemes == ["contextual_infonce_lcb_sparse_consistent", "node_addition_hard_negative"]
        assert selected.node_add_edge_ratio == 0.2
        assert selected.node_add_max_wl_candidates_per_anchor == 1
        assert selected.node_add_max_wl_anchors_per_batch == (1 if dataset == "NCI1" else 0)
        assert selected.node_add_validation_gradient_threshold == -0.1
        assert selected.epochs == 50 and selected.cv_folds == 5


def test_fixed_entry_point_rejects_conflicting_mode():
    with pytest.raises(ValueError, match="cannot run"):
        profile_args("ordered", ["--wl2-pair-mode", "unordered"])
