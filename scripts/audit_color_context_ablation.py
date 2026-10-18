#!/usr/bin/env python3
"""Audit paired color-context ablations, input graphs, epochs and augmentation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run_color_context_ablation import slug, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    out = args.run_dir.resolve()
    manifest = json.loads((out / "manifest.json").read_text())
    for relative, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((out / "snapshot" / relative).read_bytes()).hexdigest() == expected, relative
    paired = summarize(out, manifest)
    if not args.allow_partial:
        assert len(paired) == len(manifest["datasets"]), "Incomplete paired experiment"
    override_path = out / "baseline_overrides.json"
    overrides = json.loads(override_path.read_text()) if override_path.exists() else {}
    audit = {}
    for pair in paired:
        dataset = pair["dataset"]
        folders = {
            "context": Path(overrides.get(dataset, Path(manifest["baseline_run_dir"]) / manifest["wl2_pair_mode"] / slug(dataset))),
            "no_context": out / "no_context" / slug(dataset),
        }
        records, infos, checks = {}, {}, {}
        for condition, folder in folders.items():
            record, = json.loads((folder / "context_aware_gnn_rows.json").read_text())
            records[condition] = record
            assert json.loads(record["epochs_trained_per_fold"]) == [50] * 5
            curves = list(folder.glob("*/learning_curves/*fold*.csv"))
            assert len(curves) == 5
            epoch_rows = []
            for curve in curves:
                with curve.open() as handle:
                    rows = list(csv.DictReader(handle))
                assert [float(r["epoch"]) for r in rows] == list(range(1, 51))
                epoch_rows.extend(rows)
            diagnostics = json.loads(record["augmentation_diagnostics"])
            counts = {}
            for metric in ("generated_count", "wl_evaluated_count", "pre_alignment_selected_count", "selected_count"):
                key = "node_add_hard_negative_" + metric
                total = sum(float(r.get(key) or 0) for r in epoch_rows)
                assert total == diagnostics.get(key, 0), (dataset, condition, key)
                counts[metric] = int(total)
            active = sum(float(r.get("node_add_hard_negative_loss") or 0) > 0 for r in epoch_rows)
            assert (active > 0) == (counts["selected_count"] > 0)
            checks[condition] = {"epochs": len(epoch_rows), "epochs_with_generation_loss": active, "counts": counts}
            info_file, = list((folder / slug(dataset)).glob("*_context_info.json"))
            infos[condition] = json.loads(info_file.read_text())
        base_diffs = {}
        for order in ("1", "2"):
            old = infos["context"][order]["base_metadata"]
            new = infos["no_context"][order]["base_metadata"]
            differences = {}
            assert old.keys() == new.keys()
            for key in old:
                if key == "seconds":
                    continue
                if key == "final_loss":
                    # A CUDA training outcome is not an input-setting invariant.
                    differences[key] = abs(old[key] - new[key])
                    continue
                if isinstance(old[key], float):
                    np.testing.assert_allclose(old[key], new[key], rtol=1e-5, atol=1e-7, equal_nan=True, err_msg=f"{dataset}/{order}/{key}")
                    if old[key] != new[key]:
                        differences[key] = abs(old[key] - new[key])
                else:
                    assert old[key] == new[key], (dataset, order, key)
            base_diffs[order] = differences
        with np.load(records["context"]["wl_npz"]) as old, np.load(records["no_context"]["wl_npz"]) as new:
            for key in ("ids", "labels", "graph_structural_stats", "graph_structural_stat_names", "kernel_pair_masks", "kernel_names", "pair_feature_names"):
                np.testing.assert_array_equal(old[key], new[key], err_msg=f"{dataset}/{key}")
            checks["kernel_changes"] = {}
            for key in ("Knorm_1", "Knorm_2"):
                difference = np.abs(old[key] - new[key])
                assert float(difference.max()) > 1e-6, (dataset, key, "Context removal had no measurable effect")
                checks["kernel_changes"][key] = {"max_abs": float(difference.max()), "mean_abs": float(difference.mean())}
            checks["class_scalers_context"] = old["class_scalers"].tolist()
            checks["class_scalers_no_context"] = new["class_scalers"].tolist()
            checks["paired_graphs"] = int(old["ids"].size)
        checks["base_embedding_metadata_differences"] = base_diffs
        audit[dataset] = checks
    (out / "audit_full.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Verified {len(audit)} paired datasets: same input graphs, folds and base embedding setup; 250 epochs per arm; kernel changes and generation counts.")


if __name__ == "__main__":
    main()
