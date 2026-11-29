from __future__ import annotations

from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts" / "runs"
PREPARED_ROOT = PROJECT_ROOT / "baseline_comparison" / "artifacts" / "prepared"
DATA_ROOT = PROJECT_ROOT / "data" / "processed" / "downstream"
DATASETS = ("bace", "bbbp", "tox21", "clintox", "hiv", "sider")
GNN_MODELS = ("gin_scratch", "attrmasking", "mgssl", "molclr_scratch", "molclr")


def as_matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    return values[:, None] if values.ndim == 1 else values


def labels_equal(left: np.ndarray, right: np.ndarray) -> bool:
    left = as_matrix(left)
    right = as_matrix(right)
    return left.shape == right.shape and np.array_equal(
        np.nan_to_num(left, nan=-19), np.nan_to_num(right, nan=-19)
    )


def main() -> None:
    repaired = 0
    already_correct = 0
    for dataset in DATASETS:
        expected_indices = np.load(PREPARED_ROOT / dataset / "test_indices.npy").astype(
            np.int64
        )
        labels = np.load(DATA_ROOT / dataset / "labels.npy")
        expected_labels = labels[expected_indices]
        for model in GNN_MODELS:
            model_root = RUN_ROOT / dataset / model
            if not model_root.exists():
                continue
            for prediction_path in sorted(model_root.glob("seed_*/test_predictions.npz")):
                with np.load(prediction_path) as prediction:
                    payload = {key: prediction[key] for key in prediction.files}
                if not labels_equal(payload["labels"], expected_labels):
                    raise RuntimeError(
                        f"Refusing index repair: labels are not in test order: {prediction_path}"
                    )
                current = np.asarray(payload["indices"], dtype=np.int64)
                if np.array_equal(current, expected_indices):
                    already_correct += 1
                    continue
                payload["indices"] = expected_indices
                temporary = prediction_path.with_suffix(".repair.npz")
                np.savez_compressed(temporary, **payload)
                temporary.replace(prediction_path)
                repaired += 1
    print(f"repaired={repaired} already_correct={already_correct}")


if __name__ == "__main__":
    main()
