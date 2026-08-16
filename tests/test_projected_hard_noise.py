#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest

MISSING_TORCH_DEPS = importlib.util.find_spec("torch") is None or importlib.util.find_spec("torch_geometric") is None
pytestmark = pytest.mark.skipif(MISSING_TORCH_DEPS, reason="requires torch and torch_geometric")


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

if not MISSING_TORCH_DEPS:
    import torch
    import torch.nn.functional as F

    from train_gin_gine_wl_node_labels import WLContrastiveLoss  # noqa: E402


def make_loss(scheme: str = "projected_hard_noise", **kwargs) -> WLContrastiveLoss:
    options = dict(
        negative_noise_std=0.0,
        projected_negative_alpha=0.1,
        projected_negative_beta=0.25,
        dimdrop_top_frac=1.0,
    )
    options.update(kwargs)
    return WLContrastiveLoss(
        kernels=torch.ones(1, 4, 4),
        class_scalers=torch.ones(2, 1),
        hard_thresholds=torch.zeros(2, 1),
        kernel_pair_masks=None,
        pair_features=None,
        affinity_mode="fixed",
        affinity_hidden_dim=8,
        affinity_dropout=0.0,
        affinity_supervision_weight=0.0,
        tau=0.2,
        wl_tau=0.2,
        hard_logit_boost=0.0,
        hard_margin=0.0,
        hard_margin_weight=0.0,
        negative_schemes=[scheme],
        negative_noise_std=options["negative_noise_std"],
        negative_noise_samples=1,
        projected_negative_weight=1.0,
        projected_negative_alpha=options["projected_negative_alpha"],
        projected_negative_beta=options["projected_negative_beta"],
        projected_negative_semantic_margin=0.0,
        dimdrop_top_frac=options["dimdrop_top_frac"],
        adaptive_important_noise_multiplier=options.get("adaptive_important_noise_multiplier", 2.0),
        adaptive_unimportant_noise_multiplier=options.get("adaptive_unimportant_noise_multiplier", 0.25),
        balanced_mixup_alpha=options.get("balanced_mixup_alpha", 0.2),
        balanced_mixup_noise_std=options.get("balanced_mixup_noise_std", 0.0),
        reliable_negative_power=options.get("reliable_negative_power", 1.0),
        reliable_negative_floor=options.get("reliable_negative_floor", 0.05),
        reliable_prototype_weight=options.get("reliable_prototype_weight", 0.5),
        reliable_uniformity_weight=options.get("reliable_uniformity_weight", 1.0),
    )


def make_embeddings() -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.tensor(
        [
            [1.0, 0.0],
            [0.96, 0.10],
            [0.0, 1.0],
            [0.10, 0.96],
        ],
        requires_grad=True,
    )
    return raw, F.normalize(raw, dim=-1)


def test_projected_hard_noise_keeps_valid_candidates_and_backprops() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    neg_mask = y[:, None] != y[None, :]
    loss_fn = make_loss()
    zero = z.sum() * 0.0

    loss, metrics = loss_fn._projected_hard_noise_loss(z, y, neg_mask, neg_mask.float(), zero)

    assert torch.isfinite(loss)
    assert metrics["projected_hard_noise_pairs"] > 0.0
    assert metrics["projected_hard_noise_accept_rate"] > 0.0
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_projected_hard_noise_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss()

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["projected_hard_noise_pairs"] > 0.0
    assert metrics["projected_hard_noise_accept_rate"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_filtered_random_noise_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("filtered_random_noise")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["filtered_random_noise_pairs"] > 0.0
    assert metrics["filtered_random_noise_accept_rate"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_dimdrop_projected_noise_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("dimdrop_projected_noise")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["dimdrop_projected_noise_pairs"] > 0.0
    assert metrics["dimdrop_projected_noise_accept_rate"] > 0.0
    assert metrics["dimdrop_projected_dims"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_adaptive_dim_projected_noise_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("adaptive_dim_projected_noise", dimdrop_top_frac=0.5)

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["adaptive_dim_projected_noise_pairs"] > 0.0
    assert metrics["adaptive_dim_projected_noise_accept_rate"] > 0.0
    assert metrics["adaptive_dim_projected_dims"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_balanced_hard_mixup_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("balanced_hard_mixup", balanced_mixup_alpha=0.2)

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["balanced_hard_mixup_pairs"] > 0.0
    assert metrics["balanced_hard_mixup_classes"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_prototype_margin_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("prototype_margin")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["prototype_margin_pairs"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_compact_prototype_margin_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "compact_prototype_margin",
        reliable_prototype_weight=0.5,
        reliable_uniformity_weight=1.0,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["compact_prototype_pairs"] > 0.0
    assert metrics["compact_prototype_compactness"] >= 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_prototype_nce_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("prototype_nce")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["prototype_nce_classes"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_balanced_prototype_nce_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("balanced_prototype_nce")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["balanced_prototype_nce_classes"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("negative_uniformity")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["negative_uniformity_pairs"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_supervised_supcon_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("supervised_supcon")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["supervised_supcon_anchors"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_reliable_negative_separation_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "reliable_negative_separation",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        reliable_prototype_weight=0.5,
        reliable_uniformity_weight=1.0,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["reliable_negative_separation_pairs"] > 0.0
    assert metrics["reliable_negative_weight_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_debiased_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "debiased_negative_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["debiased_negative_uniformity_pairs"] > 0.0
    assert metrics["debiased_negative_weight_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_prototype_reliable_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "prototype_reliable_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        reliable_prototype_temperature=0.2,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["prototype_reliable_uniformity_pairs"] > 0.0
    assert metrics["prototype_reliable_weight_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_mochi_hard_mixup_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "mochi_hard_mixup",
        negative_noise_samples=2,
        balanced_mixup_alpha=0.25,
        reliable_negative_floor=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["mochi_hard_mixup_pairs"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_safe_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "safe_negative_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        reliable_prototype_temperature=0.2,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["safe_negative_uniformity_pairs"] > 0.0
    assert metrics["safe_negative_weight_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_ranked_negative_margin_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "ranked_negative_margin",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["ranked_negative_margin_pairs"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_gated_ranked_negative_margin_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "gated_ranked_negative_margin",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        negative_anchor_budget=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["gated_ranked_negative_margin_anchors"] > 0.0
    assert metrics["gated_ranked_negative_gate_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
