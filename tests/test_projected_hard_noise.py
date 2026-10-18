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
        kernels=options.get("kernels", torch.ones(1, 4, 4)),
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
        hard_negative_noise_weight=options.get("hard_negative_noise_weight", 1.0),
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
        anchor_gate_temperature=options.get("anchor_gate_temperature", 0.1),
        negative_anchor_budget=options.get("negative_anchor_budget", 0.05),
        ambiguous_negative_suppression=options.get("ambiguous_negative_suppression", 0.0),
        semantic_negative_k=options.get("semantic_negative_k", 2),
        semantic_negative_bandwidth=options.get("semantic_negative_bandwidth", 2.0),
        semantic_negative_max_overshoot=options.get("semantic_negative_max_overshoot", 2.0),
        semantic_negative_mix=options.get("semantic_negative_mix", 0.5),
        semantic_negative_temperature=options.get("semantic_negative_temperature", 0.2),
        semantic_logit_margin=options.get("semantic_logit_margin", 0.2),
        semantic_negative_std_scale=options.get("semantic_negative_std_scale", 1.0),
        semantic_negative_min_gap=options.get("semantic_negative_min_gap", 0.0),
        semantic_bridge_alpha=options.get("semantic_bridge_alpha", 0.75),
        semantic_positive_quantile=options.get("semantic_positive_quantile", 0.25),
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


def test_contextual_memory_uses_only_seen_training_ids() -> None:
    kernels = torch.tensor(
        [
            [
                [1.0, 0.1, 0.8, 0.2, 0.7, 0.3],
                [0.1, 1.0, 0.2, 0.8, 0.3, 0.7],
                [0.8, 0.2, 1.0, 0.1, 0.9, 0.2],
                [0.2, 0.8, 0.1, 1.0, 0.2, 0.9],
                [0.7, 0.3, 0.9, 0.2, 1.0, 0.1],
                [0.3, 0.7, 0.2, 0.9, 0.1, 1.0],
            ]
        ]
    )
    loss_fn = make_loss(
        "contextual_memory_topk",
        kernels=kernels,
        semantic_negative_k=1,
        semantic_negative_mix=0.5,
    )
    first_raw, first_z = make_embeddings()
    loss_fn(first_z[:2], torch.tensor([0, 1]), torch.tensor([0, 1]))

    assert loss_fn.semantic_negative_memory_labels.tolist() == [0, 1, -1, -1, -1, -1]

    second_raw, second_z = make_embeddings()
    total, metrics = loss_fn(second_z[2:], torch.tensor([0, 1]), torch.tensor([2, 3]))

    assert torch.isfinite(total)
    assert metrics["contextual_memory_topk_selected_pairs"] == 2.0
    assert metrics["contextual_memory_topk_seen"] == 2.0
    assert loss_fn.semantic_negative_memory_labels.tolist() == [0, 1, 0, 1, -1, -1]
    total.backward()
    assert second_raw.grad is not None
    assert torch.isfinite(second_raw.grad).all()


def test_contextual_memory_reuses_stale_keys_for_full_batch_fold() -> None:
    loss_fn = make_loss(
        "contextual_memory_bandpass",
        semantic_negative_k=1,
        semantic_negative_mix=0.25,
    )
    first_raw, first_z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    ids = torch.arange(4)
    loss_fn(first_z, y, ids)

    second_raw, second_z = make_embeddings()
    total, metrics = loss_fn(second_z, y, ids)

    assert torch.isfinite(total)
    assert metrics["contextual_memory_bandpass_selected_pairs"] == 4.0
    assert metrics["contextual_memory_bandpass_seen"] == 4.0
    total.backward()
    assert second_raw.grad is not None
    assert torch.isfinite(second_raw.grad).all()


@pytest.mark.parametrize(
    ("scheme", "expected_order"),
    [
        ("contextual_infonce_stratified_hard", "ascending"),
        ("contextual_infonce_stratified_bandpass", "middle"),
        ("contextual_infonce_stratified_reliable", "descending"),
    ],
)
def test_contextual_stratified_importance_preserves_scale(scheme: str, expected_order: str) -> None:
    loss_fn = make_loss(scheme, semantic_negative_mix=1.0)
    affinity = torch.tensor(
        [
            [1.0, 0.1, 0.4, 0.9],
            [0.1, 1.0, 0.8, 0.5],
            [0.4, 0.8, 1.0, 0.2],
            [0.9, 0.5, 0.2, 1.0],
        ]
    )
    neg_mask = ~torch.eye(4, dtype=torch.bool)
    kind = loss_fn._contextual_stratified_kind()
    assert kind is not None

    importance, metrics = loss_fn._contextual_infonce_stratified_importance(
        affinity,
        neg_mask,
        kind=kind,
    )

    assert torch.allclose(importance[neg_mask].view(4, 3).mean(dim=1), torch.ones(4), atol=1.0e-6)
    assert metrics[f"contextual_infonce_stratified_{kind}_pairs"] == 12.0
    low = metrics[f"contextual_infonce_stratified_{kind}_low_weight"]
    middle = metrics[f"contextual_infonce_stratified_{kind}_middle_weight"]
    high = metrics[f"contextual_infonce_stratified_{kind}_high_weight"]
    if expected_order == "ascending":
        assert low < middle < high
    elif expected_order == "descending":
        assert low > middle > high
    else:
        assert middle > low
        assert middle > high


def test_contextual_positive_band_samples_below_positive_context_center() -> None:
    loss_fn = make_loss(
        "contextual_infonce_positive_band",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.5,
        semantic_negative_max_overshoot=0.0,
    )
    affinity = torch.tensor(
        [
            [1.0, 0.8, 0.7, 0.6],
            [0.8, 1.0, 0.6, 0.7],
            [0.7, 0.6, 1.0, 0.75],
            [0.6, 0.7, 0.75, 1.0],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    valid = ~torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & valid
    neg_mask = (y[:, None] != y[None, :]) & valid

    selected, metrics = loss_fn._contextual_positive_band_mask(affinity, pos_mask, neg_mask)

    expected = torch.tensor(
        [
            [False, False, True, False],
            [False, False, False, True],
            [True, False, False, False],
            [False, True, False, False],
        ]
    )
    assert torch.equal(selected, expected)
    assert metrics["contextual_infonce_positive_band_selected_pairs"] == 4.0
    assert metrics["contextual_infonce_positive_band_fallback_anchors"] == 0.0


def test_contextual_adaptive_band_uses_positive_dispersion_and_safe_side() -> None:
    loss_fn = make_loss(
        "contextual_infonce_adaptive_band",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.05,
        semantic_negative_max_overshoot=0.0,
    )
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.90],
            [0.80, 1.00, 0.60, 0.85],
            [0.70, 0.80, 1.00, 0.75],
            [0.90, 0.65, 0.75, 1.00],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]

    selected, metrics = loss_fn._contextual_adaptive_band_mask(affinity, pos_mask, neg_mask)

    assert selected.sum(dim=1).tolist() == [1, 1, 1, 1]
    assert selected[0, 2]
    assert selected[1, 2]
    assert selected[2, 0]
    assert selected[3, 1]
    assert metrics["contextual_infonce_adaptive_band_selected_pairs"] == 4.0
    assert metrics["contextual_infonce_adaptive_band_fallback_anchors"] == 3.0


def test_contextual_density_ratio_downweights_semantic_false_negatives() -> None:
    loss_fn = make_loss(
        "contextual_infonce_density_ratio",
        semantic_negative_mix=1.0,
        semantic_negative_bandwidth=0.25,
        semantic_negative_temperature=0.05,
        semantic_negative_max_overshoot=0.0,
    )
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.90],
            [0.80, 1.00, 0.60, 0.90],
            [0.70, 0.60, 1.00, 0.75],
            [0.90, 0.90, 0.75, 1.00],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]

    importance, metrics = loss_fn._contextual_density_ratio_importance(
        affinity,
        pos_mask,
        neg_mask,
    )

    assert importance[0, 2] > importance[0, 3]
    assert importance[1, 2] > importance[1, 3]
    assert torch.allclose(importance[neg_mask].reshape(4, 2).mean(dim=1), torch.ones(4))
    assert metrics["contextual_infonce_density_ratio_pairs"] == 8.0


def test_contextual_debiased_ratio_reduces_denominator_mass_without_rescaling() -> None:
    loss_fn = make_loss(
        "contextual_infonce_debiased_ratio",
        semantic_negative_mix=1.0,
        semantic_negative_bandwidth=0.25,
        semantic_negative_temperature=0.05,
        semantic_negative_max_overshoot=0.0,
    )
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.90],
            [0.80, 1.00, 0.60, 0.90],
            [0.70, 0.60, 1.00, 0.75],
            [0.90, 0.90, 0.75, 1.00],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]

    importance, metrics = loss_fn._contextual_debiased_ratio_importance(
        affinity,
        pos_mask,
        neg_mask,
    )

    assert importance[0, 2] > importance[0, 3]
    assert importance[1, 2] > importance[1, 3]
    assert torch.all(importance[neg_mask] < 1.0)
    assert importance[neg_mask].mean() < 1.0
    assert metrics["contextual_infonce_debiased_ratio_pairs"] == 8.0


def test_contextual_curriculum_moves_from_reliable_to_semihard_negatives() -> None:
    loss_fn = make_loss(
        "contextual_infonce_curriculum_band",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.10,
        semantic_negative_max_overshoot=0.0,
        semantic_negative_mix=1.0,
    )
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.10, 0.70],
            [0.80, 1.00, 0.20, 0.75],
            [0.10, 0.20, 1.00, 0.75],
            [0.70, 0.75, 0.75, 1.00],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]

    loss_fn.semantic_training_progress = 0.0
    early, early_metrics = loss_fn._contextual_curriculum_band_mask(affinity, pos_mask, neg_mask)
    loss_fn.semantic_training_progress = 1.0
    late, late_metrics = loss_fn._contextual_curriculum_band_mask(affinity, pos_mask, neg_mask)

    assert early[0, 2]
    assert late[0, 3]
    assert early_metrics["contextual_infonce_curriculum_band_hard_mix"] == 0.0
    assert late_metrics["contextual_infonce_curriculum_band_hard_mix"] == 1.0


def test_contextual_adaptive_sparse_preserves_scale_and_retains_floor() -> None:
    loss_fn = make_loss(
        "contextual_infonce_adaptive_sparse",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.25,
        semantic_negative_max_overshoot=0.0,
        semantic_negative_mix=0.5,
    )
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.90],
            [0.80, 1.00, 0.60, 0.85],
            [0.70, 0.60, 1.00, 0.75],
            [0.90, 0.85, 0.75, 1.00],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]

    importance, metrics = loss_fn._contextual_adaptive_sparse_importance(
        affinity,
        pos_mask,
        neg_mask,
    )

    row_weights = (importance * neg_mask.float()).sum(dim=1) / neg_mask.sum(dim=1)
    assert torch.allclose(row_weights, torch.ones_like(row_weights))
    assert importance[neg_mask].min() == pytest.approx(0.5)
    assert importance[neg_mask].max() > 1.0
    assert metrics["contextual_infonce_adaptive_sparse_selected_pairs"] == 4.0


def test_contextual_semantic_triplet_samples_by_affinity_and_backprops() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.90],
            [0.80, 1.00, 0.60, 0.85],
            [0.70, 0.60, 1.00, 0.75],
            [0.90, 0.85, 0.75, 1.00],
        ]
    )
    loss_fn = make_loss(
        "contextual_semantic_triplet",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.25,
        semantic_negative_max_overshoot=0.0,
        semantic_negative_mix=0.5,
        semantic_negative_temperature=0.2,
    )

    loss, metrics = loss_fn._contextual_semantic_triplet_loss(
        z,
        affinity,
        pos_mask,
        neg_mask,
        z.sum() * 0.0,
    )

    assert torch.isfinite(loss)
    assert metrics["contextual_semantic_triplet_selected_pairs"] == 4.0
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_contextual_lcb_band_stays_below_positive_distribution() -> None:
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.45],
            [0.80, 1.00, 0.76, 0.40],
            [0.70, 0.76, 1.00, 0.75],
            [0.45, 0.40, 0.75, 1.00],
        ]
    )
    loss_fn = make_loss(
        "contextual_infonce_lcb_band",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.4,
        semantic_negative_std_scale=1.0,
        semantic_negative_min_gap=0.05,
    )

    selected, metrics = loss_fn._contextual_lcb_band_mask(
        affinity,
        pos_mask,
        neg_mask,
    )

    assert selected.sum().item() == 4
    assert selected[0, 2]
    assert selected[1, 3]
    assert selected[2, 0]
    assert selected[3, 0]
    assert metrics["contextual_infonce_lcb_band_boundary"] < 0.80
    assert metrics["contextual_infonce_lcb_band_affinity_mean"] <= metrics[
        "contextual_infonce_lcb_band_boundary"
    ]


def test_contextual_lcb_kernel_is_smooth_scale_preserving_and_safe() -> None:
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.90],
            [0.80, 1.00, 0.60, 0.85],
            [0.70, 0.60, 1.00, 0.75],
            [0.90, 0.85, 0.75, 1.00],
        ]
    )
    loss_fn = make_loss(
        "contextual_infonce_lcb_kernel_consistent",
        semantic_negative_bandwidth=0.25,
        semantic_negative_mix=0.75,
        semantic_negative_std_scale=0.0,
        semantic_negative_min_gap=0.0,
    )

    importance, metrics = loss_fn._contextual_lcb_kernel_importance(
        affinity,
        pos_mask,
        neg_mask,
    )

    row_means = (importance * neg_mask.float()).sum(dim=1) / neg_mask.sum(dim=1)
    assert torch.allclose(row_means, torch.ones_like(row_means))
    assert importance[0, 2] > importance[0, 3]
    assert importance[0, 3] == pytest.approx(0.25)
    assert metrics["contextual_infonce_lcb_kernel_consistent_safe_pairs"] > 0.0


def test_contextual_quantile_band_uses_positive_lower_quartile() -> None:
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    eye = torch.eye(6, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]
    affinity = torch.tensor(
        [
            [1.0, 0.6, 0.8, 0.65, 0.50, 0.30],
            [0.6, 1.0, 0.7, 0.55, 0.40, 0.20],
            [0.8, 0.7, 1.0, 0.60, 0.45, 0.25],
            [0.65, 0.55, 0.60, 1.0, 0.7, 0.9],
            [0.50, 0.40, 0.45, 0.7, 1.0, 0.8],
            [0.30, 0.20, 0.25, 0.9, 0.8, 1.0],
        ]
    )
    loss_fn = make_loss(
        "contextual_infonce_quantile_consistent",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.5,
        semantic_positive_quantile=0.25,
    )

    selected, metrics = loss_fn._contextual_quantile_band_mask(
        affinity,
        pos_mask,
        neg_mask,
    )

    assert selected.sum().item() == 6
    assert selected[0, 3]
    assert not selected[0, 4]
    assert metrics["contextual_infonce_quantile_consistent_boundary"] > 0.0


def test_contextual_semantic_mixup_nce_samples_two_negatives_and_backprops() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.75],
            [0.80, 1.00, 0.60, 0.70],
            [0.70, 0.60, 1.00, 0.75],
            [0.75, 0.70, 0.75, 1.00],
        ]
    )
    loss_fn = make_loss(
        "contextual_semantic_mixup_nce",
        semantic_negative_k=2,
        semantic_negative_bandwidth=0.25,
        semantic_negative_mix=0.25,
        semantic_negative_temperature=0.2,
    )

    loss, metrics = loss_fn._contextual_semantic_mixup_nce_loss(
        z,
        affinity,
        pos_mask,
        neg_mask,
        z.sum() * 0.0,
    )

    assert torch.isfinite(loss)
    assert metrics["contextual_semantic_mixup_nce_anchors"] == 4.0
    assert metrics["contextual_semantic_mixup_nce_selected_pairs"] == 8.0
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("stop_gradient", [False, True])
def test_contextual_semantic_bridge_mixup_combines_safe_and_reliable_negatives(
    stop_gradient: bool,
) -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    eye = torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & ~eye
    neg_mask = y[:, None] != y[None, :]
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.70, 0.20],
            [0.80, 1.00, 0.65, 0.10],
            [0.70, 0.65, 1.00, 0.75],
            [0.20, 0.10, 0.75, 1.00],
        ]
    )
    loss_fn = make_loss(
        "contextual_semantic_bridge_mixup_nce",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.4,
        semantic_negative_std_scale=0.0,
        semantic_negative_min_gap=0.0,
        semantic_negative_mix=0.25,
        semantic_negative_temperature=0.2,
        semantic_bridge_alpha=0.75,
    )

    loss, metrics = loss_fn._contextual_semantic_bridge_mixup_nce_loss(
        z,
        affinity,
        pos_mask,
        neg_mask,
        z.sum() * 0.0,
        stop_gradient=stop_gradient,
    )

    prefix = (
        "contextual_semantic_bridge_stopgrad_mixup_nce"
        if stop_gradient
        else "contextual_semantic_bridge_mixup_nce"
    )
    assert torch.isfinite(loss)
    assert metrics[f"{prefix}_anchors"] == 4.0
    assert metrics[f"{prefix}_semihard_affinity"] > metrics[f"{prefix}_reliable_affinity"]
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_contextual_semantic_adaptive_margin_samples_both_affinity_extremes() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    neg_mask = y[:, None] != y[None, :]
    affinity = torch.tensor(
        [
            [1.00, 0.80, 0.10, 0.75],
            [0.80, 1.00, 0.20, 0.70],
            [0.10, 0.20, 1.00, 0.75],
            [0.75, 0.70, 0.75, 1.00],
        ]
    )
    loss_fn = make_loss(
        "contextual_semantic_adaptive_margin",
        semantic_negative_k=2,
        semantic_negative_bandwidth=0.25,
        semantic_negative_mix=0.25,
    )

    loss, metrics = loss_fn._contextual_semantic_adaptive_margin_loss(
        z,
        affinity,
        neg_mask,
        z.sum() * 0.0,
    )

    assert torch.isfinite(loss)
    assert metrics["contextual_semantic_adaptive_margin_anchors"] == 4.0
    assert metrics["contextual_semantic_adaptive_margin_selected_pairs"] == 8.0
    assert metrics["contextual_semantic_adaptive_margin_target_margin_mean"] < 0.0
    loss.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_contextual_semantic_logit_ranking_selects_semantic_negatives_and_backprops() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    class_logits = torch.tensor(
        [[1.2, -0.2], [0.8, 0.1], [0.3, 0.7], [-0.1, 1.1]],
        requires_grad=True,
    )
    loss_fn = make_loss(
        "contextual_semantic_logit_ranking",
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.25,
        semantic_negative_mix=0.5,
        semantic_negative_temperature=1.0,
        semantic_logit_margin=0.2,
    )

    total, metrics = loss_fn(z, y, matrix_id, class_logits=class_logits)

    assert torch.isfinite(total)
    assert metrics["contextual_semantic_logit_ranking_anchors"] == 4.0
    assert metrics["contextual_semantic_logit_ranking_selected_pairs"] == 4.0
    total.backward()
    assert class_logits.grad is not None
    assert torch.isfinite(class_logits.grad).all()
    assert class_logits.grad.abs().sum() > 0
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_contextual_semantic_curriculum_logit_ranking_scales_with_progress() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    class_logits = torch.randn(4, 2, requires_grad=True)
    loss_fn = make_loss(
        "contextual_semantic_curriculum_logit_ranking",
        semantic_negative_mix=0.5,
        semantic_negative_temperature=1.0,
    )
    loss_fn.semantic_training_progress = 0.5

    total, metrics = loss_fn(
        z,
        y,
        torch.arange(4),
        class_logits=class_logits,
    )

    assert torch.isfinite(total)
    assert metrics["contextual_semantic_curriculum_logit_ranking_scale"] == pytest.approx(0.25)
    total.backward()
    assert class_logits.grad is not None
    assert torch.isfinite(class_logits.grad).all()


def test_contextual_semantic_class_margin_targets_selected_negative_classes() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    class_logits = torch.tensor(
        [[1.0, 0.0], [0.7, 0.1], [0.2, 0.8], [0.0, 1.1]],
        requires_grad=True,
    )
    loss_fn = make_loss(
        "contextual_semantic_class_margin",
        semantic_negative_mix=0.5,
        semantic_negative_k=1,
        semantic_logit_margin=0.5,
    )

    total, metrics = loss_fn(
        z,
        y,
        torch.arange(4),
        class_logits=class_logits,
    )

    assert torch.isfinite(total)
    assert metrics["contextual_semantic_class_margin_anchors"] == 4.0
    assert metrics["contextual_semantic_class_margin_selected_pairs"] == 4.0
    assert metrics["contextual_semantic_class_margin_active_classes"] == 1.0
    assert metrics["contextual_semantic_class_margin_loss"] > 0.0
    total.backward()
    assert class_logits.grad is not None
    assert torch.isfinite(class_logits.grad).all()


def test_contextual_semantic_encoder_triplet_backprops_to_shared_features() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    graph_features = torch.tensor(
        [[1.0, 0.0, 0.2], [0.8, 0.1, 0.3], [0.1, 0.9, 0.2], [0.0, 1.0, 0.1]],
        requires_grad=True,
    )
    loss_fn = make_loss(
        "contextual_semantic_encoder_triplet",
        semantic_negative_mix=0.5,
        semantic_negative_k=1,
        semantic_negative_temperature=0.2,
    )

    total, metrics = loss_fn(
        z,
        y,
        torch.arange(4),
        semantic_features=graph_features,
    )

    assert torch.isfinite(total)
    assert metrics["contextual_semantic_encoder_triplet_selected_pairs"] == 4.0
    total.backward()
    assert graph_features.grad is not None
    assert torch.isfinite(graph_features.grad).all()


@pytest.mark.parametrize(
    ("scheme", "metric"),
    [
        ("contextual_infonce_adaptive_band", "contextual_infonce_adaptive_band_selected_pairs"),
        ("contextual_infonce_lcb_band", "contextual_infonce_lcb_band_selected_pairs"),
        ("contextual_infonce_lcb_consistent", "contextual_infonce_lcb_band_selected_pairs"),
        (
            "contextual_infonce_quantile_consistent",
            "contextual_infonce_quantile_consistent_selected_pairs",
        ),
        ("contextual_infonce_curriculum_band", "contextual_infonce_curriculum_band_selected_pairs"),
        ("contextual_infonce_adaptive_sparse", "contextual_infonce_adaptive_sparse_selected_pairs"),
        ("contextual_infonce_lcb_sparse", "contextual_infonce_lcb_sparse_selected_pairs"),
        (
            "contextual_infonce_lcb_sparse_consistent",
            "contextual_infonce_lcb_sparse_selected_pairs",
        ),
        (
            "contextual_infonce_lcb_kernel_consistent",
            "contextual_infonce_lcb_kernel_consistent_safe_pairs",
        ),
        ("contextual_infonce_density_ratio", "contextual_infonce_density_ratio_pairs"),
        ("contextual_infonce_debiased_ratio", "contextual_infonce_debiased_ratio_pairs"),
        ("contextual_infonce_consistent_debiased", "contextual_infonce_consistent_debiased_pairs"),
        ("contextual_semantic_triplet", "contextual_semantic_triplet_selected_pairs"),
        ("contextual_semantic_mixup_nce", "contextual_semantic_mixup_nce_selected_pairs"),
        ("contextual_semantic_curriculum_mixup_nce", "contextual_semantic_mixup_nce_selected_pairs"),
        (
            "contextual_semantic_stopgrad_mixup_nce",
            "contextual_semantic_stopgrad_mixup_nce_selected_pairs",
        ),
        ("contextual_semantic_adaptive_margin", "contextual_semantic_adaptive_margin_selected_pairs"),
    ],
)
def test_new_contextual_semantic_samplers_dispatch_and_backprop(scheme: str, metric: str) -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        scheme,
        semantic_negative_k=1,
        semantic_negative_bandwidth=0.25,
        semantic_negative_max_overshoot=0.0,
        semantic_negative_mix=0.5,
        semantic_negative_temperature=0.1,
    )
    if scheme == "contextual_semantic_curriculum_mixup_nce":
        loss_fn.semantic_training_progress = 0.5

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics[metric] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_contextual_positive_strata_preserves_scale_and_suppresses_ambiguous() -> None:
    loss_fn = make_loss(
        "contextual_infonce_positive_strata",
        semantic_negative_mix=1.0,
        semantic_negative_bandwidth=0.25,
        semantic_negative_max_overshoot=0.0,
    )
    affinity = torch.tensor(
        [
            [1.0, 0.7, 0.2, 0.6, 0.8],
            [0.7, 1.0, 0.1, 0.65, 0.9],
            [0.2, 0.1, 1.0, 0.75, 0.5],
            [0.6, 0.65, 0.75, 1.0, 0.4],
            [0.8, 0.9, 0.5, 0.4, 1.0],
        ]
    )
    y = torch.tensor([0, 0, 1, 1, 2])
    valid = ~torch.eye(5, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & valid
    neg_mask = (y[:, None] != y[None, :]) & valid

    importance, metrics = loss_fn._contextual_positive_strata_importance(affinity, pos_mask, neg_mask)

    row_mean = (importance * neg_mask.float()).sum(dim=1) / neg_mask.sum(dim=1).clamp_min(1)
    assert torch.allclose(row_mean[:4], torch.ones(4), atol=1.0e-6)
    assert metrics["contextual_infonce_positive_strata_semihard_weight"] > 1.0
    assert metrics["contextual_infonce_positive_strata_ambiguous_weight"] < 1.0
    assert torch.allclose(importance[4, neg_mask[4]], torch.ones_like(importance[4, neg_mask[4]]))


def test_contextual_false_negative_suppression_is_normalized_and_context_relative() -> None:
    loss_fn = make_loss(
        "contextual_infonce_false_negative_suppression",
        semantic_negative_mix=0.5,
        semantic_negative_temperature=0.05,
        semantic_negative_max_overshoot=0.0,
    )
    affinity = torch.tensor(
        [
            [1.0, 0.7, 0.2, 0.8],
            [0.7, 1.0, 0.9, 0.3],
            [0.2, 0.9, 1.0, 0.6],
            [0.8, 0.3, 0.6, 1.0],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    valid = ~torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & valid
    neg_mask = (y[:, None] != y[None, :]) & valid

    importance, metrics = loss_fn._contextual_false_negative_importance(affinity, pos_mask, neg_mask)

    row_mean = (importance * neg_mask.float()).sum(dim=1) / neg_mask.sum(dim=1)
    assert torch.allclose(row_mean, torch.ones(4), atol=1.0e-6)
    assert importance[0, 3] < importance[0, 2]
    assert importance[1, 2] < importance[1, 3]
    assert metrics["contextual_infonce_false_negative_suppression_weight_mean"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "scheme",
    ["contextual_progcl_absolute_weight", "contextual_progcl_relative_weight"],
)
def test_contextual_progcl_weight_combines_semantics_and_hardness(scheme: str) -> None:
    loss_fn = make_loss(
        scheme,
        semantic_negative_mix=1.0,
        semantic_negative_temperature=0.05,
        semantic_negative_max_overshoot=0.0,
    )
    raw = torch.tensor(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.0, 1.0],
        ]
    )
    z = F.normalize(raw, dim=-1)
    affinity = torch.tensor(
        [
            [1.0, 0.7, 0.2, 0.8],
            [0.7, 1.0, 0.3, 0.9],
            [0.2, 0.3, 1.0, 0.6],
            [0.8, 0.9, 0.6, 1.0],
        ]
    )
    y = torch.tensor([0, 0, 1, 1])
    valid = ~torch.eye(4, dtype=torch.bool)
    pos_mask = (y[:, None] == y[None, :]) & valid
    neg_mask = (y[:, None] != y[None, :]) & valid

    importance, metrics = loss_fn._contextual_progcl_importance(
        z,
        affinity,
        pos_mask,
        neg_mask,
        relative=scheme.endswith("relative_weight"),
    )

    row_mean = (importance * neg_mask.float()).sum(dim=1) / neg_mask.sum(dim=1)
    assert torch.allclose(row_mean, torch.ones(4), atol=1.0e-6)
    assert importance[0, 2] > importance[0, 3]
    prefix = "contextual_progcl_relative_weight" if scheme.endswith("relative_weight") else "contextual_progcl_absolute_weight"
    assert metrics[f"{prefix}_true_probability"] > 0.0
    assert metrics[f"{prefix}_hardness"] > 0.0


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


def test_prototype_guarded_adaptive_dim_projected_noise_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "prototype_guarded_adaptive_dim_projected_noise",
        dimdrop_top_frac=0.5,
        reliable_negative_floor=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["prototype_guarded_adaptive_dim_projected_noise_pairs"] > 0.0
    assert metrics["prototype_guarded_adaptive_dim_projected_noise_accept_rate"] > 0.0
    assert metrics["prototype_guarded_adaptive_dim_projected_dims"] > 0.0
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


def test_positive_prototype_compactness_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("positive_prototype_compactness")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["positive_prototype_compactness_classes"] > 0.0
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


def test_contextual_negative_prototype_nce_is_class_balanced_and_backprops() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss("contextual_negative_prototype_nce")

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["contextual_negative_prototype_nce_anchors"] == 4.0
    assert metrics["contextual_negative_prototype_nce_prototypes"] == 4.0
    assert metrics["contextual_negative_prototype_nce_semantic_mass"] > 0.0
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


def test_stable_filtered_hard_noise_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "stable_filtered_hard_noise",
        negative_noise_std=0.05,
        hard_negative_noise_weight=1.0,
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        ambiguous_negative_suppression=0.0,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["stable_filtered_hard_noise_pairs"] > 0.0
    assert metrics["stable_filtered_hard_noise_gate_mean"] > 0.0
    assert metrics["stable_filtered_hard_noise_active_anchors"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("scheme", ["contextual_semihard_noise", "contextual_bandpass_noise"])
def test_contextual_semantic_noise_selects_ca_hard_negatives(scheme: str) -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        scheme,
        negative_noise_std=0.05,
        hard_negative_noise_weight=1.0,
        semantic_negative_k=1,
        semantic_negative_bandwidth=2.0,
        semantic_negative_max_overshoot=2.0,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics[f"{scheme}_pairs"] > 0.0
    assert metrics[f"{scheme}_selected_pairs"] > 0.0
    assert metrics[f"{scheme}_selected_pairs"] <= metrics[f"{scheme}_anchors"]
    assert metrics[f"{scheme}_semantic_weight_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize("scheme", ["contextual_infonce_topk", "contextual_infonce_bandpass"])
def test_contextual_infonce_samples_semantic_denominator(scheme: str) -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(scheme, semantic_negative_k=1)

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics[f"{scheme}_anchors"] == 4.0
    assert metrics[f"{scheme}_selected_pairs"] == 4.0
    assert metrics[f"{scheme}_affinity_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


@pytest.mark.parametrize(
    "scheme",
    ["contextual_infonce_importance", "contextual_infonce_bandpass_importance"],
)
def test_contextual_infonce_importance_weights_semantic_denominator(scheme: str) -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(scheme, semantic_negative_mix=0.5, semantic_negative_temperature=0.2)

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics[f"{scheme}_pairs"] == 8.0
    assert metrics[f"{scheme}_weight_mean"] == pytest.approx(1.0)
    assert metrics[f"{scheme}_weight_max"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_contextual_infonce_reliable_importance_weights_semantic_complement() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "contextual_infonce_reliable_importance",
        semantic_negative_mix=0.5,
        semantic_negative_temperature=0.2,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["contextual_infonce_reliable_importance_pairs"] == 8.0
    assert metrics["contextual_infonce_reliable_importance_weight_mean"] == pytest.approx(1.0)
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_anchor_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "anchor_negative_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["anchor_negative_uniformity_anchors"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_gated_anchor_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "gated_anchor_negative_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        negative_anchor_budget=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["gated_anchor_negative_uniformity_anchors"] > 0.0
    assert metrics["gated_anchor_negative_uniformity_gate_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_stable_gated_anchor_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "stable_gated_anchor_negative_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        negative_anchor_budget=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["stable_gated_anchor_negative_uniformity_anchors"] > 0.0
    assert metrics["stable_gated_anchor_negative_uniformity_gate_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_thresholded_stable_gated_anchor_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "thresholded_stable_gated_anchor_negative_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        negative_anchor_budget=0.05,
        ambiguous_negative_suppression=0.1,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["thresholded_stable_gated_anchor_negative_uniformity_anchors"] > 0.0
    assert metrics["thresholded_stable_gated_anchor_negative_uniformity_gate_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_stratified_stable_gated_anchor_negative_uniformity_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "stratified_stable_gated_anchor_negative_uniformity",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        negative_anchor_budget=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["stratified_stable_gated_anchor_negative_uniformity_anchors"] > 0.0
    assert metrics["stratified_stable_gated_anchor_negative_uniformity_gate_mean"] > 0.0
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


def test_curriculum_diverse_negative_margin_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "curriculum_diverse_negative_margin",
        negative_noise_samples=2,
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        negative_anchor_budget=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["curriculum_diverse_negative_margin_anchors"] > 0.0
    assert metrics["curriculum_diverse_negative_margin_pairs"] > 0.0
    assert metrics["curriculum_diverse_negative_gate_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()


def test_stable_anchor_negative_margin_forward_reports_metrics() -> None:
    raw, z = make_embeddings()
    y = torch.tensor([0, 0, 1, 1])
    matrix_id = torch.arange(4)
    loss_fn = make_loss(
        "stable_anchor_negative_margin",
        reliable_negative_power=1.0,
        reliable_negative_floor=0.05,
        anchor_gate_temperature=0.1,
        negative_anchor_budget=0.05,
    )

    total, metrics = loss_fn(z, y, matrix_id)

    assert torch.isfinite(total)
    assert metrics["stable_anchor_negative_margin_anchors"] > 0.0
    assert metrics["stable_anchor_negative_margin_pairs"] > 0.0
    assert metrics["stable_anchor_negative_gate_mean"] > 0.0
    total.backward()
    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
