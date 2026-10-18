#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


MISSING_TORCH_DEPS = (
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("torch_geometric") is None
)
pytestmark = pytest.mark.skipif(
    MISSING_TORCH_DEPS,
    reason="requires torch and torch_geometric",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

if not MISSING_TORCH_DEPS:
    import torch
    import torch.nn.functional as F

    from train_gin_gine_wl_node_labels import WLContrastiveLoss  # noqa: E402


def make_loss(*, learn_order_scalars: bool) -> WLContrastiveLoss:
    labels = torch.tensor([0, 0, 1, 1])
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(4, dtype=torch.bool)
    kernel_1wl = torch.where(same, torch.full((4, 4), 0.9), torch.full((4, 4), 0.8))
    kernel_2wl = torch.where(same, torch.full((4, 4), 0.9), torch.full((4, 4), 0.1))
    kernel_1wl[eye] = 1.0
    kernel_2wl[eye] = 1.0
    return WLContrastiveLoss(
        kernels=torch.stack([kernel_1wl, kernel_2wl]),
        class_scalers=torch.tensor([[1.0, 0.6], [0.8, 1.0]]),
        hard_thresholds=torch.full((2, 2), 0.5),
        kernel_pair_masks=None,
        pair_features=None,
        affinity_mode="fixed",
        affinity_hidden_dim=8,
        affinity_dropout=0.0,
        affinity_supervision_weight=0.0,
        tau=0.2,
        wl_tau=0.2,
        hard_logit_boost=1.0,
        hard_margin=0.0,
        hard_margin_weight=0.0,
        learn_order_scalars=learn_order_scalars,
    )


def test_ca_sep_learns_normalized_1wl_2wl_scalars_through_forward() -> None:
    loss_fn = make_loss(learn_order_scalars=True)

    assert loss_fn.order_scalar_logits is not None
    assert loss_fn.order_scalar_logits.requires_grad
    assert [(name, parameter.numel()) for name, parameter in loss_fn.named_parameters()] == [
        ("order_scalar_logits", 2)
    ]
    assert torch.allclose(loss_fn.order_scalar_weights(), torch.tensor([0.5, 0.5]))
    assert torch.allclose(
        loss_fn.effective_class_scalers(),
        torch.tensor([[0.5, 0.5], [0.5, 0.5]]),
    )
    with torch.no_grad():
        loss_fn.order_scalar_logits.fill_(2.0)
    unconstrained_sum = loss_fn.order_scalar_weights()
    assert torch.all((unconstrained_sum > 0.0) & (unconstrained_sum < 1.0))
    assert unconstrained_sum.sum() > 1.0
    with torch.no_grad():
        loss_fn.order_scalar_logits.zero_()

    raw = torch.tensor(
        [[1.0, 0.0], [0.9, 0.2], [0.0, 1.0], [0.2, 0.9]],
        requires_grad=True,
    )
    total, metrics = loss_fn(
        F.normalize(raw, dim=-1),
        torch.tensor([0, 0, 1, 1]),
        torch.arange(4),
    )
    total.backward()

    assert loss_fn.order_scalar_logits.grad is not None
    assert torch.isfinite(loss_fn.order_scalar_logits.grad).all()
    assert loss_fn.order_scalar_logits.grad.abs().sum() > 0
    assert metrics["learned_order_weight_1wl"] == pytest.approx(0.5)
    assert metrics["learned_order_weight_2wl"] == pytest.approx(0.5)


def test_fixed_scaler_mode_remains_backward_compatible() -> None:
    loss_fn = make_loss(learn_order_scalars=False)

    assert loss_fn.order_scalar_logits is None
    assert torch.allclose(loss_fn.order_scalar_weights(), torch.ones(2))
    assert torch.allclose(loss_fn.effective_class_scalers(), loss_fn.class_scalers)
    assert loss_fn.order_scalar_metrics() == {}
