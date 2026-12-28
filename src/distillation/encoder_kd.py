"""Encoder feature KD in the style of ScaleKD (Fan et al., NeurIPS 2024).

The student's encoder stages are aligned with the teacher's backbone tokens
instead of decoder features.  Choices left open here are fixed as:

* Pairs: student encoder stage ``i`` with teacher pyramid level ``i`` for ``i``
  in ``ENCODER_LEVELS``.  For a SegFormer student and the DINOv3 UPerNet teacher
  these are MiT stage 3 (stride 16) <- ViT layer 18 and MiT stage 4 (stride 32)
  <- ViT layer 24, both teacher grids at stride 16 after their LayerNorm.  The
  teacher grid is average-pooled to the student's spatial size.
* Feature loss: per-sample, per-channel standardization over spatial positions
  of the projected student and the teacher, then MSE averaged over channels
  and over cells whose source pixels are all valid.  Statistics use all cells.
* DFM path (``dfm_beta < 1``): a second projector; both maps lose their
  per-channel spatial mean (DC component) and are divided by the teacher's
  per-sample std of that centered map over (C, H, W).  Unlike the first path
  this keeps relative channel magnitudes.  Its MSE is averaged in the same way
  and mixed as ``beta * L_ori + (1 - beta) * L_alt``.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F

from src.distillation.feature_kd import AttentionProjector, ConvProjector, LinearProjector
from src.distillation.kd import DistillationLossResult, PixelWiseKDLoss, valid_mask_at_size

ENCODER_LEVELS = (2, 3)
# ponytail: SegFormer (MiT) strides of ENCODER_LEVELS; only CAP needs them, for its fixed grid.
STUDENT_STRIDES = (16, 32)
_EPS = 1e-6


@contextmanager
def capture_encoder_features(
    model: nn.Module,
    levels: Sequence[int] = ENCODER_LEVELS,
) -> Iterator[list[torch.Tensor | None]]:
    """Record the model's encoder features at ``levels`` during forwards in scope."""
    tap_getter = getattr(model, "encoder_feature_taps", None)
    if not callable(tap_getter):
        raise TypeError("model must implement encoder_feature_taps for encoder KD")
    taps = tap_getter()
    captured: list[torch.Tensor | None] = [None] * len(levels)
    handles = []
    for position, level in enumerate(levels):
        tap = taps[level]

        def hook(_module, inputs, output, position=position, tap=tap):
            value = inputs[0] if tap.use_input else output
            captured[position] = value if tap.index is None else value[tap.index]

        handles.append(tap.module.register_forward_hook(hook))
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def make_projector(
    kind: str,
    student_dims: int,
    teacher_dims: int,
    hw_dims: tuple[int, int],
    *,
    conv_depth: int,
    num_heads: int,
    softmax_scale: float,
) -> nn.Module:
    if kind == "conv":
        return ConvProjector(student_dims, teacher_dims, depth=conv_depth)
    if kind == "cap":
        return AttentionProjector(
            student_dims, teacher_dims, hw_dims, num_heads=num_heads, softmax_scale=softmax_scale,
        )
    return LinearProjector(student_dims, teacher_dims)


def _standardize(features: torch.Tensor) -> torch.Tensor:
    mean = features.mean(dim=(2, 3), keepdim=True)
    std = features.std(dim=(2, 3), keepdim=True, unbiased=False)
    return (features - mean) / (std + _EPS)


def _masked_mse(student: torch.Tensor, teacher: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    distance = (student - teacher).pow(2).mean(dim=1)
    return (distance * valid).sum() / valid.sum().clamp_min(1)


class EncoderFeatureKDLoss(nn.Module):
    """Pixel-wise logit KD plus standardized MSE between encoder feature pairs."""

    requires_encoder_features = True

    def __init__(
        self,
        logit_loss: PixelWiseKDLoss,
        projectors: Sequence[nn.Module],
        dfm_projectors: Sequence[nn.Module] | None = None,
        *,
        feature_weight: float,
        dfm_beta: float = 0.6,
    ) -> None:
        super().__init__()
        self.logit_loss = logit_loss
        self.projectors = nn.ModuleList(projectors)
        self.dfm_projectors = nn.ModuleList(dfm_projectors) if dfm_projectors else None
        self.feature_weight = float(feature_weight)
        self.dfm_beta = float(dfm_beta)

    def pair_loss(
        self,
        pair: int,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        size = tuple(student_features.shape[-2:])
        teacher = F.adaptive_avg_pool2d(teacher_features.detach().float(), size)
        valid = valid_mask_at_size(labels, size, ignore_index=self.logit_loss.ignore_index)[:, 0]
        projected = self.projectors[pair](student_features).float()
        loss = _masked_mse(_standardize(projected), _standardize(teacher), valid)
        if self.dfm_projectors is None:
            return loss
        teacher_ac = teacher - teacher.mean(dim=(2, 3), keepdim=True)
        scale = teacher_ac.flatten(1).std(dim=1, unbiased=False).clamp_min(_EPS)[:, None, None, None]
        projected = self.dfm_projectors[pair](student_features).float()
        projected_ac = projected - projected.mean(dim=(2, 3), keepdim=True)
        alt = _masked_mse(projected_ac / scale, teacher_ac / scale, valid)
        return self.dfm_beta * loss + (1 - self.dfm_beta) * alt

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_features: Sequence[torch.Tensor],
        teacher_features: Sequence[torch.Tensor],
        labels: torch.Tensor,
    ) -> DistillationLossResult:
        logit = self.logit_loss(student_logits, teacher_logits, labels)
        raw_feature = sum(
            self.pair_loss(pair, student, teacher, labels)
            for pair, (student, teacher) in enumerate(
                zip(student_features, teacher_features, strict=True)
            )
        )
        weighted_feature = raw_feature * self.feature_weight
        return DistillationLossResult(
            total=logit.total + weighted_feature,
            components={
                **logit.components,
                "raw_feature": raw_feature,
                "weighted_feature": weighted_feature,
            },
        )
