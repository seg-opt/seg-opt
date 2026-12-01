"""Per-class loss weights for segmentation training and distillation.

The default ``error`` mode recomputes the weights after every validation epoch:

    w_c = clip((1 - lam) * e_c / mean(e) + lam * g_c / mean(g), min_weight, max_weight)

where ``e_c = 1 - IoU_c`` is the student's validation error on class ``c`` and
``g_c = max(0, teacher IoU_c - IoU_c)`` is the teacher's lead on it.  With
``lam = 0`` (``teacher_gap``) only the student error counts.  The ``fixed``
and ``inverse_frequency`` modes keep constant weights and serve as controls.

The same weights can scale the supervised task loss and, for
``method=adaptive``, the pixel-wise KD term, where each pixel is weighted by
its ground-truth class.
"""

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F

from src.distillation.kd import (
    DistillationLossResult,
    _pixel_kl,
    _prepared_logits,
    _validate_labels,
    _validate_logits,
)

_EPS = 1e-3


def _check_bounds(min_weight: float, max_weight: float) -> None:
    if not 0 < min_weight <= 1 <= max_weight:
        raise ValueError("weights must satisfy 0 < min_weight <= 1 <= max_weight")


def iou_from_confusion(confusion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-class IoU and a mask of classes present in a confusion matrix."""
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion must be a square [C, C] matrix")
    confusion = confusion.detach().double().cpu()
    intersection = confusion.diag()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - intersection
    present = union > 0
    return intersection / union.clamp_min(1), present


def class_weights_from_confusion(
    confusion: torch.Tensor,
    *,
    min_weight: float,
    max_weight: float,
    teacher_iou: torch.Tensor | None = None,
    teacher_gap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-class weights and a mask of classes present in ``confusion``.

    ``confusion`` is the student's target-by-prediction validation matrix.
    Each present class mixes its normalized error ``e_c / mean(e)`` with its
    normalized teacher gap ``g_c / mean(g)`` using ``teacher_gap`` as the
    mixing weight, then the result is clipped to ``[min_weight, max_weight]``.
    Absent classes get weight 1 and are reported through the mask so callers
    can keep their previous weight.
    """
    if not 0 <= teacher_gap <= 1:
        raise ValueError("teacher_gap must be in [0, 1]")
    if teacher_gap and teacher_iou is None:
        raise ValueError("teacher_gap > 0 needs the teacher's per-class IoU")
    iou, present = iou_from_confusion(confusion)
    weights = torch.ones_like(iou)
    if present.any():
        # The epsilon keeps each mean positive when every class is perfect.
        error = (1.0 - iou[present]).clamp_min(0.0) + _EPS
        mixed = (1.0 - teacher_gap) * error / error.mean()
        if teacher_gap:
            teacher = teacher_iou.detach().double().cpu()[present]
            gap = (teacher - iou[present]).clamp_min(0.0) + _EPS
            mixed = mixed + teacher_gap * gap / gap.mean()
        weights[present] = mixed.clamp(min_weight, max_weight)
    return weights.float(), present


def class_weights_from_frequency(
    pixel_counts: Sequence[float] | torch.Tensor,
    *,
    min_weight: float,
    max_weight: float,
) -> torch.Tensor:
    """Inverse pixel frequency, normalized to mean 1 over present classes and clipped."""
    counts = torch.as_tensor(pixel_counts, dtype=torch.float64)
    if counts.ndim != 1 or (counts < 0).any():
        raise ValueError("pixel_counts must be a 1-D sequence of non-negative counts")
    present = counts > 0
    weights = torch.ones_like(counts)
    if present.any():
        inverse = counts[present].sum() / counts[present]
        weights[present] = (inverse / inverse.mean()).clamp(min_weight, max_weight)
    return weights.float()


class AdaptiveClassWeights:
    """Per-class loss weights, recomputed from validation IoU or kept fixed.

    This is deliberately not an ``nn.Module``: the weights are training state,
    so they never enter a deployment ``state_dict``.  The Lightning module
    stores them in checkpoints explicitly for resumption.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        min_weight: float = 0.5,
        max_weight: float = 3.0,
        task_loss: bool = True,
        teacher_gap: float = 0.0,
        teacher_iou: Sequence[float] | torch.Tensor | None = None,
        initial_weights: Sequence[float] | torch.Tensor | None = None,
        adaptive: bool = True,
    ) -> None:
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        _check_bounds(min_weight, max_weight)
        if not 0 <= teacher_gap <= 1:
            raise ValueError("teacher_gap must be in [0, 1]")
        if teacher_gap and teacher_iou is None:
            raise ValueError("teacher_gap > 0 needs the teacher's per-class IoU")
        self.num_classes = num_classes
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.task_loss = bool(task_loss)
        self.teacher_gap = float(teacher_gap)
        self.teacher_iou = (
            None if teacher_iou is None
            else torch.as_tensor(teacher_iou, dtype=torch.float32).clone()
        )
        if self.teacher_iou is not None and self.teacher_iou.shape != (num_classes,):
            raise ValueError("teacher_iou must have one value per class")
        self.adaptive = bool(adaptive)
        self.weights = (
            torch.ones(num_classes) if initial_weights is None
            else torch.as_tensor(initial_weights, dtype=torch.float32).clone()
        )
        if self.weights.shape != (num_classes,) or (self.weights <= 0).any():
            raise ValueError("initial_weights must be one positive value per class")
        self.updates = 0

    @torch.no_grad()
    def update_from_confusion(self, confusion: torch.Tensor) -> torch.Tensor:
        """Replace the weights with those derived from a validation confusion matrix.

        Fixed weighting modes ignore the update and keep their weights.
        """
        if confusion.shape != (self.num_classes, self.num_classes):
            raise ValueError("confusion matrix does not match the class count")
        if not self.adaptive:
            return self.weights.clone()
        target, present = class_weights_from_confusion(
            confusion,
            min_weight=self.min_weight,
            max_weight=self.max_weight,
            teacher_iou=self.teacher_iou,
            teacher_gap=self.teacher_gap,
        )
        self.weights = torch.where(present, target, self.weights)
        self.updates += 1
        return self.weights.clone()

    def state_dict(self) -> dict:
        return {"weights": self.weights.tolist(), "updates": self.updates}

    def load_state_dict(self, state: dict) -> None:
        weights = torch.tensor(state["weights"], dtype=torch.float32)
        if weights.shape != (self.num_classes,):
            raise ValueError("saved class weights do not match the class count")
        self.weights = weights
        self.updates = int(state.get("updates", 0))


class ClassAdaptiveKDLoss(nn.Module):
    """Pixel-wise KD where each pixel is weighted by its class's adaptive weight."""

    def __init__(
        self,
        *,
        class_weights: AdaptiveClassWeights,
        weight: float = 1.0,
        temperature: float = 1.0,
        spatial_stride: int = 8,
        ignore_index: int = 255,
    ) -> None:
        super().__init__()
        if weight <= 0:
            raise ValueError("weight must be positive")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if spatial_stride <= 0:
            raise ValueError("spatial_stride must be positive")
        self.class_weights = class_weights
        self.num_classes = class_weights.num_classes
        self.weight = float(weight)
        self.temperature = float(temperature)
        self.spatial_stride = spatial_stride
        self.ignore_index = ignore_index

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> DistillationLossResult:
        _validate_logits(
            student_logits, teacher_logits, labels, num_classes=self.num_classes,
        )
        _validate_labels(
            labels, num_classes=self.num_classes, ignore_index=self.ignore_index,
        )
        student, teacher, valid = _prepared_logits(
            student_logits,
            teacher_logits,
            labels,
            spatial_stride=self.spatial_stride,
            ignore_index=self.ignore_index,
        )
        pixel_kl = _pixel_kl(student, teacher, self.temperature)
        valid = valid[:, 0]

        # Nearest sampling gives each distillation location one class; the
        # valid mask already removes locations touching ignored pixels.
        small_labels = F.interpolate(
            labels.unsqueeze(1).float(), size=pixel_kl.shape[-2:], mode="nearest",
        )[:, 0].long()
        small_labels = small_labels.masked_fill(valid == 0, 0)
        weights = self.class_weights.weights.to(pixel_kl)
        pixel_weights = weights[small_labels] * valid

        zero = student.sum() * 0
        count = valid.sum()
        raw_kd = torch.where(
            count > 0, (pixel_kl * valid).sum() / count.clamp_min(1), zero,
        )
        weight_sum = pixel_weights.sum()
        class_weighted_kd = torch.where(
            weight_sum > 0,
            (pixel_kl * pixel_weights).sum() / weight_sum.clamp_min(1e-12),
            zero,
        )
        weighted_kd = class_weighted_kd * self.weight
        return DistillationLossResult(
            total=weighted_kd,
            components={
                "raw_kd": raw_kd,
                "class_weighted_kd": class_weighted_kd,
                "weighted_kd": weighted_kd,
            },
        )
