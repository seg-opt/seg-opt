"""Validation-adaptive per-class loss weights.

The weights start uniform and are updated from the validation confusion matrix
after every validation epoch: classes the model segments poorly (low IoU)
receive a larger weight, so later epochs focus on them.  The same weights can
scale the supervised task loss and, for ``method=adaptive``, the pixel-wise KD
term, where each pixel is weighted by its ground-truth class.
"""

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


def class_weights_from_confusion(
    confusion: torch.Tensor,
    *,
    gamma: float,
    min_weight: float,
    max_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return target weights and a mask of classes present in ``confusion``.

    ``confusion`` is a target-by-prediction matrix.  A present class gets
    ``(1 - IoU) ** gamma`` normalized to mean 1 over present classes, then
    clipped to ``[min_weight, max_weight]``.  Absent classes get weight 1 and
    are reported through the mask so callers can keep their previous weight.
    """
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion must be a square [C, C] matrix")
    confusion = confusion.detach().double()
    intersection = confusion.diag()
    union = confusion.sum(dim=0) + confusion.sum(dim=1) - intersection
    present = union > 0
    weights = torch.ones_like(intersection)
    if present.any():
        iou = intersection[present] / union[present]
        # The epsilon keeps a perfectly segmented class from reaching zero.
        raw = (1.0 - iou).clamp_min(0.0).add(1e-3).pow(gamma)
        weights[present] = (raw / raw.mean()).clamp(min_weight, max_weight)
    return weights.float(), present


class AdaptiveClassWeights:
    """Per-class weights driven by validation IoU, smoothed with an EMA.

    This is deliberately not an ``nn.Module``: the weights are training state,
    so they never enter a deployment ``state_dict``.  The Lightning module
    stores them in checkpoints explicitly for resumption.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        gamma: float = 1.0,
        momentum: float = 0.5,
        min_weight: float = 0.5,
        max_weight: float = 3.0,
        task_loss: bool = True,
    ) -> None:
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        if not 0 < min_weight <= 1 <= max_weight:
            raise ValueError("weights must satisfy 0 < min_weight <= 1 <= max_weight")
        self.num_classes = num_classes
        self.gamma = float(gamma)
        self.momentum = float(momentum)
        self.min_weight = float(min_weight)
        self.max_weight = float(max_weight)
        self.task_loss = bool(task_loss)
        self.weights = torch.ones(num_classes)
        self.updates = 0

    @torch.no_grad()
    def update_from_confusion(self, confusion: torch.Tensor) -> torch.Tensor:
        """Blend weights derived from a validation confusion matrix into the state."""
        if confusion.shape != (self.num_classes, self.num_classes):
            raise ValueError("confusion matrix does not match the class count")
        target, present = class_weights_from_confusion(
            confusion.cpu(),
            gamma=self.gamma,
            min_weight=self.min_weight,
            max_weight=self.max_weight,
        )
        blended = self.momentum * self.weights + (1 - self.momentum) * target
        self.weights = torch.where(present, blended, self.weights)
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
