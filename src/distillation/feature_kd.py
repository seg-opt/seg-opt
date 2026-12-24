import torch
from torch import nn
from torch.nn import functional as F

from src.distillation.kd import (
    DistillationLossResult,
    PixelWiseKDLoss,
    _distillation_size,
    valid_mask_at_size,
)


class LinearProjector(nn.Conv2d):
    def __init__(self, student_dims: int, teacher_dims: int) -> None:
        super().__init__(student_dims, teacher_dims, kernel_size=1, bias=False)


class ConvProjector(nn.Sequential):
    def __init__(self, student_dims: int, teacher_dims: int, depth: int) -> None:
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers += [
                nn.Conv2d(student_dims, student_dims, kernel_size=3, padding=1),
                nn.BatchNorm2d(student_dims),
                nn.ReLU(),
            ]
        super().__init__(*layers, nn.Conv2d(student_dims, teacher_dims, kernel_size=1))


class CrossAttention(nn.Module):
    """Multi-head attention with teacher-space queries and student K/V tokens (ScaleKD)."""

    def __init__(
        self,
        *,
        student_dims: int,
        teacher_dims: int,
        num_heads: int,
        softmax_scale: float,
    ) -> None:
        super().__init__()
        if teacher_dims % num_heads:
            raise ValueError("teacher_dims must be divisible by num_heads")
        self.teacher_dims = teacher_dims
        self.num_heads = num_heads
        self.head_dims = teacher_dims // num_heads
        self.scale = self.head_dims**-0.5 * float(softmax_scale)
        self.q = nn.Linear(teacher_dims, teacher_dims)
        self.k = nn.Linear(student_dims, teacher_dims)
        self.v = nn.Linear(student_dims, teacher_dims)
        self.proj = nn.Linear(teacher_dims, teacher_dims)

    def _heads(self, tokens: torch.Tensor) -> torch.Tensor:
        batch_size, token_count, _ = tokens.shape
        return tokens.reshape(
            batch_size, token_count, self.num_heads, self.head_dims
        ).transpose(1, 2)

    def forward(
        self,
        student_tokens: torch.Tensor,
        query_tokens: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, query_token_count, _ = query_tokens.shape
        output = F.scaled_dot_product_attention(
            self._heads(self.q(query_tokens)),
            self._heads(self.k(student_tokens)),
            self._heads(self.v(student_tokens)),
            scale=self.scale,
        )
        output = output.transpose(1, 2).reshape(
            batch_size, query_token_count, self.teacher_dims
        )
        return self.proj(output)


class ResidualFFN(nn.Module):
    def __init__(self, embed_dims: int) -> None:
        super().__init__()
        hidden_dims = embed_dims * 4
        self.fc1 = nn.Linear(embed_dims, hidden_dims)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden_dims, embed_dims)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.fc2(self.activation(self.fc1(inputs)))


class AttentionProjector(nn.Module):
    """ScaleKD cross-attention projector for a fixed-size student feature map."""

    def __init__(
        self,
        student_dims: int,
        teacher_dims: int,
        hw_dims: tuple[int, int],
        *,
        num_heads: int = 8,
        softmax_scale: float = 5.0,
    ) -> None:
        super().__init__()
        self.teacher_dims = teacher_dims
        self.hw_dims = tuple(hw_dims)
        height, width = self.hw_dims
        self.proj_student = nn.Sequential(
            nn.Conv2d(student_dims, student_dims, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(student_dims),
            nn.ReLU(),
        )
        self.pos_embed = nn.Parameter(torch.empty(1, student_dims, height, width))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.query = nn.Embedding(height * width, teacher_dims)
        self.proj_pos = nn.Sequential(
            nn.Conv2d(teacher_dims, teacher_dims, kernel_size=1),
            nn.ReLU(),
        )
        self.pos_attention = CrossAttention(
            student_dims=student_dims,
            teacher_dims=teacher_dims,
            num_heads=num_heads,
            softmax_scale=softmax_scale,
        )
        self.norm = nn.LayerNorm(teacher_dims)
        self.ffn = ResidualFFN(teacher_dims)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if tuple(inputs.shape[-2:]) != self.hw_dims:
            raise ValueError(
                f"input spatial shape {tuple(inputs.shape[-2:])} does not match "
                f"hw_dims {self.hw_dims}"
            )
        batch_size = inputs.shape[0]
        height, width = self.hw_dims
        student_tokens = (self.proj_student(inputs) + self.pos_embed).flatten(2).transpose(1, 2)
        query_features = self.query.weight.reshape(height, width, self.teacher_dims)
        query_features = query_features.permute(2, 0, 1).unsqueeze(0)
        query_features = query_features.expand(batch_size, -1, -1, -1)
        query_tokens = self.proj_pos(query_features).flatten(2).transpose(1, 2)
        tokens = self.pos_attention(student_tokens, query_tokens)
        tokens = self.ffn(self.norm(tokens))
        return tokens.transpose(1, 2).reshape(
            batch_size, self.teacher_dims, height, width
        ).contiguous()


class LogitFeatureKDLoss(nn.Module):
    """Pixel-wise logit KD plus feature KD through a trainable student projector."""

    requires_features = True

    def __init__(
        self,
        logit_loss: PixelWiseKDLoss,
        projector: nn.Module,
        *,
        feature_weight: float,
        feature_spatial_stride: int,
        feature_loss: str = "cosine",
    ) -> None:
        super().__init__()
        self.logit_loss = logit_loss
        self.projector = projector
        self.feature_weight = float(feature_weight)
        self.feature_spatial_stride = feature_spatial_stride
        self.feature_loss = feature_loss

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        student_features: torch.Tensor,
        teacher_features: torch.Tensor,
        labels: torch.Tensor,
    ) -> DistillationLossResult:
        logit = self.logit_loss(student_logits, teacher_logits, labels)
        size = _distillation_size(labels, self.feature_spatial_stride)
        student = F.adaptive_avg_pool2d(student_features, size)
        teacher = F.adaptive_avg_pool2d(teacher_features.detach(), size).float()
        projected = self.projector(student).float()
        if self.feature_loss == "cosine":
            distance = 1 - F.cosine_similarity(projected, teacher, dim=1)
        else:
            distance = (projected - teacher).pow(2).mean(dim=1)
        valid = valid_mask_at_size(labels, size, ignore_index=self.logit_loss.ignore_index)[:, 0]
        raw_feature = (distance * valid).sum() / valid.sum().clamp_min(1)
        weighted_feature = raw_feature * self.feature_weight
        return DistillationLossResult(
            total=logit.total + weighted_feature,
            components={
                **logit.components,
                "raw_feature": raw_feature,
                "weighted_feature": weighted_feature,
            },
        )
