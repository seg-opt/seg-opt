from collections.abc import Iterable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from src.models.dinov3_mask2former import _group_count
from src.models.segmentation import FeatureTap, SemanticSegmenter


def _conv_norm_act(input_channels: int, output_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        ),
        nn.GroupNorm(_group_count(output_channels), output_channels),
        nn.ReLU(inplace=True),
    )


class SpatialPrior(nn.Module):
    """Small convolutional stem adding local detail to the /4 and /8 pyramid levels.

    Simplified from ViT-Adapter's Spatial Prior Module, without deformable attention.
    """

    def __init__(self, output_channels: Sequence[int], width: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(_conv_norm_act(3, width), _conv_norm_act(width, width))
        self.down = _conv_norm_act(width, 2 * width)
        self.project4 = nn.Conv2d(width, output_channels[0], kernel_size=1)
        self.project8 = nn.Conv2d(2 * width, output_channels[1], kernel_size=1)

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        stride4 = self.stem(pixel_values)
        stride8 = self.down(stride4)
        return self.project4(stride4), self.project8(stride8)


class DINOv3UperNetSegmenter(SemanticSegmenter):
    """Fine-tuned DINOv3 ViT with a simple feature pyramid and an UPerNet head."""

    strides = (4, 8, 16, 32)

    def __init__(
        self,
        backbone: nn.Module,
        class_names: Sequence[str],
        pyramid_channels: int = 256,
        head_channels: int = 512,
        pool_scales: Sequence[int] = (1, 2, 3, 6),
    ) -> None:
        from transformers import UperNetConfig
        from transformers.models.upernet.modeling_upernet import UperNetHead

        super().__init__(class_names)
        config = backbone.config
        if config.model_type != "dinov3_vit":
            raise ValueError("DINOv3UperNetSegmenter requires a DINOv3 ViT")
        self.backbone = backbone
        # Unused here (no masked inputs; taps precede the final norm); frozen so DDP
        # does not wait for gradients that never arrive.
        self.backbone.embeddings.mask_token.requires_grad_(False)
        self.backbone.norm.requires_grad_(False)
        self.patch_size = int(config.patch_size)
        self.num_prefix_tokens = 1 + int(config.num_register_tokens)
        self.hidden_size = int(config.hidden_size)
        hidden_layers = int(config.num_hidden_layers)
        self.layer_indices = tuple(
            hidden_layers * position // len(self.strides)
            for position in range(1, len(self.strides) + 1)
        )
        self.norms = nn.ModuleList(
            nn.LayerNorm(self.hidden_size) for _ in self.strides
        )

        # ViTDet simple feature pyramid from the stride-16 token grid.
        half, quarter = self.hidden_size // 2, self.hidden_size // 4
        self.resample = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(self.hidden_size, half, kernel_size=2, stride=2),
                    nn.GroupNorm(_group_count(half), half),
                    nn.GELU(),
                    nn.ConvTranspose2d(half, quarter, kernel_size=2, stride=2),
                ),
                nn.ConvTranspose2d(self.hidden_size, half, kernel_size=2, stride=2),
                nn.Identity(),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ]
        )
        resampled_channels = (quarter, half, self.hidden_size, self.hidden_size)
        self.channels = (pyramid_channels,) * len(self.strides)
        self.lateral = nn.ModuleList(
            nn.Conv2d(input_channels, output_channels, kernel_size=1)
            for input_channels, output_channels in zip(
                resampled_channels, self.channels, strict=True
            )
        )
        self.spatial_prior = SpatialPrior(self.channels)

        head_config = UperNetConfig(
            hidden_size=head_channels,
            pool_scales=list(pool_scales),
            num_labels=self.num_classes,
        )
        self.head = UperNetHead(head_config, in_channels=list(self.channels))

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        return (
            parameter
            for parameter in self.backbone.parameters()
            if parameter.requires_grad
        )

    def distillation_feature_tap(self) -> FeatureTap:
        """Fused UPerNet features at stride 4, before the classifier."""
        return FeatureTap(self.head.classifier, self.head.channels, use_input=True)

    def encoder_feature_taps(self) -> list[FeatureTap]:
        """Normalized stride-16 token grids of each pyramid level, before resampling."""
        return [
            FeatureTap(resample, self.hidden_size, use_input=True)
            for resample in self.resample
        ]

    def _pyramid(self, pixel_values: torch.Tensor) -> list[torch.Tensor]:
        batch_size = pixel_values.shape[0]
        grid_size = (
            pixel_values.shape[-2] // self.patch_size,
            pixel_values.shape[-1] // self.patch_size,
        )
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        features = []
        for layer_index, norm, resample, lateral in zip(
            self.layer_indices, self.norms, self.resample, self.lateral, strict=True
        ):
            tokens = norm(outputs.hidden_states[layer_index][:, self.num_prefix_tokens :])
            grid = tokens.transpose(1, 2).reshape(batch_size, self.hidden_size, *grid_size)
            features.append(lateral(resample(grid)))
        prior4, prior8 = self.spatial_prior(pixel_values)
        features[0] = features[0] + prior4
        features[1] = features[1] + prior8
        return features

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        output_size = pixel_values.shape[-2:]
        if output_size[0] % 32 or output_size[1] % 32:
            raise ValueError("DINOv3 UPerNet inputs must be divisible by 32")
        logits = self.head(self._pyramid(pixel_values))
        return F.interpolate(
            logits,
            size=output_size,
            mode="bilinear",
            align_corners=False,
        )
