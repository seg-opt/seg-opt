from collections.abc import Sequence

from src.models.dinov3_mask2former import (
    DINOv3Mask2FormerSegmenter,
    DINOv3PyramidBackbone,
)
from src.models.dinov3_upernet import DINOv3UperNetSegmenter
from src.models.fast_scnn import FastSCNN
from src.models.resnet_unet import ResNet34UNet, ResNet101UNet
from src.models.segmentation import (
    DINOv3Segmenter,
    Mask2FormerSegmenter,
    SegFormerSegmenter,
    SemanticSegmenter,
)


BASELINE_MODEL_NAMES = (
    "fast_scnn",
    "resnet34_unet",
    "resnet101_unet",
    "segformer_b0",
    "segformer_b1",
    "segformer_b2",
    "segformer_b4",
    "dinov3_vitl16",
    "dinov3_vitl16_mask2former",
    "dinov3_vitl16_upernet",
    "mask2former_swinl",
)

DEFAULT_MODEL_IDS = {
    "segformer_b0": "nvidia/mit-b0",
    "segformer_b1": "nvidia/mit-b1",
    "segformer_b2": "nvidia/mit-b2",
    "segformer_b4": "nvidia/mit-b4",
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3_vitl16_mask2former": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "dinov3_vitl16_upernet": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "mask2former_swinl": "facebook/mask2former-swin-large-ade-semantic",
}

DEFAULT_MASK2FORMER_DECODER_ID = "facebook/mask2former-swin-large-ade-semantic"


def _class_names(
    num_classes: int | None,
    class_names: Sequence[str] | None,
) -> tuple[str, ...]:
    if class_names is None:
        if num_classes is None:
            raise ValueError("provide class_names or num_classes")
        class_names = tuple(str(index) for index in range(num_classes))
    else:
        class_names = tuple(class_names)
        if num_classes is not None and len(class_names) != num_classes:
            raise ValueError("num_classes must match the length of class_names")
    return tuple(class_names)


def _label_maps(
    class_names: Sequence[str],
) -> tuple[dict[int, str], dict[str, int]]:
    id2label = dict(enumerate(class_names))
    return id2label, {name: class_id for class_id, name in id2label.items()}


def load_resnet34_unet(
    class_names: Sequence[str],
    pretrained: bool = True,
) -> ResNet34UNet:
    from torchvision import models

    weights = models.ResNet34_Weights.DEFAULT if pretrained else None
    encoder = models.resnet34(weights=weights)
    return ResNet34UNet(encoder, class_names)


def load_resnet101_unet(
    class_names: Sequence[str],
    pretrained: bool = True,
) -> ResNet101UNet:
    from torchvision import models

    weights = models.ResNet101_Weights.DEFAULT if pretrained else None
    encoder = models.resnet101(weights=weights)
    return ResNet101UNet(encoder, class_names)


def load_segformer(
    model_id: str,
    class_names: Sequence[str],
    pretrained: bool = True,
) -> SegFormerSegmenter:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    id2label, label2id = _label_maps(class_names)
    labels = {"num_labels": len(class_names), "id2label": id2label, "label2id": label2id}
    if pretrained:
        model = SegformerForSemanticSegmentation.from_pretrained(
            model_id, **labels, ignore_mismatched_sizes=True
        )
    else:
        config = SegformerConfig.from_pretrained(model_id, **labels)
        model = SegformerForSemanticSegmentation(config)
    return SegFormerSegmenter(model, class_names)


def _build_dinov3(
    model_id: str,
    class_names: Sequence[str],
    freeze_backbone: bool = True,
    head_type: str = "linear",
    head_batch_norm: bool = True,
    head_hidden_channels: int = 256,
    head_dropout: float = 0.1,
    unfreeze_last_blocks: int = 0,
) -> DINOv3Segmenter:
    from transformers import AutoModel

    backbone = AutoModel.from_pretrained(model_id)
    return DINOv3Segmenter(
        backbone=backbone,
        num_classes=len(class_names),
        freeze_backbone=freeze_backbone,
        head_type=head_type,
        head_batch_norm=head_batch_norm,
        head_hidden_channels=head_hidden_channels,
        head_dropout=head_dropout,
        unfreeze_last_blocks=unfreeze_last_blocks,
        class_names=class_names,
    )


def _build_mask2former(
    model_id: str,
    class_names: Sequence[str],
    ignore_index: int = 255,
) -> Mask2FormerSegmenter:
    from transformers import Mask2FormerForUniversalSegmentation

    id2label, label2id = _label_maps(class_names)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        model_id,
        num_labels=len(class_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    return Mask2FormerSegmenter(
        model,
        class_names=class_names,
        ignore_index=ignore_index,
    )


def _build_dinov3_mask2former(
    model_id: str,
    decoder_model_id: str,
    class_names: Sequence[str],
    ignore_index: int = 255,
) -> DINOv3Mask2FormerSegmenter:
    from transformers import AutoModel, Mask2FormerForUniversalSegmentation

    id2label, label2id = _label_maps(class_names)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        decoder_model_id,
        num_labels=len(class_names),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )
    pixel_level_module = model.model.pixel_level_module
    output_channels = tuple(pixel_level_module.encoder.channels)
    backbone = AutoModel.from_pretrained(model_id)
    pixel_level_module.encoder = DINOv3PyramidBackbone(
        backbone,
        output_channels,
        freeze_backbone=True,
    )
    return DINOv3Mask2FormerSegmenter(
        model,
        class_names=class_names,
        ignore_index=ignore_index,
    )


def _build_dinov3_upernet(
    model_id: str,
    class_names: Sequence[str],
) -> DINOv3UperNetSegmenter:
    from transformers import AutoModel

    return DINOv3UperNetSegmenter(AutoModel.from_pretrained(model_id), class_names)


def load_model(
    model_name: str,
    *,
    class_names: Sequence[str] | None = None,
    num_classes: int | None = None,
    pretrained: bool | None = None,
    model_id: str | None = None,
    decoder_model_id: str | None = None,
    ignore_index: int = 255,
) -> SemanticSegmenter:
    """Build one of the supervised segmentation benchmark models."""
    if model_name not in BASELINE_MODEL_NAMES:
        raise ValueError(f"unsupported baseline {model_name!r}")

    names = _class_names(num_classes, class_names)
    use_pretrained = model_name != "fast_scnn" if pretrained is None else pretrained

    if model_name == "fast_scnn":
        if use_pretrained:
            raise ValueError("fast_scnn has no pretrained weights")
        return FastSCNN(len(names), class_names=names)
    if model_name == "resnet34_unet":
        return load_resnet34_unet(names, pretrained=use_pretrained)
    if model_name == "resnet101_unet":
        return load_resnet101_unet(names, pretrained=use_pretrained)
    if model_name in {"segformer_b0", "segformer_b1", "segformer_b2", "segformer_b4"}:
        return load_segformer(
            model_id or DEFAULT_MODEL_IDS[model_name],
            names,
            pretrained=use_pretrained,
        )
    if not use_pretrained:
        raise ValueError(f"{model_name} requires pretrained=true")
    if model_name == "dinov3_vitl16":
        return _build_dinov3(
            model_id or DEFAULT_MODEL_IDS[model_name],
            names,
            freeze_backbone=True,
            head_type="linear",
            head_batch_norm=True,
        )
    if model_name == "dinov3_vitl16_mask2former":
        return _build_dinov3_mask2former(
            model_id or DEFAULT_MODEL_IDS[model_name],
            decoder_model_id or DEFAULT_MASK2FORMER_DECODER_ID,
            names,
            ignore_index=ignore_index,
        )
    if model_name == "dinov3_vitl16_upernet":
        return _build_dinov3_upernet(
            model_id or DEFAULT_MODEL_IDS[model_name],
            names,
        )
    return _build_mask2former(
        model_id or DEFAULT_MODEL_IDS[model_name],
        names,
        ignore_index=ignore_index,
    )
