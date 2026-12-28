import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataloaders import make_dataloaders
from src.data.dataset import (
    LunarDataset,
    MaskVariant,
    SplitManifest,
    load_datasets,
    load_split_manifest,
)
from src.distillation.adaptive import (
    AdaptiveClassWeights,
    ClassAdaptiveKDLoss,
    class_weights_from_frequency,
)
from src.distillation.encoder_kd import (
    ENCODER_LEVELS,
    STUDENT_STRIDES,
    EncoderFeatureKDLoss,
    make_projector,
)
from src.distillation.feature_kd import (
    AttentionProjector,
    ConvProjector,
    LinearProjector,
    LogitFeatureKDLoss,
)
from src.distillation.kd import PixelWiseKDLoss
from src.distillation.sard import SARDLoss
from src.data.processors import SegmentationImageProcessor
from src.data.transforms import EvalSegmentationTransform, TrainSegmentationTransform
from src.models.loaders import load_model
from src.models.segmentation import SemanticSegmenter
from src.train.losses import SegmentationLoss
from src.train.trainer import BaselineModule, DistillationModule
from src.utils.utils import BaselineConfig, DistillationConfig, load_config


@dataclass(frozen=True)
class BaselineComponents:
    model: SemanticSegmenter
    module: BaselineModule
    train_dataset: LunarDataset
    validation_dataset: LunarDataset
    test_dataset: LunarDataset
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    split_manifest: SplitManifest


def build_baseline(
    config: BaselineConfig,
    *,
    sample_limits: tuple[int | None, int | None, int | None] = (None, None, None),
    mask_variant: MaskVariant | None = None,
    include_distillation: bool = True,
) -> BaselineComponents:
    """Build the common model, data, loss, and Lightning module for one baseline."""
    selected_mask_variant = (
        config.data.mask_variant if mask_variant is None else mask_variant
    )
    processor = SegmentationImageProcessor()
    train_transform = TrainSegmentationTransform(
        height=config.data.image_height,
        width=config.data.image_width,
        **asdict(config.data.augmentation),
    )
    eval_transform = EvalSegmentationTransform(
        height=config.data.image_height,
        width=config.data.image_width,
    )
    train_dataset, validation_dataset, test_dataset = load_datasets(
        processor,
        dataset_root=config.data.dataset_root,
        split_manifest=config.data.split_manifest,
        mask_variant=selected_mask_variant,
        train_transform=train_transform,
        eval_transform=eval_transform,
        max_train_samples=sample_limits[0],
        max_val_samples=sample_limits[1],
        max_test_samples=sample_limits[2],
        dataset=config.data.dataset,
    )
    manifest = train_dataset.split_manifest

    loaders = make_dataloaders(
        train_dataset,
        validation_dataset,
        test_dataset,
        batch_size=config.training.batch_size,
        num_workers=config.data.num_workers,
        seed=config.training.seed,
        devices=config.training.devices,
    )
    model = load_model(
        config.model.name,
        model_id=config.model.model_id,
        decoder_model_id=config.model.decoder_model_id,
        pretrained=config.model.pretrained,
        class_names=config.data.class_names,
        ignore_index=config.loss.ignore_index,
    )
    # Transformers returns pretrained task models in evaluation mode. Baseline
    # training starts from train mode; DINOv3's override keeps its frozen
    # backbone in evaluation mode while leaving the probe trainable.
    model.train()
    criterion = SegmentationLoss(
        num_classes=config.num_classes,
        class_weights=None,
        cross_entropy_weight=config.loss.cross_entropy_weight,
        dice_weight=config.loss.dice_weight,
        ignore_index=config.loss.ignore_index,
    )
    module_args = {
        "head_learning_rate": config.training.learning_rate,
        "backbone_learning_rate": config.training.backbone_learning_rate,
        "weight_decay": config.training.weight_decay,
        "warmup_fraction": config.training.warmup_fraction,
        "class_names": config.data.class_names,
        "ignore_index": config.loss.ignore_index,
        "trimap_kernel_size": config.metrics.trimap_kernel_size,
        "class_weighting": build_class_weighting(config, train_dataset),
    }
    if config.distillation is not None and include_distillation:
        teacher = load_distillation_teacher(config)
        fm_args = {}
        if (
            config.distillation.method in ("vanilla_fm", "logit_feature", "sard", "encoder_kd")
            and config.distillation.fm_target is not None
        ):
            fm_args = {
                "fm_target": config.distillation.fm_target,
                "fm_min_zoom": config.distillation.fm_min_zoom,
                "fm_cutmix_probability": config.distillation.fm_cutmix_probability,
            }
        # Passed only when set so existing runs keep their module arguments.
        task_args = {}
        if config.distillation.task_weight != 1.0:
            task_args = {"task_weight": config.distillation.task_weight}
        module: BaselineModule = DistillationModule(
            model,
            criterion,
            teacher=teacher,
            distillation_loss=build_distillation_loss(
                config.distillation,
                num_classes=config.num_classes,
                ignore_index=config.loss.ignore_index,
                student=model,
                teacher=teacher,
                class_weighting=module_args["class_weighting"],
                image_size=(config.data.image_height, config.data.image_width),
            ),
            **module_args,
            **fm_args,
            **task_args,
        )
    else:
        module = BaselineModule(model, criterion, **module_args)
    return BaselineComponents(
        model=model,
        module=module,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        train_loader=loaders[0],
        validation_loader=loaders[1],
        test_loader=loaders[2],
        split_manifest=manifest,
    )


def teacher_validation_iou(config: BaselineConfig) -> torch.Tensor:
    """Read the teacher's per-class validation IoU from its saved metrics.json.

    The file sits next to the teacher's ``checkpoints/`` directory.  Its split
    and class names must match the student's, so the gap is measured on the
    same validation frames.
    """
    if config.distillation is None:
        raise ValueError("teacher_gap needs a distillation teacher")
    checkpoint = Path(config.distillation.teacher.checkpoint_path)
    metrics_path = checkpoint.parent.parent / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"teacher metrics not found: {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    data = metrics.get("data") or {}
    if tuple(data.get("class_names") or ()) != tuple(config.data.class_names):
        raise ValueError("teacher metrics class names do not match the student")
    student_split = load_split_manifest(config.data.split_manifest).sha256
    if data.get("split_sha256") != student_split:
        raise ValueError("teacher metrics were computed on a different split")
    per_class = (metrics.get("validation") or {}).get("per_class") or {}
    missing = [name for name in config.data.class_names if name not in per_class]
    if missing:
        raise ValueError(f"teacher metrics lack validation IoU for {missing}")
    return torch.tensor([float(per_class[name]["iou"]) for name in config.data.class_names])


def training_pixel_counts(
    dataset: LunarDataset,
    num_classes: int,
    *,
    ignore_index: int = 255,
    workers: int = 8,
) -> torch.Tensor:
    """Count non-ignored ground-truth pixels per class over a dataset's raw labels."""

    def count(pair) -> np.ndarray:
        _, labels = dataset.decode_pair(pair)
        labels = np.asarray(labels).ravel()
        labels = labels[labels != ignore_index]
        if labels.size and (labels.min() < 0 or labels.max() >= num_classes):
            raise ValueError("labels contain a class outside the configured range")
        return np.bincount(labels, minlength=num_classes)

    total = np.zeros(num_classes, dtype=np.int64)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for counts in pool.map(count, dataset.pairs):
            total += counts
    return torch.from_numpy(total.astype(np.float64))


def build_class_weighting(
    config: BaselineConfig,
    train_dataset: LunarDataset | None = None,
) -> AdaptiveClassWeights | None:
    """Create the per-class loss weights a config asks for, if any."""
    settings = config.class_weighting
    if settings is None:
        return None
    initial = None
    if settings.mode == "fixed":
        initial = settings.weights
    elif settings.mode == "inverse_frequency":
        if train_dataset is None:
            raise ValueError("inverse_frequency weighting needs the training dataset")
        counts = training_pixel_counts(
            train_dataset,
            config.num_classes,
            ignore_index=config.loss.ignore_index,
            workers=config.data.num_workers,
        )
        initial = class_weights_from_frequency(
            counts, min_weight=settings.min_weight, max_weight=settings.max_weight,
        )
    return AdaptiveClassWeights(
        config.num_classes,
        min_weight=settings.min_weight,
        max_weight=settings.max_weight,
        task_loss=settings.task_loss,
        teacher_gap=settings.teacher_gap,
        teacher_iou=teacher_validation_iou(config) if settings.teacher_gap else None,
        initial_weights=initial,
        adaptive=settings.mode == "error",
    )


def build_distillation_loss(
    config: DistillationConfig,
    *,
    num_classes: int,
    ignore_index: int,
    student: SemanticSegmenter | None = None,
    teacher: SemanticSegmenter | None = None,
    class_weighting: AdaptiveClassWeights | None = None,
    image_size: tuple[int, int] | None = None,
) -> (
    PixelWiseKDLoss | ClassAdaptiveKDLoss | SARDLoss | LogitFeatureKDLoss | EncoderFeatureKDLoss
):
    if config.method == "adaptive":
        if class_weighting is None or class_weighting.num_classes != num_classes:
            raise ValueError("adaptive KD needs class weights for the configured classes")
        return ClassAdaptiveKDLoss(
            class_weights=class_weighting,
            weight=config.adaptive_weight,
            temperature=config.adaptive_temperature,
            spatial_stride=config.spatial_stride,
            ignore_index=ignore_index,
        )
    if config.method == "sard":
        if student is None or teacher is None:
            raise ValueError("SARD needs the student and teacher to size its projections")
        return SARDLoss(
            student_channels=student.distillation_feature_tap().channels,
            teacher_channels=teacher.distillation_feature_tap().channels,
            projection_channels=config.sard_projection_channels,
            denoiser_hidden_channels=config.sard_denoiser_hidden_channels,
            feature_weight=config.sard_feature_weight,
            distribution_weight=config.sard_distribution_weight,
            edge_weight=config.sard_edge_weight,
            corner_weight=config.sard_corner_weight,
            density_weight=config.sard_density_weight,
            density_radius=config.sard_density_radius,
            noise_alpha=config.sard_noise_alpha,
            spatial_stride=config.spatial_stride,
            ignore_index=ignore_index,
        )
    logit_loss = PixelWiseKDLoss(
        num_classes=num_classes,
        weight=config.vanilla_weight,
        temperature=config.vanilla_temperature,
        spatial_stride=config.spatial_stride,
        ignore_index=ignore_index,
    )
    if config.method == "encoder_kd":
        return _encoder_kd_loss(config, logit_loss, student, teacher, image_size)
    if config.method != "logit_feature" or not config.feature_weight:
        return logit_loss
    if student is None or teacher is None or image_size is None:
        raise ValueError(
            "logit_feature needs the student, teacher and image size to build its projector"
        )
    stride = config.feature_spatial_stride
    if image_size[0] % stride or image_size[1] % stride:
        raise ValueError("image size must be divisible by feature_spatial_stride")
    student_channels = student.distillation_feature_tap().channels
    teacher_channels = teacher.distillation_feature_tap().channels
    if config.feature_projector == "conv":
        projector = ConvProjector(
            student_channels, teacher_channels, depth=config.feature_conv_depth
        )
    elif config.feature_projector == "cap":
        projector = AttentionProjector(
            student_channels,
            teacher_channels,
            hw_dims=(image_size[0] // stride, image_size[1] // stride),
            num_heads=config.cap_num_heads,
            softmax_scale=config.cap_softmax_scale,
        )
    else:
        projector = LinearProjector(student_channels, teacher_channels)
    return LogitFeatureKDLoss(
        logit_loss,
        projector,
        feature_weight=config.feature_weight,
        feature_spatial_stride=stride,
        feature_loss=config.feature_loss,
    )


def _encoder_kd_loss(
    config: DistillationConfig,
    logit_loss: PixelWiseKDLoss,
    student: SemanticSegmenter | None,
    teacher: SemanticSegmenter | None,
    image_size: tuple[int, int] | None,
) -> EncoderFeatureKDLoss:
    if image_size is None:
        raise ValueError("encoder_kd needs the image size to build its projectors")
    for role, model in (("student", student), ("teacher", teacher)):
        if not callable(getattr(model, "encoder_feature_taps", None)):
            raise ValueError(
                f"encoder_kd needs a {role} that implements encoder_feature_taps, "
                f"got {type(model).__name__}"
            )
    student_taps, teacher_taps = student.encoder_feature_taps(), teacher.encoder_feature_taps()

    def projectors() -> list:
        return [
            make_projector(
                config.encoder_projector,
                student_taps[level].channels,
                teacher_taps[level].channels,
                (image_size[0] // stride, image_size[1] // stride),
                conv_depth=config.feature_conv_depth,
                num_heads=config.cap_num_heads,
                softmax_scale=config.cap_softmax_scale,
            )
            for level, stride in zip(ENCODER_LEVELS, STUDENT_STRIDES, strict=True)
        ]

    return EncoderFeatureKDLoss(
        logit_loss,
        projectors(),
        projectors() if config.encoder_dfm else None,
        feature_weight=config.feature_weight,
        dfm_beta=config.encoder_dfm_beta,
    )


def _teacher_model_state(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("teacher checkpoint does not contain a state_dict mapping")
    model_state = {
        key.removeprefix("model."): value
        for key, value in state.items()
        if key.startswith("model.")
    }
    if not model_state:
        raise ValueError("teacher checkpoint contains no model.* weights")
    if not all(isinstance(value, torch.Tensor) for value in model_state.values()):
        raise ValueError("teacher checkpoint model weights must be tensors")
    return model_state


def load_distillation_teacher(config: BaselineConfig) -> SemanticSegmenter:
    """Restore a supervised canonical teacher and validate its data provenance."""
    if config.distillation is None:
        raise ValueError("a distillation configuration is required to load a teacher")
    teacher_reference = config.distillation.teacher
    teacher_config_path = Path(teacher_reference.config_path)
    checkpoint_path = Path(teacher_reference.checkpoint_path)
    if not teacher_config_path.is_file():
        raise FileNotFoundError(f"teacher config not found: {teacher_config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {checkpoint_path}")

    teacher_config = load_config(teacher_config_path)
    if teacher_config.distillation is not None:
        raise ValueError("a teacher must be trained without a nested distillation section")
    if teacher_config.data.class_names != config.data.class_names:
        raise ValueError("teacher and student class names must match exactly")
    if teacher_config.data.mask_variant != config.data.mask_variant:
        raise ValueError("teacher and student mask variants must match")
    teacher_manifest = load_split_manifest(teacher_config.data.split_manifest)
    student_manifest = load_split_manifest(config.data.split_manifest)
    if teacher_manifest.sha256 != student_manifest.sha256:
        raise ValueError("teacher and student split manifests must match")

    teacher = load_model(
        teacher_config.model.name,
        model_id=teacher_config.model.model_id,
        decoder_model_id=teacher_config.model.decoder_model_id,
        pretrained=teacher_config.model.pretrained,
        class_names=teacher_config.data.class_names,
        ignore_index=teacher_config.loss.ignore_index,
    )
    try:
        teacher.load_state_dict(_teacher_model_state(checkpoint_path), strict=True)
    except RuntimeError as error:
        raise ValueError(
            "teacher checkpoint is incompatible with its configured model"
        ) from error
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher
