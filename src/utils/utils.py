from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal, Mapping

import yaml


BaselineName = Literal[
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
]

BASELINE_NAMES = {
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
}
CLASS_NAMES = ("background", "sky", "small_rock", "large_rock")
LUSNAR_CLASS_NAMES = ("regolith", "crater", "rock", "mountain", "sky")
BENCHMARK_CLASS_COUNTS = {"cityscapes": 19, "ade20k": 150}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as file:
        contents = yaml.safe_load(file)
    if not isinstance(contents, dict):
        raise ValueError("configuration must contain a YAML mapping")
    return contents


@dataclass(frozen=True)
class ModelConfig:
    name: BaselineName
    model_id: str | None = None
    decoder_model_id: str | None = None
    pretrained: bool = True
    freeze_backbone: bool = False

    def __post_init__(self) -> None:
        if self.name not in BASELINE_NAMES:
            raise ValueError(f"unsupported baseline {self.name!r}")
        if self.name == "fast_scnn" and self.pretrained:
            raise ValueError("Fast-SCNN has no pretrained weights")
        if (
            self.name in {"dinov3_vitl16", "dinov3_vitl16_mask2former"}
            and not self.freeze_backbone
        ):
            raise ValueError("the canonical DINOv3 baselines require a frozen backbone")
        if self.name == "dinov3_vitl16_upernet" and self.freeze_backbone:
            raise ValueError("DINOv3 UPerNet fine-tunes its backbone")


@dataclass(frozen=True)
class AugmentationConfig:
    flip_probability: float = 0.5
    brightness: float = 0.15
    contrast: float = 0.15
    gamma_min: float = 0.85
    gamma_max: float = 1.15

    def __post_init__(self) -> None:
        if not 0 <= self.flip_probability <= 1:
            raise ValueError("flip_probability must be between zero and one")
        if self.brightness < 0 or self.contrast < 0:
            raise ValueError("brightness and contrast must be non-negative")
        if not 0 < self.gamma_min <= self.gamma_max:
            raise ValueError("gamma range must be positive and ordered")


@dataclass(frozen=True)
class DataConfig:
    dataset_root: str
    split_manifest: str
    class_names: tuple[str, ...] = CLASS_NAMES
    image_height: int = 512
    image_width: int = 768
    num_workers: int = 8
    mask_variant: Literal["ground", "clean"] = "ground"
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    dataset: Literal["lunar", "cityscapes", "ade20k", "lusnar"] = "lunar"

    def __post_init__(self) -> None:
        if self.dataset == "lunar":
            if tuple(self.class_names) != CLASS_NAMES:
                raise ValueError(f"class_names must be ordered as {list(CLASS_NAMES)}")
        elif self.dataset == "lusnar":
            if tuple(self.class_names) != LUSNAR_CLASS_NAMES:
                raise ValueError(f"class_names must be ordered as {list(LUSNAR_CLASS_NAMES)}")
            if self.mask_variant != "ground":
                raise ValueError("LUSNAR only supports mask_variant='ground'")
        elif self.dataset in BENCHMARK_CLASS_COUNTS:
            expected = BENCHMARK_CLASS_COUNTS[self.dataset]
            if len(self.class_names) != expected:
                raise ValueError(f"{self.dataset} requires {expected} class_names")
            if len(set(self.class_names)) != len(self.class_names):
                raise ValueError("class_names must be unique")
        else:
            raise ValueError("dataset must be 'lunar', 'cityscapes', 'ade20k' or 'lusnar'")
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError("image dimensions must be positive")
        if self.image_height % 32 or self.image_width % 32:
            raise ValueError("image dimensions must be divisible by 32")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        if self.mask_variant not in {"ground", "clean"}:
            raise ValueError("mask_variant must be 'ground' or 'clean'")


@dataclass(frozen=True)
class LossConfig:
    cross_entropy_weight: float = 1.0
    dice_weight: float = 0.5
    ignore_index: int = 255

    def __post_init__(self) -> None:
        if self.cross_entropy_weight < 0 or self.dice_weight < 0:
            raise ValueError("loss weights cannot be negative")
        if self.cross_entropy_weight == 0 and self.dice_weight == 0:
            raise ValueError("at least one dense loss term must be enabled")


@dataclass(frozen=True)
class TrainingConfig:
    output_dir: str
    batch_size: int
    accumulate_grad_batches: int
    learning_rate: float
    backbone_learning_rate: float | None = None
    epochs: int = 80
    weight_decay: float = 0.05
    warmup_fraction: float = 0.05
    precision: Literal["fp32", "fp16", "bf16"] = "bf16"
    logging_steps: int = 20
    seed: int = 42
    devices: int = 1

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ValueError("epochs and batch_size must be positive")
        if self.accumulate_grad_batches <= 0:
            raise ValueError("accumulate_grad_batches must be positive")
        if isinstance(self.devices, bool) or not isinstance(self.devices, int) or not 1 <= self.devices <= 8:
            raise ValueError("devices must be an integer number of GPUs from 1 to 8")
        if self.batch_size * self.accumulate_grad_batches * self.devices != 16:
            raise ValueError(
                "canonical effective batch size must equal 16: "
                "batch_size x accumulate_grad_batches x devices"
            )
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.backbone_learning_rate is not None and self.backbone_learning_rate <= 0:
            raise ValueError("backbone_learning_rate must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError("warmup_fraction must be in [0, 1)")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("seed must be a non-bool integer in [0, 2**32)")


@dataclass(frozen=True)
class MetricsConfig:
    """Optional boundary diagnostics in addition to standard segmentation metrics."""

    trimap_kernel_size: int | None = None

    def __post_init__(self) -> None:
        if self.trimap_kernel_size is not None and (
            self.trimap_kernel_size <= 0 or self.trimap_kernel_size % 2 == 0
        ):
            raise ValueError("trimap_kernel_size must be a positive odd integer")


@dataclass(frozen=True)
class TeacherConfig:
    """A supervised canonical teacher definition and its trained checkpoint."""

    config_path: str
    checkpoint_path: str

    def __post_init__(self) -> None:
        if not self.config_path:
            raise ValueError("teacher config_path cannot be empty")
        if not self.checkpoint_path:
            raise ValueError("teacher checkpoint_path cannot be empty")


_FUNCTION_MATCHING_METHODS = ("vanilla_fm", "logit_feature", "sard", "encoder_kd")


@dataclass(frozen=True)
class DistillationConfig:
    """Validated settings for vanilla (optionally FM), adaptive, SARD, logit+feature and encoder KD."""

    method: Literal["vanilla", "adaptive", "sard", "logit_feature", "vanilla_fm", "encoder_kd"]
    teacher: TeacherConfig
    spatial_stride: int = 8
    vanilla_weight: float = 1.0
    vanilla_temperature: float = 1.0
    sard_feature_weight: float = 1.0
    sard_distribution_weight: float = 0.5
    sard_edge_weight: float = 2.0
    sard_corner_weight: float = 1.0
    sard_density_weight: float = 1.0
    sard_density_radius: int = 7
    sard_noise_alpha: float = 0.5
    sard_projection_channels: int = 256
    sard_denoiser_hidden_channels: int = 128
    adaptive_weight: float = 1.0
    adaptive_temperature: float = 1.0
    feature_weight: float = 1.0
    feature_spatial_stride: int = 16
    feature_projector: Literal["linear", "conv", "cap"] = "linear"
    feature_loss: Literal["cosine", "mse"] = "cosine"
    feature_conv_depth: int = 4
    cap_num_heads: int = 8
    cap_softmax_scale: float = 5.0
    encoder_projector: Literal["linear", "conv", "cap"] = "cap"
    encoder_dfm: bool = True
    encoder_dfm_beta: float = 0.6
    fm_target: Literal["teacher", "labels"] | None = None
    fm_min_zoom: float = 0.5
    fm_cutmix_probability: float = 1.0
    task_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.method not in {
            "vanilla", "adaptive", "sard", "logit_feature", "vanilla_fm", "encoder_kd",
        }:
            raise ValueError(
                "distillation method must be 'vanilla', 'adaptive', 'sard', "
                "'logit_feature', 'vanilla_fm' or 'encoder_kd'"
            )
        if not self.task_weight >= 0:  # also rejects NaN
            raise ValueError("task_weight must be a non-negative number")
        if self.spatial_stride <= 0:
            raise ValueError("distillation spatial_stride must be positive")
        if self.vanilla_weight < 0:
            raise ValueError("vanilla_weight must be non-negative")
        if self.vanilla_temperature <= 0:
            raise ValueError("vanilla_temperature must be positive")
        if self.method == "vanilla" and self.vanilla_weight == 0:
            raise ValueError("vanilla distillation requires vanilla_weight > 0")
        if self.method == "vanilla_fm":
            if self.fm_target is None:
                # vanilla_fm always matches; logit_feature and sard default to off.
                object.__setattr__(self, "fm_target", "teacher")
            if self.fm_target not in {"teacher", "labels"}:
                raise ValueError("fm_target must be 'teacher' or 'labels'")
            if self.fm_target == "teacher" and self.vanilla_weight == 0:
                raise ValueError("vanilla_fm with fm_target 'teacher' requires vanilla_weight > 0")
        if (
            self.method in {"logit_feature", "sard", "encoder_kd"}
            and self.fm_target not in {None, "teacher"}
        ):
            raise ValueError(
                "fm_target must be 'teacher' or null for logit_feature, sard and encoder_kd"
            )
        if self.method in _FUNCTION_MATCHING_METHODS and self.fm_target is not None:
            if not 0 < self.fm_min_zoom <= 1:
                raise ValueError("fm_min_zoom must be in (0, 1]")
            if not 0 <= self.fm_cutmix_probability <= 1:
                raise ValueError("fm_cutmix_probability must be in [0, 1]")
        if self.method == "logit_feature":
            if min(
                self.feature_spatial_stride,
                self.feature_conv_depth,
                self.cap_num_heads,
                self.cap_softmax_scale,
            ) <= 0:
                raise ValueError(
                    "feature_spatial_stride, feature_conv_depth, cap_num_heads and "
                    "cap_softmax_scale must be positive"
                )
            if self.feature_weight < 0:
                raise ValueError("feature_weight must be non-negative")
            if not (self.vanilla_weight or self.feature_weight):
                raise ValueError(
                    "logit_feature requires a non-zero vanilla_weight or feature_weight"
                )
            if self.feature_projector not in {"linear", "conv", "cap"}:
                raise ValueError("feature_projector must be 'linear', 'conv' or 'cap'")
            if self.feature_loss not in {"cosine", "mse"}:
                raise ValueError("feature_loss must be 'cosine' or 'mse'")
        if self.method == "encoder_kd":
            if min(self.feature_conv_depth, self.cap_num_heads, self.cap_softmax_scale) <= 0:
                raise ValueError(
                    "feature_conv_depth, cap_num_heads and cap_softmax_scale must be positive"
                )
            if not self.feature_weight > 0:
                raise ValueError("encoder_kd requires feature_weight > 0")
            if self.encoder_projector not in {"linear", "conv", "cap"}:
                raise ValueError("encoder_projector must be 'linear', 'conv' or 'cap'")
            if not isinstance(self.encoder_dfm, bool):
                raise ValueError("encoder_dfm must be a boolean")
            if not 0 <= self.encoder_dfm_beta <= 1:
                raise ValueError("encoder_dfm_beta must be in [0, 1]")
        if self.adaptive_weight <= 0:
            raise ValueError("adaptive_weight must be positive")
        if self.adaptive_temperature <= 0:
            raise ValueError("adaptive_temperature must be positive")
        if min(
            self.sard_feature_weight,
            self.sard_distribution_weight,
            self.sard_edge_weight,
            self.sard_corner_weight,
            self.sard_density_weight,
        ) < 0:
            raise ValueError("SARD weights must be non-negative")
        if self.sard_density_radius < 0:
            raise ValueError("sard_density_radius must be non-negative")
        if not 0 < self.sard_noise_alpha < 1:
            raise ValueError("sard_noise_alpha must be in (0, 1)")
        if self.sard_projection_channels <= 0 or self.sard_denoiser_hidden_channels <= 0:
            raise ValueError("SARD channel counts must be positive")
        if self.method == "sard" and not (
            self.sard_feature_weight or self.sard_distribution_weight
        ):
            raise ValueError(
                "SARD requires a non-zero sard_feature_weight or sard_distribution_weight"
            )


@dataclass(frozen=True)
class ClassWeightingConfig:
    """Per-class loss weights (see src/distillation/adaptive.py).

    ``error`` recomputes the weights from validation IoU after every epoch and
    may mix in the teacher's per-class lead with ``teacher_gap``.  ``fixed``
    uses ``weights`` as given and ``inverse_frequency`` derives constant
    weights from training-split pixel counts; both are controls.
    """

    mode: Literal["error", "fixed", "inverse_frequency"] = "error"
    teacher_gap: float = 0.0
    weights: tuple[float, ...] | None = None
    min_weight: float = 0.5
    max_weight: float = 3.0
    task_loss: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("error", "fixed", "inverse_frequency"):
            raise ValueError(
                "class_weighting.mode must be 'error', 'fixed' or 'inverse_frequency'"
            )
        if not 0 < self.min_weight <= 1 <= self.max_weight:
            raise ValueError(
                "class_weighting weights must satisfy 0 < min_weight <= 1 <= max_weight"
            )
        if not 0 <= self.teacher_gap <= 1:
            raise ValueError("class_weighting.teacher_gap must be in [0, 1]")
        if self.teacher_gap and self.mode != "error":
            raise ValueError("class_weighting.teacher_gap needs mode 'error'")
        if (self.mode == "fixed") != (self.weights is not None):
            raise ValueError("class_weighting.weights is required for, and only for, mode 'fixed'")
        if self.weights is not None and any(weight <= 0 for weight in self.weights):
            raise ValueError("class_weighting.weights must be positive")


@dataclass(frozen=True)
class BaselineConfig:
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    loss: LossConfig = field(default_factory=LossConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    distillation: DistillationConfig | None = None
    class_weighting: ClassWeightingConfig | None = None

    def __post_init__(self) -> None:
        method = self.distillation.method if self.distillation else None
        if method == "adaptive" and self.class_weighting is None:
            raise ValueError("distillation method 'adaptive' requires a class_weighting section")
        if self.class_weighting is not None:
            if method not in (None, "adaptive"):
                raise ValueError(
                    "class_weighting is only supported for supervised training "
                    "and the 'adaptive' distillation method"
                )
            if method is None and not self.class_weighting.task_loss:
                raise ValueError(
                    "supervised class_weighting requires task_loss: true"
                )
            if self.class_weighting.teacher_gap and method != "adaptive":
                raise ValueError("class_weighting.teacher_gap needs a teacher (method 'adaptive')")
            if self.class_weighting.mode != "error" and method is not None:
                raise ValueError(
                    "fixed and inverse_frequency class weighting are supervised controls"
                )
            weights = self.class_weighting.weights
            if weights is not None and len(weights) != self.num_classes:
                raise ValueError("class_weighting.weights needs one value per class")

    @property
    def num_classes(self) -> int:
        return len(self.data.class_names)


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a YAML mapping")
    return dict(value)


def _reject_unknown_fields(
    values: Mapping[str, Any],
    allowed: set[str],
    name: str,
) -> None:
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"{name} contains unsupported fields: {unknown}")


def _project_path(value: str | Path) -> str:
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (PROJECT_ROOT / path).resolve())


def _load_distillation_config(value: Any) -> DistillationConfig | None:
    if value is None:
        return None
    raw = _mapping(value, "distillation")
    # Older resolved configs serialized these inactive fields for vanilla and SARD.
    if raw.get("method") in ("vanilla", "adaptive", "sard"):
        for key in (
            "body_weight", "edge_weight", "edge_alpha", "edge_kernel_size",
            "body_temperature", "edge_temperature", "prm", "pom",
        ):
            raw.pop(key, None)
    elif raw.get("method") == "bpkd":
        raise ValueError(
            "distillation method must be 'vanilla', 'adaptive', 'sard', "
            "'logit_feature' or 'vanilla_fm'"
        )
    _reject_unknown_fields(
        raw, {f.name for f in fields(DistillationConfig)}, "distillation"
    )
    if "method" not in raw or "teacher" not in raw:
        raise ValueError("distillation requires method and teacher sections")
    teacher_raw = _mapping(raw.pop("teacher"), "distillation.teacher")
    _reject_unknown_fields(
        teacher_raw, {f.name for f in fields(TeacherConfig)}, "distillation.teacher"
    )
    for key in ("config_path", "checkpoint_path"):
        if key not in teacher_raw:
            raise ValueError(f"distillation.teacher is missing required {key!r}")
        teacher_raw[key] = _project_path(teacher_raw[key])
    return DistillationConfig(
        teacher=TeacherConfig(**teacher_raw),
        **raw,
    )


def load_config(path: str | Path) -> BaselineConfig:
    raw = load_yaml(path)
    _reject_unknown_fields(
        raw, {f.name for f in fields(BaselineConfig)}, "configuration"
    )
    for required in ("model", "data", "training"):
        if required not in raw:
            raise ValueError(f"configuration is missing required {required!r} section")

    model_raw = _mapping(raw["model"], "model")
    _reject_unknown_fields(
        model_raw, {f.name for f in fields(ModelConfig)}, "model"
    )
    data_raw = _mapping(raw["data"], "data")
    _reject_unknown_fields(
        data_raw, {f.name for f in fields(DataConfig)}, "data"
    )
    for key in ("dataset_root", "split_manifest"):
        if key not in data_raw:
            raise ValueError(f"data section is missing required {key!r}")
        data_raw[key] = _project_path(data_raw[key])
    augmentation_raw = _mapping(data_raw.pop("augmentation", {}), "data.augmentation")
    _reject_unknown_fields(
        augmentation_raw, {f.name for f in fields(AugmentationConfig)}, "data.augmentation"
    )
    data_raw["augmentation"] = AugmentationConfig(**augmentation_raw)
    if "class_names" in data_raw:
        data_raw["class_names"] = tuple(data_raw["class_names"])
    training_raw = _mapping(raw["training"], "training")
    _reject_unknown_fields(
        training_raw, {f.name for f in fields(TrainingConfig)}, "training"
    )
    if "output_dir" not in training_raw:
        raise ValueError("training section is missing required 'output_dir'")
    training_raw["output_dir"] = _project_path(training_raw["output_dir"])
    loss_raw = _mapping(raw.get("loss", {}), "loss")
    _reject_unknown_fields(
        loss_raw, {f.name for f in fields(LossConfig)}, "loss"
    )
    metrics_raw = _mapping(raw.get("metrics", {}), "metrics")
    _reject_unknown_fields(metrics_raw, {"trimap_kernel_size"}, "metrics")
    distillation = _load_distillation_config(raw.get("distillation"))
    class_weighting = None
    if raw.get("class_weighting") is not None:
        weighting_raw = _mapping(raw["class_weighting"], "class_weighting")
        _reject_unknown_fields(
            weighting_raw, {f.name for f in fields(ClassWeightingConfig)}, "class_weighting"
        )
        if weighting_raw.get("weights") is not None:
            weighting_raw["weights"] = tuple(float(w) for w in weighting_raw["weights"])
        class_weighting = ClassWeightingConfig(**weighting_raw)
    return BaselineConfig(
        model=ModelConfig(**model_raw),
        data=DataConfig(**data_raw),
        loss=LossConfig(**loss_raw),
        training=TrainingConfig(**training_raw),
        metrics=MetricsConfig(**metrics_raw),
        distillation=distillation,
        class_weighting=class_weighting,
    )


_LOGIT_FEATURE_FIELDS = (
    "feature_weight", "feature_spatial_stride", "feature_projector", "feature_loss",
    "feature_conv_depth", "cap_num_heads", "cap_softmax_scale",
)
_FUNCTION_MATCHING_FIELDS = ("fm_target", "fm_min_zoom", "fm_cutmix_probability")
_ENCODER_KD_FIELDS = ("encoder_projector", "encoder_dfm", "encoder_dfm_beta")
_ENCODER_KD_SHARED_FIELDS = (
    "feature_weight", "feature_conv_depth", "cap_num_heads", "cap_softmax_scale",
)


def resolved_config(config: BaselineConfig) -> dict[str, Any]:
    """Return a YAML/JSON-safe representation of a validated configuration."""
    values = asdict(config)
    distillation = values["distillation"]
    # Keep resolved configs of the other methods identical to before logit_feature.
    if distillation is not None and distillation["method"] != "logit_feature":
        for key in _LOGIT_FEATURE_FIELDS:
            if distillation["method"] != "encoder_kd" or key not in _ENCODER_KD_SHARED_FIELDS:
                distillation.pop(key)
    # And identical to before encoder_kd.
    if distillation is not None and distillation["method"] != "encoder_kd":
        for key in _ENCODER_KD_FIELDS:
            distillation.pop(key)
    # Likewise keep them identical to before function matching.
    if distillation is not None and (
        distillation["method"] not in _FUNCTION_MATCHING_METHODS
        or distillation["fm_target"] is None
    ):
        for key in _FUNCTION_MATCHING_FIELDS:
            distillation.pop(key)
    # And identical to before task_weight when the task loss is unweighted.
    if distillation is not None and distillation["task_weight"] == 1.0:
        distillation.pop("task_weight")
    return values


def write_resolved_config(config: BaselineConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(resolved_config(config), file, sort_keys=False)
