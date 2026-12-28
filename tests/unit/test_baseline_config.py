from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml
from torch import nn

from src.baselines import build_baseline, build_distillation_loss, load_distillation_teacher
from src.distillation.kd import PixelWiseKDLoss
from src.utils.artifacts import parameter_counts, sha256_file, to_builtin, write_json
from src.utils.utils import (
    BASELINE_NAMES,
    DistillationConfig,
    TeacherConfig,
    TrainingConfig,
    load_config,
    resolved_config,
    write_resolved_config,
)


from tests.unit.test_submit_hydra import load_hydra_config


def test_baselines_benchmark_configs_match_the_comparison_protocol(tmp_path):
    students = (
        "dinov3_vitl16", "fast_scnn", "mask2former_swinl", "resnet101_unet",
        "resnet34_unet", "segformer_b0", "segformer_b2", "segformer_b4",
    )
    configs = [
        load_hydra_config(tmp_path, "dataset=lunar", "method=supervised", "teacher=none", f"student={student}")
        for student in students
    ]

    assert {config.model.name for config in configs} <= BASELINE_NAMES
    assert all(config.data.mask_variant == "clean" for config in configs)
    assert all(
        Path(config.data.split_manifest).name == "split_seed42_aligned.json"
        for config in configs
    )
    assert all(config.metrics.trimap_kernel_size == 7 for config in configs)
    assert all(config.training.seed == 42 for config in configs)
    assert all(config.data.image_height == 512 for config in configs)
    assert all(config.data.image_width == 768 for config in configs)
    assert all(Path(config.data.dataset_root).is_absolute() for config in configs)
    assert all(Path(config.data.split_manifest).is_absolute() for config in configs)
    assert all(Path(config.training.output_dir).is_absolute() for config in configs)
    assert all(
        config.training.batch_size * config.training.accumulate_grad_batches == 16
        for config in configs
    )
    assert all(config.distillation is None for config in configs)
    for path in tmp_path.glob("*/config.yaml"):
        contents = path.read_text(encoding="utf-8")
        assert "distillation:" not in contents
        assert "teacher:" not in contents
        assert "student:" not in contents


def test_resolved_configuration_round_trip(tmp_path):
    config = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=supervised',
        'teacher=none',
        'student=fast_scnn',
        'training.output_dir=results/baselines_benchmark/fast_scnn/seed42',
        'training.batch_size=16',
        'training.accumulate_grad_batches=1',
        'training.learning_rate=0.0005',
        'training.backbone_learning_rate=null',
    )
    resolved_path = tmp_path / "config.yaml"

    write_resolved_config(config, resolved_path)

    assert load_config(resolved_path) == config


@pytest.mark.parametrize("seed", [0, 42, 43, 44, 2**32 - 1])
def test_training_seed_accepts_uint32_without_changing_data_split(seed, tmp_path):
    config = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=supervised',
        'teacher=none',
        'student=fast_scnn',
        'training.output_dir=results/baselines_benchmark/fast_scnn/seed42',
        'training.batch_size=16',
        'training.accumulate_grad_batches=1',
        'training.learning_rate=0.0005',
        'training.backbone_learning_rate=null',
    )
    split_manifest = Path(config.data.split_manifest)
    split_checksum = sha256_file(split_manifest)

    updated = replace(config, training=replace(config.training, seed=seed))
    resolved_path = tmp_path / "config.yaml"
    write_resolved_config(updated, resolved_path)
    restored = load_config(resolved_path)

    assert updated.training.seed == seed
    assert config.training.seed == 42
    assert updated.data is config.data
    assert restored == updated
    assert restored.data == config.data
    assert Path(restored.data.split_manifest) == split_manifest
    assert split_manifest.name == "split_seed42_aligned.json"
    assert sha256_file(split_manifest) == split_checksum


@pytest.mark.parametrize("seed", [-1, 2**32, True, 1.5, "43"])
def test_training_seed_rejects_invalid_values(seed, tmp_path):
    config = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=supervised',
        'teacher=none',
        'student=fast_scnn',
        'training.output_dir=results/baselines_benchmark/fast_scnn/seed42',
        'training.batch_size=16',
        'training.accumulate_grad_batches=1',
        'training.learning_rate=0.0005',
        'training.backbone_learning_rate=null',
    )

    with pytest.raises(ValueError, match="seed"):
        replace(config.training, seed=seed)


def test_training_defaults_to_seed42_and_80_epochs(tmp_path):
    training = TrainingConfig(
        output_dir=str(tmp_path),
        batch_size=1,
        accumulate_grad_batches=16,
        learning_rate=5.0e-4,
    )

    assert training.seed == 42
    assert training.epochs == 80


def test_resnet101_teacher_preserves_resnet34_training_protocol(tmp_path):
    larger = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=supervised',
        'teacher=none',
        'student=resnet101_unet',
        'training.output_dir=results/baselines_benchmark/resnet101_unet/seed42',
        'training.learning_rate=0.0003',
        'training.backbone_learning_rate=3e-05',
    )
    previous = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=supervised',
        'teacher=none',
        'student=resnet34_unet',
        'training.output_dir=results/baselines_benchmark/resnet34_unet/seed42',
        'training.learning_rate=0.0003',
        'training.backbone_learning_rate=3e-05',
    )

    assert larger.model.model_id == "resnet101"
    assert larger.model.pretrained
    assert larger.data == previous.data
    assert larger.loss == previous.loss
    assert larger.metrics == previous.metrics
    assert replace(
        larger.training, output_dir=previous.training.output_dir
    ) == previous.training
    assert larger.training.output_dir != previous.training.output_dir


@pytest.mark.parametrize(
    ("method", "teacher"),
    [("supervised", "none"), ("vanilla", "benchmark_segformer_b4"),
     ("sard", "benchmark_segformer_b4"),
     ("vanilla", "strong_dinov3_mask2former")],
)
def test_canonical_full_run_configs_use_80_epochs(method, teacher, tmp_path):
    config = load_hydra_config(
        tmp_path, "dataset=lunar", f"method={method}", f"teacher={teacher}", "student=fast_scnn",
    )
    assert config.training.epochs == 80


@pytest.mark.parametrize("student_name", ["fast_scnn", "segformer_b0"])
def test_strong_teacher_configs_do_not_reuse_the_unverified_historical_checkpoint(student_name, tmp_path):
    teacher = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=supervised',
        'teacher=none',
        'student=dinov3_vitl16_mask2former',
        'training.output_dir=results/strong_teacher_distillation/teacher_dinov3_mask2former/seed42',
        'training.batch_size=1',
        'training.accumulate_grad_batches=16',
        'training.learning_rate=0.0001',
        'training.backbone_learning_rate=null',
    )
    student = load_hydra_config(
        tmp_path, "dataset=lunar", "method=vanilla", "teacher=strong_dinov3_mask2former",
        f"student={student_name}",
    )

    assert teacher.training.epochs == student.training.epochs == 80
    assert Path(teacher.training.output_dir).parts[-3:] == (
        "strong_teacher_distillation", "teacher_dinov3_mask2former", "seed42"
    )
    assert student.distillation is not None
    assert load_config(student.distillation.teacher.config_path) == teacher
    assert Path(student.distillation.teacher.checkpoint_path) == (
        Path(teacher.training.output_dir) / "checkpoints" / "best.ckpt"
    )


LOGIT_FEATURE_FIELDS = {
    "feature_weight", "feature_spatial_stride", "feature_projector", "feature_loss",
    "feature_conv_depth", "cap_num_heads", "cap_softmax_scale",
}
FUNCTION_MATCHING_FIELDS = {"fm_target", "fm_min_zoom", "fm_cutmix_probability"}


@pytest.mark.parametrize("method", ["vanilla", "sard"])
def test_legacy_distillation_config_drops_inactive_fields(tmp_path, method):
    config = load_hydra_config(
        tmp_path, "dataset=lunar", f"method={method}",
        "teacher=benchmark_segformer_b4", "student=fast_scnn",
    )
    config_path = tmp_path / "resolved.yaml"
    write_resolved_config(config, config_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    legacy_fields = {
        "body_weight": 20.0, "edge_weight": 50.0, "edge_alpha": 2.0,
        "edge_kernel_size": 7, "body_temperature": 1.0,
        "edge_temperature": 1.0, "prm": True, "pom": True,
    }
    assert legacy_fields.keys().isdisjoint(raw["distillation"])
    assert LOGIT_FEATURE_FIELDS.isdisjoint(raw["distillation"])
    assert FUNCTION_MATCHING_FIELDS.isdisjoint(raw["distillation"])
    raw["distillation"].update(legacy_fields)
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    assert load_config(config_path) == config

    raw["distillation"]["method"] = "bpkd"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="distillation method"):
        load_config(config_path)


@pytest.mark.parametrize(
    ("student_name", "model_id", "pretrained"),
    [("fast_scnn", None, False), ("segformer_b0", "nvidia/mit-b0", True)],
)
def test_segformer_b4_logit_distillation_configs(student_name, model_id, pretrained, tmp_path):
    config = load_hydra_config(
        tmp_path, "dataset=lunar", "method=vanilla", "teacher=benchmark_segformer_b4",
        f"student={student_name}",
        f"training.output_dir=results/logit_distillation/{student_name}_from_segformer_b4/seed42",
    )

    assert config.model.name == student_name
    assert config.model.model_id == model_id
    assert config.model.pretrained == pretrained
    assert config.data.mask_variant == "clean"
    assert config.training.batch_size == 8
    assert config.training.accumulate_grad_batches == 2
    assert config.training.batch_size * config.training.accumulate_grad_batches == 16
    assert Path(config.training.output_dir).parts[-3:] == (
        "logit_distillation",
        f"{student_name}_from_segformer_b4",
        "seed42",
    )
    assert config.distillation is not None
    assert config.distillation.method == "vanilla"
    assert config.distillation.spatial_stride == 8
    assert config.distillation.vanilla_weight == 1.0
    assert config.distillation.vanilla_temperature == 1.0
    assert load_config(config.distillation.teacher.config_path).model.name == "segformer_b4"
    assert Path(config.distillation.teacher.checkpoint_path).parts[-6:] == (
        "results",
        "baselines_benchmark",
        "segformer_b4",
        "seed42",
        "checkpoints",
        "best.ckpt",
    )


@pytest.mark.parametrize("teacher_name", ["resnet34_unet", "resnet101_unet"])
def test_cnn_teacher_to_fast_scnn_logit_distillation_config(teacher_name: str, tmp_path) -> None:
    config = load_hydra_config(
        tmp_path, "dataset=lunar", "method=vanilla", f"teacher=benchmark_{teacher_name}", "student=fast_scnn",
        f"training.output_dir=results/logit_distillation/fast_scnn_from_{teacher_name}/seed42",
        "training.batch_size=16", "training.accumulate_grad_batches=1",
        "training.learning_rate=0.0005", "training.backbone_learning_rate=null",
    )
    baseline = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=supervised',
        'teacher=none',
        'student=fast_scnn',
        'training.output_dir=results/baselines_benchmark/fast_scnn/seed42',
        'training.batch_size=16',
        'training.accumulate_grad_batches=1',
        'training.learning_rate=0.0005',
        'training.backbone_learning_rate=null',
    )
    teacher = load_hydra_config(
        tmp_path, "dataset=lunar", "method=supervised", "teacher=none", f"student={teacher_name}",
        f"training.output_dir=results/baselines_benchmark/{teacher_name}/seed42",
        "training.learning_rate=0.0003", "training.backbone_learning_rate=3e-05",
    )

    assert config.model == baseline.model
    assert config.data == baseline.data == teacher.data
    assert config.loss == baseline.loss == teacher.loss
    assert config.metrics == baseline.metrics == teacher.metrics
    assert replace(
        config.training, output_dir=baseline.training.output_dir
    ) == baseline.training
    assert Path(config.training.output_dir).parts[-3:] == (
        "logit_distillation",
        f"fast_scnn_from_{teacher_name}",
        "seed42",
    )
    assert config.distillation is not None
    assert config.distillation.method == "vanilla"
    assert config.distillation.spatial_stride == 8
    assert config.distillation.vanilla_weight == 1.0
    assert config.distillation.vanilla_temperature == 1.0
    assert teacher.model.name == teacher_name
    assert teacher.distillation is None
    assert load_config(config.distillation.teacher.config_path) == teacher
    assert Path(config.distillation.teacher.checkpoint_path) == (
        Path(teacher.training.output_dir) / "checkpoints" / "best.ckpt"
    )


@pytest.mark.parametrize(
    ("config_name", "weight", "temperature"),
    [
        ("segformer_b0_from_segformer_b4_s4_w1_t1", 1.0, 1.0),
        ("segformer_b0_from_segformer_b4_s4_w1_t2", 1.0, 2.0),
        ("segformer_b0_from_segformer_b4_s4_w4_t1", 4.0, 1.0),
        ("segformer_b0_from_segformer_b4_s4_w4_t2", 4.0, 2.0),
    ],
)
def test_segformer_b4_to_b0_stride4_vanilla_kd_sweep(tmp_path, config_name, weight, temperature
):
    config = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=vanilla',
        'teacher=benchmark_segformer_b4',
        'student=segformer_b0',
        'training.output_dir=results/logit_distillation/segformer_b0_from_segformer_b4/seed42',
        'distillation.spatial_stride=4',
        f'distillation.vanilla_weight={weight}',
        f'distillation.vanilla_temperature={temperature}',
        f'training.output_dir=results/logit_distillation/{config_name}/seed42',
    )

    assert config.model.name == "segformer_b0"
    assert config.training.batch_size * config.training.accumulate_grad_batches == 16
    assert Path(config.training.output_dir).parts[-3:] == (
        "logit_distillation",
        config_name,
        "seed42",
    )
    assert config.distillation is not None
    assert config.distillation.method == "vanilla"
    assert config.distillation.spatial_stride == 4
    assert config.distillation.vanilla_weight == weight
    assert config.distillation.vanilla_temperature == temperature
    assert load_config(config.distillation.teacher.config_path).model.name == "segformer_b4"


def test_config_rejects_unknown_distillation_fields(tmp_path):
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text(
        """
model: {name: fast_scnn, pretrained: false}
data:
  dataset_root: datasets/artificial_lunar_landscape
  split_manifest: experiments/baselines_benchmark/split_seed42_aligned.json
training:
  output_dir: results/logit_distillation/test
  batch_size: 1
  accumulate_grad_batches: 16
  learning_rate: 5.0e-4
distillation:
  method: vanilla
  teacher: {config_path: teacher.yaml, checkpoint_path: teacher.ckpt}
  typo: true
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unsupported fields"):
        load_config(config_path)


def test_teacher_loader_validates_provenance_and_restores_only_model_weights(
    tmp_path,
    monkeypatch,
):
    config = load_hydra_config(
        tmp_path,
        'dataset=lunar',
        'method=vanilla',
        'teacher=benchmark_segformer_b4',
        'student=fast_scnn',
        'training.output_dir=results/logit_distillation/fast_scnn_clean/seed42',
        'training.batch_size=2',
        'training.accumulate_grad_batches=8',
        'training.learning_rate=0.0005',
        'training.backbone_learning_rate=null',
    )
    source = nn.Conv2d(3, 4, kernel_size=1)
    checkpoint = tmp_path / "teacher.ckpt"
    torch.save(
        {
            "state_dict": {
                f"model.{name}": value.detach().clone()
                for name, value in source.state_dict().items()
            }
        },
        checkpoint,
    )
    assert config.distillation is not None
    config = replace(
        config,
        distillation=replace(
            config.distillation,
            teacher=TeacherConfig(
                config_path=config.distillation.teacher.config_path,
                checkpoint_path=str(checkpoint),
            ),
        ),
    )
    monkeypatch.setattr("src.baselines.load_model", lambda *args, **kwargs: nn.Conv2d(3, 4, 1))

    teacher = load_distillation_teacher(config)

    assert not teacher.training
    assert not any(parameter.requires_grad for parameter in teacher.parameters())
    for actual, expected in zip(teacher.state_dict().values(), source.state_dict().values()):
        torch.testing.assert_close(actual, expected)

    wrong_mask_variant = replace(config, data=replace(config.data, mask_variant="ground"))
    with pytest.raises(ValueError, match="mask variants"):
        load_distillation_teacher(wrong_mask_variant)

    wrong_manifest_path = tmp_path / "wrong_split.json"
    reference_manifest = Path(
        "experiments/baselines_benchmark/split_seed42_aligned.json"
    )
    wrong_manifest_path.write_text(
        reference_manifest.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    wrong_manifest = replace(
        config,
        data=replace(
            config.data,
            split_manifest=str(wrong_manifest_path),
        ),
    )
    with pytest.raises(ValueError, match="split manifests"):
        load_distillation_teacher(wrong_manifest)


def test_artifact_helpers_return_json_native_values(tmp_path):
    model = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    model[0].requires_grad_(False)
    source = tmp_path / "checkpoint.ckpt"
    source.write_bytes(b"baseline-checkpoint")
    destination = tmp_path / "metrics.json"
    contents = {
        "counts": parameter_counts(model),
        "metric": torch.tensor(0.75),
        "confusion": torch.tensor([[1, 2], [3, 4]]),
        "path": source,
    }

    write_json(destination, contents)

    assert sha256_file(source) == "a47916d5f2e5b324bd8d58f1a672e9dbcae084f4ce451ec0885501df9a87f61f"
    assert parameter_counts(model) == {"total": 26, "trainable": 10}
    assert to_builtin(contents)["metric"] == pytest.approx(0.75)
    assert '"confusion": [' in destination.read_text(encoding="utf-8")


def test_standalone_lusnar_configuration(tmp_path):
    config = load_hydra_config(
        tmp_path,
        'dataset=lusnar',
        'method=supervised',
        'teacher=none',
        'student=segformer_b0',
        'training.output_dir=results/lusnar/segformer_b0/seed42',
        'training.epochs=20',
    )
    assert config.data.dataset == "lusnar"
    assert config.data.class_names == ("regolith", "crater", "rock", "mountain", "sky")
    assert config.num_classes == 5
    assert config.data.mask_variant == "ground"
    assert (config.data.image_height, config.data.image_width) == (512, 512)
    assert config.training.seed == 42
    assert config.training.epochs == 20
    assert config.distillation is None
    assert Path(config.training.output_dir).parts[-4:] == ("results", "lusnar", "segformer_b0", "seed42")
    resolved_path = tmp_path / "lusnar.yaml"
    write_resolved_config(config, resolved_path)
    assert load_config(resolved_path) == config
    with pytest.raises(ValueError, match="class_names must be ordered"):
        replace(config.data, class_names=tuple(reversed(config.data.class_names)))
    with pytest.raises(ValueError, match="only supports mask_variant"):
        replace(config.data, mask_variant="clean")


def test_logit_feature_hydra_preset_round_trip(tmp_path):
    config = load_hydra_config(
        tmp_path, "dataset=cityscapes", "method=logit_feature",
        "teacher=cityscapes_dinov3_mask2former", "student=segformer_b0",
    )
    settings = resolved_config(config)["distillation"]
    assert settings.items() >= {
        "method": "logit_feature",
        "spatial_stride": 8,
        "vanilla_weight": 1.0,
        "vanilla_temperature": 1.0,
        "feature_weight": 1.0,
        "feature_spatial_stride": 16,
        "feature_projector": "linear",
        "feature_loss": "cosine",
        "feature_conv_depth": 4,
        "cap_num_heads": 8,
        "cap_softmax_scale": 5.0,
    }.items()
    assert FUNCTION_MATCHING_FIELDS.isdisjoint(settings)

    config_path = tmp_path / "logit_feature.yaml"
    write_resolved_config(config, config_path)
    assert load_config(config_path) == config


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"vanilla_weight": 0, "feature_weight": 0}, "non-zero vanilla_weight or feature_weight"),
        ({"feature_weight": -1}, "feature_weight must be non-negative"),
        ({"feature_spatial_stride": 0}, "must be positive"),
        ({"feature_conv_depth": 0}, "must be positive"),
        ({"cap_num_heads": 0}, "must be positive"),
        ({"cap_softmax_scale": 0}, "must be positive"),
        ({"feature_projector": "mlp"}, "feature_projector"),
        ({"feature_loss": "l1"}, "feature_loss"),
    ],
)
def test_logit_feature_config_validation(overrides, message):
    teacher = TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt")
    DistillationConfig(method="logit_feature", teacher=teacher, vanilla_weight=0)
    DistillationConfig(method="logit_feature", teacher=teacher, feature_weight=0)
    with pytest.raises(ValueError, match=message):
        DistillationConfig(method="logit_feature", teacher=teacher, **overrides)


@pytest.mark.parametrize("fm_target", ["teacher", "labels"])
def test_vanilla_fm_hydra_preset_round_trip(fm_target, tmp_path):
    config = load_hydra_config(
        tmp_path, "dataset=cityscapes", "method=vanilla_fm",
        "teacher=cityscapes_dinov3_upernet", "student=segformer_b0",
        f"distillation.fm_target={fm_target}",
    )
    settings = resolved_config(config)["distillation"]
    assert settings.items() >= {
        "method": "vanilla_fm",
        "spatial_stride": 8,
        "vanilla_weight": 1.0,
        "vanilla_temperature": 1.0,
        "fm_target": fm_target,
        "fm_min_zoom": 0.5,
        "fm_cutmix_probability": 1.0,
    }.items()
    assert LOGIT_FEATURE_FIELDS.isdisjoint(settings)

    config_path = tmp_path / "vanilla_fm.yaml"
    write_resolved_config(config, config_path)
    assert load_config(config_path) == config

    loss = build_distillation_loss(config.distillation, num_classes=19, ignore_index=255)
    assert isinstance(loss, PixelWiseKDLoss)
    assert (loss.weight, loss.temperature, loss.spatial_stride) == (1.0, 1.0, 8)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"fm_target": "student"}, "fm_target"),
        ({"fm_min_zoom": 0}, "fm_min_zoom"),
        ({"fm_min_zoom": 1.5}, "fm_min_zoom"),
        ({"fm_cutmix_probability": -0.1}, "fm_cutmix_probability"),
        ({"fm_cutmix_probability": 1.1}, "fm_cutmix_probability"),
        ({"vanilla_weight": 0}, "vanilla_weight"),
    ],
)
def test_vanilla_fm_config_validation(overrides, message):
    teacher = TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt")
    DistillationConfig(method="vanilla_fm", teacher=teacher, fm_min_zoom=1, fm_cutmix_probability=0)
    DistillationConfig(method="vanilla_fm", teacher=teacher, fm_target="labels", vanilla_weight=0)
    DistillationConfig(method="vanilla", teacher=teacher, fm_target="student", fm_min_zoom=0)
    with pytest.raises(ValueError, match=message):
        DistillationConfig(method="vanilla_fm", teacher=teacher, **overrides)


FM_FEATURE_OVERRIDES = (
    "dataset=cityscapes", "teacher=cityscapes_dinov3_upernet", "student=segformer_b0",
)


@pytest.mark.parametrize("method", ["logit_feature", "sard"])
def test_feature_function_matching_presets_round_trip(method, tmp_path):
    plain = load_hydra_config(tmp_path, f"method={method}", *FM_FEATURE_OVERRIDES)
    config = load_hydra_config(tmp_path, f"method={method}_fm", *FM_FEATURE_OVERRIDES)

    settings = resolved_config(config)["distillation"]
    assert settings.items() >= {
        "method": method, "fm_target": "teacher", "fm_min_zoom": 0.5,
        "fm_cutmix_probability": 1.0,
    }.items()
    assert config.distillation == replace(
        plain.distillation, teacher=config.distillation.teacher,
        fm_target="teacher", fm_min_zoom=0.5, fm_cutmix_probability=1.0,
    )
    assert plain.distillation.fm_target is None
    assert FUNCTION_MATCHING_FIELDS.isdisjoint(resolved_config(plain)["distillation"])
    config_path = tmp_path / f"{method}_fm.yaml"
    write_resolved_config(config, config_path)
    assert load_config(config_path) == config


@pytest.mark.parametrize("method", ["logit_feature", "sard"])
def test_feature_function_matching_config_validation(method):
    teacher = TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt")
    with pytest.raises(ValueError, match="fm_target must be 'teacher' or null"):
        DistillationConfig(method=method, teacher=teacher, fm_target="labels")
    with pytest.raises(ValueError, match="fm_min_zoom"):
        DistillationConfig(method=method, teacher=teacher, fm_target="teacher", fm_min_zoom=0)
    DistillationConfig(method=method, teacher=teacher, fm_min_zoom=0)


@pytest.mark.parametrize("method", ["logit_feature", "sard"])
def test_build_baseline_wires_function_matching_into_feature_methods(method, tmp_path, monkeypatch):
    dataset = SimpleNamespace(split_manifest=None)
    monkeypatch.setattr("src.baselines.load_datasets", lambda *a, **k: (dataset,) * 3)
    monkeypatch.setattr("src.baselines.make_dataloaders", lambda *a, **k: (None,) * 3)
    monkeypatch.setattr("src.baselines.load_model", lambda *a, **k: nn.Conv2d(3, 4, 1))
    monkeypatch.setattr("src.baselines.load_distillation_teacher", lambda c: nn.Conv2d(3, 4, 1))
    monkeypatch.setattr("src.baselines.build_distillation_loss", lambda *a, **k: nn.Identity())
    config = load_hydra_config(tmp_path, f"method={method}_fm", *FM_FEATURE_OVERRIDES)
    config = replace(config, distillation=replace(
        config.distillation, fm_min_zoom=0.75, fm_cutmix_probability=0.25,
    ))
    plain = load_hydra_config(tmp_path, f"method={method}", *FM_FEATURE_OVERRIDES)

    module = build_baseline(config).module
    assert (module.fm_target, module.fm_min_zoom, module.fm_cutmix_probability) == (
        "teacher", 0.75, 0.25,
    )
    assert build_baseline(plain).module.fm_target is None


def test_vanilla_fm_defaults_to_teacher_target():
    teacher = TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt")
    assert DistillationConfig(method="vanilla_fm", teacher=teacher).fm_target == "teacher"


@pytest.mark.parametrize("method", ["vanilla", "adaptive", "sard", "logit_feature", "vanilla_fm"])
def test_task_weight_config_validation(method):
    teacher = TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt")
    assert DistillationConfig(method=method, teacher=teacher).task_weight == 1.0
    DistillationConfig(method=method, teacher=teacher, task_weight=0.0)
    for value in (-0.1, float("nan")):
        with pytest.raises(ValueError, match="task_weight must be a non-negative number"):
            DistillationConfig(method=method, teacher=teacher, task_weight=value)


TASK_WEIGHT_OVERRIDES = (
    "dataset=cityscapes", "method=vanilla", "teacher=cityscapes_dinov3_upernet",
    "student=segformer_b0",
)


def test_task_weight_hydra_override_round_trip(tmp_path):
    plain = load_hydra_config(tmp_path, *TASK_WEIGHT_OVERRIDES)
    config = load_hydra_config(tmp_path, *TASK_WEIGHT_OVERRIDES, "+distillation.task_weight=0.0")

    assert "task_weight" not in resolved_config(plain)["distillation"]
    assert resolved_config(config)["distillation"]["task_weight"] == 0.0
    assert config.distillation == replace(
        plain.distillation, teacher=config.distillation.teacher, task_weight=0.0
    )
    config_path = tmp_path / "task_weight.yaml"
    write_resolved_config(config, config_path)
    assert load_config(config_path) == config


def test_build_baseline_wires_task_weight(tmp_path, monkeypatch):
    dataset = SimpleNamespace(split_manifest=None)
    monkeypatch.setattr("src.baselines.load_datasets", lambda *a, **k: (dataset,) * 3)
    monkeypatch.setattr("src.baselines.make_dataloaders", lambda *a, **k: (None,) * 3)
    monkeypatch.setattr("src.baselines.load_model", lambda *a, **k: nn.Conv2d(3, 4, 1))
    monkeypatch.setattr("src.baselines.load_distillation_teacher", lambda c: nn.Conv2d(3, 4, 1))
    monkeypatch.setattr("src.baselines.build_distillation_loss", lambda *a, **k: nn.Identity())
    plain = load_hydra_config(tmp_path, *TASK_WEIGHT_OVERRIDES)
    config = replace(plain, distillation=replace(plain.distillation, task_weight=0.0))

    assert build_baseline(config).module.task_weight == 0.0
    assert build_baseline(plain).module.task_weight == 1.0


ENCODER_KD_FIELDS = {"encoder_projector", "encoder_dfm", "encoder_dfm_beta"}
ENCODER_KD_OVERRIDES = (
    "dataset=cityscapes", "teacher=cityscapes_dinov3_upernet", "student=segformer_b0",
    "training.devices=2", "training.batch_size=8", "training.accumulate_grad_batches=1",
)


def test_encoder_kd_presets_round_trip(tmp_path):
    plain = load_hydra_config(tmp_path, "method=encoder_kd", *ENCODER_KD_OVERRIDES)
    config = load_hydra_config(tmp_path, "method=encoder_kd_fm", *ENCODER_KD_OVERRIDES)

    settings = resolved_config(plain)["distillation"]
    assert settings.items() >= {
        "method": "encoder_kd", "spatial_stride": 8, "vanilla_weight": 1.0,
        "vanilla_temperature": 1.0, "feature_weight": 1.0, "encoder_projector": "cap",
        "encoder_dfm": True, "encoder_dfm_beta": 0.6, "feature_conv_depth": 4,
        "cap_num_heads": 8, "cap_softmax_scale": 5.0,
    }.items()
    assert {"feature_spatial_stride", "feature_projector", "feature_loss"}.isdisjoint(settings)
    assert FUNCTION_MATCHING_FIELDS.isdisjoint(settings)
    assert resolved_config(config)["distillation"].items() >= {
        "fm_target": "teacher", "fm_min_zoom": 0.5, "fm_cutmix_probability": 1.0,
    }.items()
    assert config.distillation == replace(
        plain.distillation, teacher=config.distillation.teacher,
        fm_target="teacher", fm_min_zoom=0.5, fm_cutmix_probability=1.0,
    )
    for name, item in (("plain", plain), ("fm", config)):
        config_path = tmp_path / f"encoder_kd_{name}.yaml"
        write_resolved_config(item, config_path)
        assert load_config(config_path) == item


@pytest.mark.parametrize(
    "method",
    ["vanilla", "vanilla_fm", "sard", "sard_fm", "logit_feature", "logit_feature_fm"],
)
def test_existing_methods_do_not_serialize_encoder_kd_fields(method, tmp_path):
    config = load_hydra_config(tmp_path, f"method={method}", *FM_FEATURE_OVERRIDES)
    assert ENCODER_KD_FIELDS.isdisjoint(resolved_config(config)["distillation"])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"feature_weight": 0}, "feature_weight > 0"),
        ({"feature_conv_depth": 0}, "must be positive"),
        ({"cap_num_heads": 0}, "must be positive"),
        ({"cap_softmax_scale": 0}, "must be positive"),
        ({"encoder_projector": "mlp"}, "encoder_projector"),
        ({"encoder_dfm": "yes"}, "encoder_dfm must be a boolean"),
        ({"encoder_dfm_beta": 1.1}, "encoder_dfm_beta"),
        ({"encoder_dfm_beta": -0.1}, "encoder_dfm_beta"),
        ({"fm_target": "labels"}, "fm_target must be 'teacher' or null"),
        ({"fm_target": "teacher", "fm_min_zoom": 0}, "fm_min_zoom"),
    ],
)
def test_encoder_kd_config_validation(overrides, message):
    teacher = TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt")
    DistillationConfig(method="encoder_kd", teacher=teacher, vanilla_weight=0)
    DistillationConfig(method="encoder_kd", teacher=teacher, encoder_dfm_beta=0)
    with pytest.raises(ValueError, match=message):
        DistillationConfig(method="encoder_kd", teacher=teacher, **overrides)


def test_encoder_kd_rejects_models_without_encoder_taps():
    config = DistillationConfig(
        method="encoder_kd",
        teacher=TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt"),
    )
    with pytest.raises(ValueError, match="student that implements encoder_feature_taps"):
        build_distillation_loss(
            config, num_classes=4, ignore_index=255, student=nn.Conv2d(3, 4, 1),
            teacher=nn.Conv2d(3, 4, 1), image_size=(64, 64),
        )


def test_build_baseline_wires_function_matching_into_encoder_kd(tmp_path, monkeypatch):
    dataset = SimpleNamespace(split_manifest=None)
    monkeypatch.setattr("src.baselines.load_datasets", lambda *a, **k: (dataset,) * 3)
    monkeypatch.setattr("src.baselines.make_dataloaders", lambda *a, **k: (None,) * 3)
    monkeypatch.setattr("src.baselines.load_model", lambda *a, **k: nn.Conv2d(3, 4, 1))
    monkeypatch.setattr("src.baselines.load_distillation_teacher", lambda c: nn.Conv2d(3, 4, 1))
    monkeypatch.setattr("src.baselines.build_distillation_loss", lambda *a, **k: nn.Identity())

    config = load_hydra_config(tmp_path, "method=encoder_kd_fm", *ENCODER_KD_OVERRIDES)
    plain = load_hydra_config(tmp_path, "method=encoder_kd", *ENCODER_KD_OVERRIDES)

    module = build_baseline(config).module
    assert (module.fm_target, module.fm_min_zoom, module.fm_cutmix_probability) == (
        "teacher", 0.5, 1.0,
    )
    assert build_baseline(plain).module.fm_target is None
