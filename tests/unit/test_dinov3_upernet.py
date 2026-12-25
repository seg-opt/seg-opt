from pathlib import Path

import torch
from transformers import DINOv3ViTConfig, DINOv3ViTModel

from src.models.dinov3_upernet import DINOv3UperNetSegmenter
from src.utils.utils import load_config
from tests.unit.test_submit_hydra import load_hydra_config


CLASS_NAMES = ("background", "sky", "small_rock", "large_rock")


def tiny_model() -> DINOv3UperNetSegmenter:
    torch.manual_seed(0)
    backbone = DINOv3ViTModel(
        DINOv3ViTConfig(
            patch_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_register_tokens=4,
        )
    )
    return DINOv3UperNetSegmenter(
        backbone, CLASS_NAMES, pyramid_channels=16, head_channels=24
    )


def test_dinov3_upernet_logits_and_distillation_shapes() -> None:
    model = tiny_model()
    images = torch.randn(2, 3, 64, 96)

    logits = model(images)

    assert logits.shape == (2, 4, 64, 96)
    assert model.to_distillation_logits(logits).shape == (2, 4, 64, 96)


def test_dinov3_upernet_feature_tap_is_stride4_head_features() -> None:
    model = tiny_model()
    tap = model.distillation_feature_tap()
    captured = []
    handle = tap.module.register_forward_hook(
        lambda module, inputs, output: captured.append(inputs[0])
    )

    model(torch.randn(2, 3, 64, 96))
    handle.remove()

    assert tap.use_input
    assert captured[0].shape == (2, tap.channels, 16, 24)


def test_dinov3_upernet_trains_backbone_with_separate_parameter_group() -> None:
    model = tiny_model()
    backbone_ids = {id(parameter) for parameter in model.encoder_parameters()}

    assert backbone_ids
    assert all(parameter.requires_grad for parameter in model.encoder_parameters())
    assert backbone_ids <= {id(parameter) for parameter in model.backbone.parameters()}
    assert not any(id(parameter) in backbone_ids for parameter in model.head.parameters())
    assert not any(
        id(parameter) in backbone_ids for parameter in model.spatial_prior.parameters()
    )

    model(torch.randn(2, 3, 64, 64)).mean().backward()

    without_grad = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter.grad is None
    ]
    assert without_grad == []
    assert model.backbone.layer[0].mlp.up_proj.weight.grad is not None


def test_cityscapes_dinov3_upernet_teacher_preset(tmp_path) -> None:
    student = load_hydra_config(
        tmp_path,
        "dataset=cityscapes",
        "method=vanilla",
        "teacher=cityscapes_dinov3_upernet",
        "student=segformer_b0",
    )
    teacher = load_config(student.distillation.teacher.config_path)

    assert teacher.model.name == "dinov3_vitl16_upernet"
    assert not teacher.model.freeze_backbone
    assert teacher.training.learning_rate == 0.0001
    assert teacher.training.backbone_learning_rate == 0.00001
    assert teacher.training.devices == 2
    assert teacher.training.batch_size * teacher.training.accumulate_grad_batches == 8
    assert Path(student.distillation.teacher.checkpoint_path) == (
        Path(teacher.training.output_dir) / "checkpoints" / "best.ckpt"
    )
    assert Path(teacher.training.output_dir).parts[-4:] == (
        "projector_kd", "cityscapes", "teacher_dinov3_upernet", "seed42"
    )
