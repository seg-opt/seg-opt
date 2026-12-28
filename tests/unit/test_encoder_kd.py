import pytest
import torch
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from src.baselines import build_distillation_loss
from src.distillation.encoder_kd import (
    EncoderFeatureKDLoss,
    capture_encoder_features,
)
from src.distillation.feature_kd import LinearProjector
from src.distillation.kd import PixelWiseKDLoss
from src.models.segmentation import SegFormerSegmenter
from src.utils.utils import DistillationConfig, TeacherConfig
from tests.unit.test_dinov3_upernet import CLASS_NAMES, tiny_model


def tiny_segformer():
    torch.manual_seed(0)
    model = SegformerForSemanticSegmentation(SegformerConfig(num_labels=4))  # MiT-B0 sizes
    return SegFormerSegmenter(model, CLASS_NAMES)


def encoder_config(**overrides):
    return DistillationConfig(
        method="encoder_kd",
        teacher=TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt"),
        **{"cap_num_heads": 2, "feature_conv_depth": 1, **overrides},
    )


def identity_loss(channels, *, dfm, beta=0.6):
    def projector():
        linear = LinearProjector(channels, channels)
        with torch.no_grad():
            linear.weight.copy_(torch.eye(channels).reshape(channels, channels, 1, 1))
        return linear

    return EncoderFeatureKDLoss(
        PixelWiseKDLoss(num_classes=4, weight=0),
        [projector()],
        [projector()] if dfm else None,
        feature_weight=1.0,
        dfm_beta=beta,
    )


def test_real_encoder_taps_capture_the_paired_maps():
    student, teacher = tiny_segformer().eval(), tiny_model().eval()  # no dropout between calls
    images = torch.randn(2, 3, 64, 96)

    with capture_encoder_features(student) as student_features:
        student(images)
    with torch.no_grad(), capture_encoder_features(teacher) as teacher_features:
        teacher(images)

    assert [tuple(f.shape) for f in student_features] == [(2, 160, 4, 6), (2, 256, 2, 3)]
    assert [tuple(f.shape) for f in teacher_features] == [(2, 32, 4, 6), (2, 32, 4, 6)]
    hidden = student.model.segformer(images, output_hidden_states=True).hidden_states
    torch.testing.assert_close(student_features[0], hidden[2])
    torch.testing.assert_close(student_features[1], hidden[3])
    with torch.no_grad():
        pyramid = teacher._pyramid(images)
        torch.testing.assert_close(teacher.lateral[2](teacher_features[0]), pyramid[2])
        torch.testing.assert_close(
            teacher.lateral[3](teacher.resample[3](teacher_features[1])), pyramid[3]
        )


@pytest.mark.parametrize("projector", ["linear", "conv", "cap"])
@pytest.mark.parametrize("dfm", [True, False])
def test_gradients_reach_student_encoder_and_projectors_not_teacher(projector, dfm):
    student, teacher = tiny_segformer(), tiny_model()
    loss = build_distillation_loss(
        encoder_config(encoder_projector=projector, encoder_dfm=dfm, vanilla_weight=0),
        num_classes=4, ignore_index=255, student=student, teacher=teacher, image_size=(64, 96),
    )
    images = torch.randn(2, 3, 64, 96)
    labels = torch.randint(0, 4, (2, 64, 96))

    with capture_encoder_features(student) as student_features:
        student_logits = student(images)
    with torch.no_grad(), capture_encoder_features(teacher) as teacher_features:
        teacher_logits = teacher(images)
    result = loss(student_logits, teacher_logits, student_features, teacher_features, labels)
    result.total.backward()

    assert result.components["raw_feature"].item() > 0
    assert len(loss.projectors) == 2
    assert (loss.dfm_projectors is not None) == dfm
    assert all(p.grad is not None for p in loss.parameters())
    # The logit term is off, so these gradients come from the feature pairs.
    for stage in (2, 3):
        block = student.model.segformer.encoder.block[stage]
        assert all(p.grad is not None for p in block.parameters())
    assert all(p.grad is None for p in teacher.parameters())


def test_teacher_grid_is_average_pooled_to_the_student_size():
    loss = identity_loss(3, dfm=True)
    student = torch.randn(2, 3, 2, 3)
    teacher = torch.randn(2, 3, 4, 6)
    labels = torch.zeros(2, 8, 12, dtype=torch.long)

    pooled = loss.pair_loss(0, student, F.avg_pool2d(teacher, 2), labels)

    torch.testing.assert_close(loss.pair_loss(0, student, teacher, labels), pooled)


def test_standardized_path_is_invariant_to_per_channel_affine_teacher_changes():
    loss = identity_loss(3, dfm=False)
    student, teacher = torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4)
    labels = torch.zeros(2, 4, 4, dtype=torch.long)
    scale = torch.tensor([0.5, 2.0, 10.0]).reshape(1, 3, 1, 1)
    shift = torch.tensor([-3.0, 0.0, 7.0]).reshape(1, 3, 1, 1)

    torch.testing.assert_close(
        loss.pair_loss(0, student, teacher * scale + shift, labels),
        loss.pair_loss(0, student, teacher, labels),
    )
    assert loss.pair_loss(0, teacher, teacher, labels).item() == pytest.approx(0, abs=1e-6)


def test_dfm_path_is_mse_of_spatially_centered_maps_over_teacher_std():
    student, teacher = torch.randn(2, 3, 4, 4), torch.randn(2, 3, 4, 4)
    labels = torch.zeros(2, 4, 4, dtype=torch.long)
    student_ac = student - student.mean(dim=(2, 3), keepdim=True)
    teacher_ac = teacher - teacher.mean(dim=(2, 3), keepdim=True)
    scale = teacher_ac.flatten(1).std(dim=1, unbiased=False).reshape(2, 1, 1, 1)
    expected = ((student_ac - teacher_ac) / scale).pow(2).mean()

    alt = identity_loss(3, dfm=True, beta=0.0).pair_loss(0, student, teacher, labels)
    ori = identity_loss(3, dfm=False).pair_loss(0, student, teacher, labels)
    mixed = identity_loss(3, dfm=True, beta=0.6).pair_loss(0, student, teacher, labels)

    torch.testing.assert_close(alt, expected)
    torch.testing.assert_close(mixed, 0.6 * ori + 0.4 * alt)
    # Unlike the standardized path, relative channel scale matters here.
    scaled = teacher * torch.tensor([1.0, 3.0, 1.0]).reshape(1, 3, 1, 1)
    alt_loss = identity_loss(3, dfm=True, beta=0.0)
    assert not torch.allclose(alt_loss.pair_loss(0, teacher, scaled, labels), torch.tensor(0.0))


@pytest.mark.parametrize("dfm", [True, False])
def test_feature_loss_averages_only_over_valid_cells(dfm):
    loss = identity_loss(3, dfm=dfm)
    student, teacher = torch.randn(1, 3, 2, 2), torch.randn(1, 3, 2, 2)

    def with_valid(*cells):
        labels = torch.full((1, 2, 2), 255)
        for row, column in cells:
            labels[0, row, column] = 1
        return loss.pair_loss(0, student, teacher, labels)

    torch.testing.assert_close(
        with_valid((0, 0), (1, 1)), (with_valid((0, 0)) + with_valid((1, 1))) / 2
    )
    assert with_valid().item() == 0


def test_total_sums_pairs_times_feature_weight_plus_logit_term():
    loss = EncoderFeatureKDLoss(
        PixelWiseKDLoss(num_classes=4, spatial_stride=1),
        [LinearProjector(3, 5), LinearProjector(4, 5)],
        feature_weight=0.5,
    )
    student_logits, teacher_logits = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    labels = torch.randint(0, 4, (2, 8, 8))
    student = [torch.randn(2, 3, 4, 4), torch.randn(2, 4, 2, 2)]
    teacher = [torch.randn(2, 5, 4, 4), torch.randn(2, 5, 4, 4)]

    result = loss(student_logits, teacher_logits, student, teacher, labels)

    pairs = loss.pair_loss(0, student[0], teacher[0], labels) + loss.pair_loss(
        1, student[1], teacher[1], labels
    )
    torch.testing.assert_close(result.components["raw_feature"], pairs)
    torch.testing.assert_close(
        result.total, result.components["weighted_vanilla"] + 0.5 * pairs
    )
