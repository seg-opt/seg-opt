import pytest
import torch
from torch.nn import functional as F

from src.distillation.feature_kd import (
    AttentionProjector,
    ConvProjector,
    LinearProjector,
    LogitFeatureKDLoss,
)
from src.distillation.kd import PixelWiseKDLoss
from src.utils.artifacts import parameter_counts


def feature_loss(projector, feature_loss="cosine", stride=4, vanilla_weight=0.0):
    return LogitFeatureKDLoss(
        PixelWiseKDLoss(num_classes=3, weight=vanilla_weight),
        projector,
        feature_weight=1.0,
        feature_spatial_stride=stride,
        feature_loss=feature_loss,
    )


def identity_projector(channels):
    projector = LinearProjector(channels, channels)
    with torch.no_grad():
        projector.weight.copy_(torch.eye(channels).reshape(channels, channels, 1, 1))
    return projector


@pytest.mark.parametrize(
    "projector",
    [
        LinearProjector(6, 8),
        ConvProjector(6, 8, depth=2),
        AttentionProjector(6, 8, (4, 5), num_heads=2),
    ],
)
def test_projectors_map_student_channels_to_teacher_channels(projector):
    assert projector(torch.randn(2, 6, 4, 5)).shape == (2, 8, 4, 5)


def test_attention_projector_rejects_other_spatial_sizes():
    with pytest.raises(ValueError, match="hw_dims"):
        AttentionProjector(6, 8, (4, 5), num_heads=2)(torch.randn(1, 6, 4, 4))


def test_cross_attention_matches_explicit_softmax_attention():
    torch.manual_seed(0)
    attention = AttentionProjector(6, 8, (3, 4), num_heads=2, softmax_scale=5.0).pos_attention
    student = torch.randn(2, 12, 6)
    queries = torch.randn(2, 12, 8)

    def heads(tokens):
        return tokens.reshape(2, 12, 2, 4).transpose(1, 2)

    q = heads(attention.q(queries))
    k = heads(attention.k(student))
    v = heads(attention.v(student))
    weights = (q @ k.transpose(-2, -1) * (4**-0.5 * 5.0)).softmax(dim=-1)
    expected = attention.proj((weights @ v).transpose(1, 2).reshape(2, 12, 8))

    torch.testing.assert_close(attention(student, queries), expected)


def test_ignored_pixels_do_not_affect_feature_loss():
    torch.manual_seed(0)
    loss = feature_loss(LinearProjector(4, 4), stride=4)
    student = torch.randn(1, 4, 8, 8)
    teacher = torch.randn(1, 4, 8, 8)
    logits = torch.randn(1, 3, 8, 8)
    labels = torch.zeros(1, 8, 8, dtype=torch.long)
    labels[:, :4, :4] = 255
    changed_student = student.clone()
    changed_student[:, :, :4, :4] = 100.0

    original = loss(logits, logits, student, teacher, labels).components["raw_feature"]
    changed = loss(logits, logits, changed_student, teacher, labels).components["raw_feature"]

    torch.testing.assert_close(original, changed)


def test_cosine_loss_is_half_mse_of_normalized_features():
    torch.manual_seed(0)
    student = torch.randn(2, 4, 3, 5)
    teacher = torch.randn(2, 4, 3, 5)
    logits = torch.randn(2, 3, 3, 5)
    labels = torch.zeros(2, 3, 5, dtype=torch.long)

    cosine = feature_loss(identity_projector(4), "cosine", stride=1)
    mse = feature_loss(identity_projector(4), "mse", stride=1)
    normalized_student = F.normalize(student, dim=1)
    normalized_teacher = F.normalize(teacher, dim=1)

    cosine_value = cosine(logits, logits, student, teacher, labels).components["raw_feature"]
    normalized_mse = mse(
        logits, logits, normalized_student, normalized_teacher, labels
    ).components["raw_feature"]

    # mse averages over channels, so the per-pixel squared distance is C times it.
    torch.testing.assert_close(cosine_value, normalized_mse * 4 / 2)


def test_mse_uses_raw_projected_features():
    student = torch.full((1, 2, 4, 4), 3.0)
    teacher = torch.full((1, 2, 4, 4), 1.0)
    logits = torch.zeros(1, 3, 4, 4)
    labels = torch.zeros(1, 4, 4, dtype=torch.long)

    result = feature_loss(identity_projector(2), "mse", stride=2)(
        logits, logits, student, teacher, labels
    )

    assert result.components["raw_feature"].item() == pytest.approx(4.0)


def test_features_are_average_pooled_to_the_feature_stride():
    blocks = torch.arange(4.0).reshape(1, 1, 2, 2) + 1
    teacher = blocks.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
    # Zero-mean per 4x4 block, but not at the block centres bilinear sampling reads.
    perturbation = -torch.ones(1, 1, 8, 8)
    perturbation[..., ::4, ::4] = 15.0
    student = teacher + perturbation
    logits = torch.zeros(1, 3, 8, 8)
    labels = torch.zeros(1, 8, 8, dtype=torch.long)

    result = feature_loss(identity_projector(1), "mse", stride=4)(
        logits, logits, student, teacher, labels
    )

    assert result.components["raw_feature"].item() == pytest.approx(0.0, abs=1e-6)


def test_total_adds_weighted_logit_and_feature_terms():
    torch.manual_seed(0)
    loss = LogitFeatureKDLoss(
        PixelWiseKDLoss(num_classes=3, weight=0.5, spatial_stride=1),
        identity_projector(2),
        feature_weight=2.0,
        feature_spatial_stride=1,
    )
    features = torch.randn(1, 2, 4, 4)
    result = loss(
        torch.randn(1, 3, 4, 4),
        torch.randn(1, 3, 4, 4),
        features,
        torch.randn(1, 2, 4, 4),
        torch.zeros(1, 4, 4, dtype=torch.long),
    )
    components = result.components

    assert {"raw_vanilla", "weighted_vanilla", "raw_feature", "weighted_feature"} <= set(components)
    torch.testing.assert_close(
        result.total, components["weighted_vanilla"] + 2.0 * components["raw_feature"]
    )


def test_projector_parameter_counts_at_target_size():
    counts = {
        "linear": parameter_counts(LinearProjector(256, 256))["total"],
        "conv": parameter_counts(ConvProjector(256, 256, depth=4))["total"],
        "cap": parameter_counts(AttentionProjector(256, 256, (32, 64)))["total"],
    }

    assert counts["linear"] == 256 * 256
    assert 2.3e6 < counts["conv"] < 2.5e6
    assert 2.3e6 < counts["cap"] < 2.7e6
