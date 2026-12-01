from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from src.baselines import build_class_weighting, build_distillation_loss
from src.distillation.adaptive import (
    AdaptiveClassWeights,
    ClassAdaptiveKDLoss,
    class_weights_from_confusion,
)
from src.distillation.kd import PixelWiseKDLoss
from src.train.losses import SegmentationLoss
from src.train.trainer import BaselineModule, DistillationModule, create_trainer
from tests.unit.test_distillation_trainer import TinySegmentationModel, make_batch
from tests.unit.test_submit_hydra import load_hydra_config

CLASS_NAMES = ["background", "sky", "small_rock", "large_rock"]


def _confusion(rows):
    """Diagonal-heavy confusion matrix; larger off-diagonal means lower IoU."""
    confusion = torch.zeros(4, 4)
    for index, (correct, wrong) in enumerate(rows):
        confusion[index, index] = correct
        confusion[index, (index + 1) % 4] = wrong
    return confusion


def test_weight_is_error_over_mean_error():
    confusion = _confusion([(90, 10), (90, 10), (10, 90), (50, 50)])
    weights, present = class_weights_from_confusion(
        confusion, min_weight=0.01, max_weight=100.0,
    )
    intersection = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    error = 1 - intersection / union + 1e-3

    assert present.all()
    torch.testing.assert_close(weights, error / error.mean())
    assert weights[2] > weights[3] > weights[0]
    assert weights.mean().item() == pytest.approx(1.0, abs=1e-5)


def test_weights_are_clipped_and_absent_classes_keep_previous_weight():
    confusion = _confusion([(99, 1), (99, 1), (1, 99), (0, 0)])
    confusion[3] = 0
    confusion[:, 3] = 0
    weights, present = class_weights_from_confusion(
        confusion, min_weight=0.5, max_weight=2.0,
    )
    assert present.tolist() == [True, True, True, False]
    assert weights[2].item() == pytest.approx(2.0)
    assert weights[0].item() == pytest.approx(0.5)

    state = AdaptiveClassWeights(4, max_weight=2.0)
    state.weights[3] = 1.7
    updated = state.update_from_confusion(confusion)
    assert updated[3].item() == pytest.approx(1.7)
    torch.testing.assert_close(updated[:3], weights[:3])
    assert state.updates == 1


def test_each_update_replaces_previous_weights():
    state = AdaptiveClassWeights(4, min_weight=0.01, max_weight=100)
    state.update_from_confusion(_confusion([(10, 90), (90, 10), (90, 10), (50, 50)]))
    confusion = _confusion([(90, 10), (90, 10), (10, 90), (50, 50)])
    target, _ = class_weights_from_confusion(confusion, min_weight=0.01, max_weight=100)
    torch.testing.assert_close(state.update_from_confusion(confusion), target)


def test_state_round_trips_and_rejects_wrong_class_count():
    state = AdaptiveClassWeights(4)
    state.update_from_confusion(_confusion([(90, 10), (90, 10), (10, 90), (50, 50)]))
    restored = AdaptiveClassWeights(4)
    restored.load_state_dict(state.state_dict())
    torch.testing.assert_close(restored.weights, state.weights)
    assert restored.updates == 1
    with pytest.raises(ValueError, match="class count"):
        AdaptiveClassWeights(5).load_state_dict(state.state_dict())


def test_uniform_weights_match_vanilla_kd():
    torch.manual_seed(0)
    student = torch.randn(2, 4, 8, 8)
    teacher = torch.randn(2, 4, 8, 8)
    labels = torch.randint(0, 4, (2, 8, 8))
    labels[0, :2, :2] = 255

    adaptive = ClassAdaptiveKDLoss(
        class_weights=AdaptiveClassWeights(4), spatial_stride=2, temperature=2.0,
    )
    vanilla = PixelWiseKDLoss(num_classes=4, spatial_stride=2, temperature=2.0)

    result = adaptive(student, teacher, labels)
    torch.testing.assert_close(result.total, vanilla(student, teacher, labels).total)
    torch.testing.assert_close(result.components["raw_kd"], result.total)


def test_upweighted_class_dominates_the_kd_term():
    student = torch.zeros(1, 2, 2, 2, requires_grad=True)
    teacher = torch.zeros(1, 2, 2, 2)
    teacher[0, 0, 0] = 5.0  # disagreement only on the class-1 row
    labels = torch.tensor([[[1, 1], [0, 0]]])

    state = AdaptiveClassWeights(2, max_weight=10.0)
    loss = ClassAdaptiveKDLoss(class_weights=state, spatial_stride=1)
    uniform = loss(student, teacher, labels).total
    state.weights = torch.tensor([0.5, 3.0])
    focused = loss(student, teacher, labels)

    assert focused.total > uniform
    focused.total.backward()
    assert student.grad[0, :, 0].abs().sum() > 0
    assert student.grad[0, :, 1].abs().sum() == 0


def _supervised_module(weighting):
    return BaselineModule(
        TinySegmentationModel(4),
        SegmentationLoss(4),
        head_learning_rate=1e-3,
        class_names=CLASS_NAMES,
        total_steps=4,
        class_weighting=weighting,
    )


def _adaptive_module(**weighting_kwargs):
    weighting = AdaptiveClassWeights(4, **weighting_kwargs)
    return DistillationModule(
        TinySegmentationModel(4),
        SegmentationLoss(4),
        teacher=TinySegmentationModel(4),
        distillation_loss=ClassAdaptiveKDLoss(class_weights=weighting, spatial_stride=1),
        head_learning_rate=1e-3,
        class_names=CLASS_NAMES,
        total_steps=4,
        class_weighting=weighting,
    )


def _spy_criterion_weights(module):
    seen = []
    original = module._loss_and_scores

    def spy(images, labels):
        seen.append(module.criterion.class_weights.clone())
        return original(images, labels)

    module._loss_and_scores = spy
    return seen


@pytest.mark.parametrize("make_module", [
    lambda: _adaptive_module(max_weight=10.0),
    lambda: _supervised_module(AdaptiveClassWeights(4, max_weight=10.0)),
])
def test_task_loss_uses_adaptive_weights_only_during_training_step(make_module):
    module = make_module()
    module.log = lambda *args, **kwargs: None
    module.class_weighting.weights = torch.tensor([0.5, 0.5, 4.0, 1.0])
    base_weights = module.criterion.class_weights
    seen = _spy_criterion_weights(module)

    module.train()
    module.training_step(make_batch(), batch_idx=0).backward()

    torch.testing.assert_close(seen[0], torch.tensor([0.5, 0.5, 4.0, 1.0]))
    assert module.criterion.class_weights is base_weights
    assert torch.equal(module.state_dict()["criterion.class_weights"], torch.ones(4))

    module.validation_step(make_batch(), batch_idx=0)
    torch.testing.assert_close(seen[1], torch.ones(4))


def test_task_loss_weighting_can_be_disabled_for_kd():
    module = _adaptive_module(task_loss=False, max_weight=10.0)
    module.log = lambda *args, **kwargs: None
    module.class_weighting.weights = torch.tensor([0.5, 0.5, 4.0, 1.0])
    seen = _spy_criterion_weights(module)
    module.training_step(make_batch(), batch_idx=0)
    torch.testing.assert_close(seen[0], torch.ones(4))


@pytest.mark.parametrize("make_module", [
    _adaptive_module,
    lambda: _supervised_module(AdaptiveClassWeights(4)),
])
def test_fit_updates_weights_after_validation_and_checkpoint_stays_model_only(
    tmp_path, make_module,
):
    module = make_module()
    loader = DataLoader([make_batch()], batch_size=None)
    trainer = create_trainer(
        tmp_path, max_epochs=1, precision="32-true", devices=1,
        fast_dev_run=True, enable_wandb=False,
    )
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    assert module.class_weighting.updates == 1
    assert not torch.equal(module.class_weighting.weights, torch.ones(4))

    checkpoint = torch.load(
        tmp_path / "checkpoints" / "best.ckpt", map_location="cpu", weights_only=False,
    )
    assert "adaptive_class_weights" in checkpoint
    plain = BaselineModule(
        TinySegmentationModel(4), SegmentationLoss(4),
        head_learning_rate=1e-3, class_names=CLASS_NAMES, total_steps=1,
    )
    plain.load_state_dict(checkpoint["state_dict"], strict=True)

    restored = make_module()
    restored.on_load_checkpoint(checkpoint)
    torch.testing.assert_close(
        restored.class_weighting.weights, module.class_weighting.weights,
    )


def test_sanity_check_validation_does_not_update_weights():
    module = _supervised_module(AdaptiveClassWeights(4))
    module.log = lambda *args, **kwargs: None
    module._trainer = SimpleNamespace(sanity_checking=True)
    module.validation_step(make_batch(), batch_idx=0)
    module.on_validation_epoch_end()
    assert module.class_weighting.updates == 0


def test_hydra_adaptive_kd_preset_builds_shared_weights(tmp_path):
    config = load_hydra_config(
        tmp_path, "dataset=lunar", "method=adaptive",
        "teacher=benchmark_segformer_b4", "student=fast_scnn",
        "class_weighting.max_weight=2.0",
    )
    assert config.distillation.method == "adaptive"
    assert config.class_weighting.max_weight == 2.0
    assert config.class_weighting.task_loss is True

    weighting = build_class_weighting(config)
    loss = build_distillation_loss(
        config.distillation, num_classes=config.num_classes, ignore_index=255,
        class_weighting=weighting,
    )
    assert isinstance(loss, ClassAdaptiveKDLoss)
    assert loss.class_weights is weighting
    assert (weighting.min_weight, weighting.max_weight) == (0.5, 2.0)


def test_hydra_adaptive_supervised_preset_has_no_distillation(tmp_path):
    config = load_hydra_config(
        tmp_path, "dataset=lusnar", "method=adaptive_supervised",
        "teacher=none", "student=segformer_b0",
    )
    assert config.distillation is None
    assert config.class_weighting is not None
    assert build_class_weighting(config).num_classes == 5


@pytest.mark.parametrize("overrides, message", [
    (["method=vanilla", "teacher=benchmark_segformer_b4", "+class_weighting.max_weight=3.0"],
     "only supported"),
    (["method=adaptive_supervised", "teacher=none", "class_weighting.task_loss=false"],
     "task_loss"),
])
def test_invalid_class_weighting_combinations_are_rejected(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        load_hydra_config(tmp_path, "dataset=lunar", "student=fast_scnn", *overrides)


def test_lusnar_segformer_b4_teacher_preset(tmp_path):
    config = load_hydra_config(
        tmp_path, "dataset=lusnar", "method=adaptive",
        "teacher=lusnar_segformer_b4", "student=segformer_b1",
    )
    teacher = config.distillation.teacher
    assert Path(teacher.checkpoint_path).parts[-7:] == (
        "results", "lusnar", "teachers", "segformer_b4", "seed42", "checkpoints", "best.ckpt",
    )
