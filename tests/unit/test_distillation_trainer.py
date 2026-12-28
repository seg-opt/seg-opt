import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.baselines import build_distillation_loss
from src.distillation.feature_kd import LinearProjector, LogitFeatureKDLoss
from src.distillation.function_matching import mixed_view
from src.distillation.kd import PixelWiseKDLoss
from src.models.segmentation import FeatureTap
from src.utils.utils import DistillationConfig, TeacherConfig
from src.train.losses import SegmentationLoss
from src.train.trainer import (
    BaselineModule,
    DistillationModule,
    create_trainer,
)


class TinySegmentationModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.projection = nn.Conv2d(3, num_classes, kernel_size=1)
        self.forward_calls = 0

    def forward(self, inputs):
        self.forward_calls += 1
        return self.projection(inputs)

    def loss_and_scores(self, inputs, labels, criterion):
        scores = self(inputs)
        return criterion(scores, labels), scores

    def encoder_parameters(self):
        return iter(())


def make_batch():
    return {
        "pixel_values": torch.randn(2, 3, 8, 8),
        "labels": torch.randint(0, 4, (2, 8, 8)),
    }


def test_canonical_distillation_trains_only_student_and_saves_student_weights():
    teacher = TinySegmentationModel(4)
    student = TinySegmentationModel(4)
    module = DistillationModule(
        student,
        SegmentationLoss(4),
        teacher=teacher,
        distillation_loss=PixelWiseKDLoss(num_classes=4, spatial_stride=1),
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        total_steps=4,
    )
    module.log = lambda *args, **kwargs: None
    module.train()
    teacher.train()

    loss = module.training_step(make_batch(), batch_idx=0)
    loss.backward()

    assert student.projection.weight.grad is not None
    assert teacher.projection.weight.grad is None
    assert not teacher.training
    assert teacher.forward_calls == 1
    assert not any(key.startswith("teacher.") for key in module.state_dict())

    baseline = BaselineModule(
        TinySegmentationModel(4),
        SegmentationLoss(4),
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        total_steps=4,
    )
    baseline.load_state_dict(module.state_dict(), strict=True)


def test_canonical_distillation_validation_does_not_call_teacher():
    teacher = TinySegmentationModel(4)
    module = DistillationModule(
        TinySegmentationModel(4),
        SegmentationLoss(4),
        teacher=teacher,
        distillation_loss=PixelWiseKDLoss(num_classes=4, spatial_stride=1),
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        total_steps=4,
    )
    module.log = lambda *args, **kwargs: None

    loss = module.validation_step(make_batch(), batch_idx=0)

    assert loss.ndim == 0
    assert teacher.forward_calls == 0


def test_distillation_lightning_checkpoint_is_evaluable_without_teacher(tmp_path):
    module = DistillationModule(
        TinySegmentationModel(4),
        SegmentationLoss(4),
        teacher=TinySegmentationModel(4),
        distillation_loss=PixelWiseKDLoss(num_classes=4, spatial_stride=1),
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        total_steps=1,
    )
    loader = DataLoader([make_batch()], batch_size=None)
    trainer = create_trainer(
        tmp_path,
        max_epochs=1,
        precision="32-true",
        devices=1,
        fast_dev_run=True,
        enable_wandb=False,
    )

    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    checkpoint = tmp_path / "checkpoints" / "best.ckpt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    assert not any(key.startswith("teacher.") for key in state)

    baseline = BaselineModule(
        TinySegmentationModel(4),
        SegmentationLoss(4),
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        total_steps=1,
    )
    baseline.load_state_dict(state, strict=True)


class TinyFeatureSegmentationModel(TinySegmentationModel):
    def __init__(self, num_classes):
        super().__init__(num_classes)
        self.logit_conversions = 0

    def distillation_feature_tap(self):
        return FeatureTap(self.projection, self.projection.out_channels, use_input=False)

    def to_distillation_logits(self, scores):
        self.logit_conversions += 1
        return scores


def logit_feature_config(**overrides):
    return DistillationConfig(
        method="logit_feature",
        teacher=TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt"),
        **{"spatial_stride": 2, "feature_spatial_stride": 2, "cap_num_heads": 2, **overrides},
    )


@pytest.mark.parametrize(
    ("logit_weight", "feature_weight", "projector"),
    [
        (1, 0.1, "linear"),
        (1, 0.1, "conv"),
        (1, 0.1, "cap"),
        (0, 0.1, "linear"),
        (1, 0, "linear"),
    ],
)
def test_logit_feature_training_and_ablation(logit_weight, feature_weight, projector):
    student = TinyFeatureSegmentationModel(4)
    teacher = TinyFeatureSegmentationModel(4)
    config = logit_feature_config(
        vanilla_weight=logit_weight,
        feature_weight=feature_weight,
        feature_projector=projector,
        feature_conv_depth=1,
    )
    distillation_loss = build_distillation_loss(
        config, num_classes=4, ignore_index=255, student=student, teacher=teacher,
        image_size=(8, 8),
    )
    module = DistillationModule(
        student, SegmentationLoss(4), teacher=teacher, distillation_loss=distillation_loss,
        head_learning_rate=1e-3, class_names=["background", "sky", "small_rock", "large_rock"],
    )
    logs = {}
    module.log = lambda name, value, **kwargs: logs.update({name: value})

    module.training_step(make_batch(), batch_idx=0).backward()

    assert student.forward_calls == teacher.forward_calls == 1
    assert student.logit_conversions == teacher.logit_conversions == bool(logit_weight)
    assert (logs["train/distillation_weighted_vanilla"].item() > 0) == bool(logit_weight)
    assert student.projection.weight.grad is not None
    assert teacher.projection.weight.grad is None
    assert not teacher.training
    if not feature_weight:
        assert isinstance(distillation_loss, PixelWiseKDLoss)
        return
    assert isinstance(distillation_loss, LogitFeatureKDLoss)
    assert logs["train/distillation_weighted_feature"].item() > 0
    projector_parameters = list(distillation_loss.projector.parameters())
    # DDP without find_unused_parameters needs a gradient for every projector parameter.
    assert all(parameter.grad is not None for parameter in projector_parameters)
    optimized = {id(p) for group in module._optimizer_groups() for p in group["params"]}
    assert all(id(parameter) in optimized for parameter in projector_parameters)
    assert not any(key.startswith("distillation_loss.") for key in module.state_dict())


def test_logit_feature_rejects_image_size_not_divisible_by_feature_stride():
    model = TinyFeatureSegmentationModel(4)
    with pytest.raises(ValueError, match="divisible by feature_spatial_stride"):
        build_distillation_loss(
            logit_feature_config(feature_spatial_stride=3),
            num_classes=4, ignore_index=255, student=model, teacher=model, image_size=(8, 8),
        )


def test_feature_cosine_loss_excludes_ignored_pixels():
    projector = LinearProjector(2, 2)
    with torch.no_grad():
        projector.weight.copy_(torch.eye(2).reshape(2, 2, 1, 1))
    loss = LogitFeatureKDLoss(
        PixelWiseKDLoss(num_classes=2, weight=0),
        projector,
        feature_weight=0.1,
        feature_spatial_stride=1,
    )
    student = torch.tensor([[[[1., 1., 1.]], [[0., 0., 0.]]]])
    teacher = torch.tensor([[[[2., 0., -1.]], [[0., 1., 0.]]]])
    labels = torch.tensor([[[0, 1, 255]]])

    result = loss(student, teacher, student, teacher, labels)

    assert result.components["raw_feature"].item() == pytest.approx(0.5)
    assert result.total.item() == pytest.approx(0.05)


class RecordingSegmentationModel(TinySegmentationModel):
    def __init__(self, num_classes):
        super().__init__(num_classes)
        self.inputs = []

    def forward(self, inputs):
        self.inputs.append(inputs)
        return super().forward(inputs)


class FailingTeacher(TinySegmentationModel):
    def forward(self, inputs):
        raise AssertionError("the labels control must not call the teacher")


class RecordingKDLoss(PixelWiseKDLoss):
    def forward(self, student_logits, teacher_logits, labels):
        self.labels = labels
        return super().forward(student_logits, teacher_logits, labels)


class RecordingCriterion(SegmentationLoss):
    def forward(self, scores, labels):
        self.labels = getattr(self, "labels", []) + [labels]
        return super().forward(scores, labels)


def function_matching_module(teacher, fm_target):
    return DistillationModule(
        RecordingSegmentationModel(4),
        RecordingCriterion(4),
        teacher=teacher,
        distillation_loss=RecordingKDLoss(num_classes=4, spatial_stride=1),
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        fm_target=fm_target,
    )


def run_function_matching_step(module):
    logs = {}
    module.log = lambda name, value, **kwargs: logs.update({name: value})
    module.train()
    batch = make_batch()
    torch.manual_seed(0)
    loss = module.training_step(batch, batch_idx=0)
    loss.backward()
    torch.manual_seed(0)
    mixed_images, mixed_labels = mixed_view(
        batch["pixel_values"], batch["labels"], min_zoom=0.5, cutmix_probability=1.0,
        ignore_index=255,
    )
    assert not torch.equal(mixed_images, batch["pixel_values"])
    assert not torch.equal(mixed_labels, batch["labels"])
    return batch, mixed_images, mixed_labels, loss, logs


def test_function_matching_teacher_sees_only_the_mixed_view():
    teacher = RecordingSegmentationModel(4)
    module = function_matching_module(teacher, "teacher")

    batch, mixed_images, mixed_labels, loss, logs = run_function_matching_step(module)

    assert torch.isfinite(loss)
    student = module.model
    assert len(student.inputs) == 2
    assert torch.equal(student.inputs[0], batch["pixel_values"])
    assert torch.equal(student.inputs[1], mixed_images)
    assert len(teacher.inputs) == 1
    assert torch.equal(teacher.inputs[0], mixed_images)
    assert torch.equal(module.distillation_loss.labels, mixed_labels)
    assert len(module.criterion.labels) == 1
    assert torch.equal(module.criterion.labels[0], batch["labels"])
    assert not teacher.training
    assert teacher.projection.weight.grad is None
    assert student.projection.weight.grad is not None
    assert logs["train/distillation_weighted_vanilla"].item() > 0
    torch.testing.assert_close(
        logs["train/loss"], logs["train/task_loss"] + logs["train/distillation_loss"]
    )


def test_function_matching_labels_control_never_calls_the_teacher():
    module = function_matching_module(FailingTeacher(4), "labels")

    batch, mixed_images, mixed_labels, loss, logs = run_function_matching_step(module)

    assert torch.isfinite(loss)
    student = module.model
    assert len(student.inputs) == 2
    assert torch.equal(student.inputs[0], batch["pixel_values"])
    assert torch.equal(student.inputs[1], mixed_images)
    assert len(module.criterion.labels) == 2
    assert torch.equal(module.criterion.labels[0], batch["labels"])
    assert torch.equal(module.criterion.labels[1], mixed_labels)
    assert student.projection.weight.grad is not None
    assert logs["train/distillation_fm_task_loss"].item() > 0
    torch.testing.assert_close(
        logs["train/loss"], logs["train/task_loss"] + logs["train/distillation_loss"]
    )


class RecordingFeatureModel(RecordingSegmentationModel, TinyFeatureSegmentationModel):
    pass


def feature_function_matching_module(method):
    student = RecordingFeatureModel(4)
    teacher = RecordingFeatureModel(4)
    config = DistillationConfig(
        method=method,
        teacher=TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt"),
        spatial_stride=1,
        feature_weight=0.1,
        feature_spatial_stride=2,
        sard_projection_channels=8,
        sard_denoiser_hidden_channels=8,
    )
    distillation_loss = build_distillation_loss(
        config, num_classes=4, ignore_index=255, student=student, teacher=teacher,
        image_size=(8, 8),
    )
    # Both feature losses take the labels as their last positional argument.
    distillation_loss.register_forward_pre_hook(
        lambda loss, args: setattr(loss, "labels", args[-1])
    )
    return DistillationModule(
        student,
        RecordingCriterion(4),
        teacher=teacher,
        distillation_loss=distillation_loss,
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        fm_target="teacher",
    )


@pytest.mark.parametrize("method", ["logit_feature", "sard"])
def test_feature_function_matching_distills_only_on_the_mixed_view(method):
    module = feature_function_matching_module(method)
    assert module.distillation_loss.requires_features

    batch, mixed_images, mixed_labels, loss, logs = run_function_matching_step(module)

    assert torch.isfinite(loss)
    student, teacher = module.model, module.teacher
    assert len(student.inputs) == 2
    assert torch.equal(student.inputs[0], batch["pixel_values"])
    assert torch.equal(student.inputs[1], mixed_images)
    assert len(teacher.inputs) == 1
    assert torch.equal(teacher.inputs[0], mixed_images)
    assert torch.equal(module.distillation_loss.labels, mixed_labels)
    # The feature pass also evaluates the criterion on the mixed view; that
    # task loss is discarded, so the logged total is clean task + distillation.
    assert len(module.criterion.labels) == 2
    assert torch.equal(module.criterion.labels[0], batch["labels"])
    assert torch.equal(module.criterion.labels[1], mixed_labels)
    torch.testing.assert_close(
        logs["train/loss"], logs["train/task_loss"] + logs["train/distillation_loss"]
    )
    assert logs["train/distillation_loss"].item() > 0
    assert student.projection.weight.grad is not None
    assert teacher.projection.weight.grad is None
    assert not teacher.training
    # A detached distillation term would leave only the clean task gradient.
    task_loss = SegmentationLoss(4)(student.projection(batch["pixel_values"]), batch["labels"])
    task_grad = torch.autograd.grad(task_loss, student.projection.weight)[0]
    assert not torch.allclose(student.projection.weight.grad, task_grad)


def task_weight_module(path, **task_weight):
    student = TinyFeatureSegmentationModel(4)
    teacher = TinyFeatureSegmentationModel(4)
    if path == "feature":
        distillation_loss = build_distillation_loss(
            logit_feature_config(feature_weight=0.1), num_classes=4, ignore_index=255,
            student=student, teacher=teacher, image_size=(8, 8),
        )
    else:
        distillation_loss = PixelWiseKDLoss(num_classes=4, spatial_stride=1)
    return DistillationModule(
        student, SegmentationLoss(4), teacher=teacher, distillation_loss=distillation_loss,
        head_learning_rate=1e-3, class_names=["background", "sky", "small_rock", "large_rock"],
        fm_target="teacher" if path == "function_matching" else None,
        **task_weight,
    )


@pytest.mark.parametrize("path", ["logit", "feature", "function_matching"])
@pytest.mark.parametrize("task_weight", [None, 0.0, 0.5])
def test_task_weight_scales_only_the_task_loss(path, task_weight):
    kwargs = {} if task_weight is None else {"task_weight": task_weight}
    module = task_weight_module(path, **kwargs)
    weight = 1.0 if task_weight is None else task_weight
    assert module.hparams.task_weight == weight
    outputs = []
    module.distillation_loss.register_forward_hook(
        lambda loss, args, output: outputs.append(output.total)
    )
    logs = {}
    module.log = lambda name, value, **kwargs: logs.update({name: value})
    module.train()

    loss = module.training_step(make_batch(), batch_idx=0)

    assert len(outputs) == 1
    weight_param = module.model.projection.weight
    distillation_grad = torch.autograd.grad(outputs[0], weight_param, retain_graph=True)[0]
    loss.backward()
    assert logs["train/task_loss"].item() > 0
    assert logs["train/distillation_loss"].item() > 0
    torch.testing.assert_close(logs["train/loss"], loss)
    torch.testing.assert_close(
        loss, weight * logs["train/task_loss"] + logs["train/distillation_loss"]
    )
    if weight == 0:
        assert torch.equal(loss, outputs[0])
        torch.testing.assert_close(weight_param.grad, distillation_grad)
    else:
        assert not torch.allclose(weight_param.grad, distillation_grad)


class RecordingEncoderModel(RecordingSegmentationModel):
    def encoder_feature_taps(self):
        tap = FeatureTap(self.projection, self.projection.out_channels, use_input=False)
        return [tap] * 4


def encoder_kd_module(fm_target):
    student = RecordingEncoderModel(4)
    teacher = RecordingEncoderModel(4)
    config = DistillationConfig(
        method="encoder_kd",
        teacher=TeacherConfig(config_path="teacher.yaml", checkpoint_path="teacher.ckpt"),
        spatial_stride=1,
        encoder_projector="linear",
    )
    distillation_loss = build_distillation_loss(
        config, num_classes=4, ignore_index=255, student=student, teacher=teacher,
        image_size=(8, 8),
    )
    distillation_loss.register_forward_pre_hook(
        lambda loss, args: setattr(loss, "inputs", args)
    )
    return DistillationModule(
        student,
        RecordingCriterion(4),
        teacher=teacher,
        distillation_loss=distillation_loss,
        head_learning_rate=1e-3,
        class_names=["background", "sky", "small_rock", "large_rock"],
        fm_target=fm_target,
    )


def check_encoder_kd_step(module, student_images, teacher_images, kd_labels, logs):
    student, teacher = module.model, module.teacher
    assert len(teacher.inputs) == 1
    assert torch.equal(teacher.inputs[0], teacher_images)
    *_, student_features, teacher_features, labels = module.distillation_loss.inputs
    assert torch.equal(labels, kd_labels)
    assert all(torch.equal(f, student.projection(student_images)) for f in student_features)
    assert all(torch.equal(f, teacher.projection(teacher_images)) for f in teacher_features)
    assert logs["train/distillation_weighted_feature"].item() > 0
    assert logs["train/distillation_weighted_vanilla"].item() > 0
    torch.testing.assert_close(
        logs["train/loss"], logs["train/task_loss"] + logs["train/distillation_loss"]
    )
    assert all(p.grad is not None for p in module.distillation_loss.parameters())
    optimized = {id(p) for group in module._optimizer_groups() for p in group["params"]}
    assert all(id(p) in optimized for p in module.distillation_loss.parameters())
    assert student.projection.weight.grad is not None
    assert teacher.projection.weight.grad is None
    assert not teacher.training
    assert not any(key.startswith("distillation_loss.") for key in module.state_dict())


def test_encoder_kd_plain_step_distills_on_the_clean_batch():
    module = encoder_kd_module(None)
    logs = {}
    module.log = lambda name, value, **kwargs: logs.update({name: value})
    module.train()
    batch = make_batch()

    module.training_step(batch, batch_idx=0).backward()

    assert len(module.model.inputs) == 1
    assert torch.equal(module.model.inputs[0], batch["pixel_values"])
    assert len(module.criterion.labels) == 1
    assert torch.equal(module.criterion.labels[0], batch["labels"])
    with torch.no_grad():
        check_encoder_kd_step(
            module, batch["pixel_values"], batch["pixel_values"], batch["labels"], logs
        )


def test_encoder_kd_function_matching_distills_only_on_the_mixed_view():
    module = encoder_kd_module("teacher")

    batch, mixed_images, mixed_labels, loss, logs = run_function_matching_step(module)

    assert torch.isfinite(loss)
    student = module.model
    assert len(student.inputs) == 2
    assert torch.equal(student.inputs[0], batch["pixel_values"])
    assert torch.equal(student.inputs[1], mixed_images)
    # The mixed-view criterion value is discarded; GT supervision is the clean batch.
    assert len(module.criterion.labels) == 2
    assert torch.equal(module.criterion.labels[0], batch["labels"])
    assert torch.equal(module.criterion.labels[1], mixed_labels)
    with torch.no_grad():
        check_encoder_kd_step(module, mixed_images, mixed_images, mixed_labels, logs)
