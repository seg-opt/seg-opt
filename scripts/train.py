import argparse
import os
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from lightning.pytorch.loggers import WandbLogger

from scripts.evaluate import (
    PRECISION,
    evaluate_checkpoint,
    prepare_artifact_directory,
    wait_for_artifact_directory,
)
from src.baselines import _teacher_model_state, build_baseline
from src.models.dinov3_mask2former import DINOv3Mask2FormerSegmenter
from src.train.trainer import create_trainer
from src.utils.artifacts import sha256_file
from src.utils.logging import configure_logging
from src.utils.utils import BaselineConfig, load_config, resolved_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train one canonical supervised segmentation baseline"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--devices",
        help="number of GPUs; defaults to training.devices and must match it when given",
    )
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="run one batch per stage while retaining and restoring best.ckpt",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="initialize DINOv3 Mask2Former weights for a new label set",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="stop after this many optimizer steps; useful for short profiling runs",
    )
    parser.add_argument("--offline", action="store_true", help="disable W&B")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def _output_directory(args: argparse.Namespace, model_name: str, configured: str) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    if not args.fast_dev_run:
        return Path(configured)
    run_id = os.getenv("SLURM_JOB_ID", f"local-{os.getpid()}")
    restart = int(os.getenv("SLURM_RESTART_COUNT", "0"))
    if restart:
        run_id = f"{run_id}-retry{restart}"
    return Path("results") / "smoke" / run_id / model_name


def _checkpoint_callback(trainer: L.Trainer) -> ModelCheckpoint:
    callbacks = [
        callback
        for callback in trainer.callbacks
        if isinstance(callback, ModelCheckpoint) and callback.monitor == "val/miou"
    ]
    if len(callbacks) != 1:
        raise RuntimeError("canonical trainer must contain exactly one best-mIoU checkpoint callback")
    return callbacks[0]


def _log_best_checkpoint(trainer: L.Trainer, checkpoint_path: Path, *, run_kind: str) -> None:
    if run_kind != "full" or not trainer.is_global_zero:
        return
    logger = trainer.logger
    if not isinstance(logger, WandbLogger):
        return
    run = logger.experiment
    if run.offline or run.disabled:
        return

    import wandb

    artifact = wandb.Artifact(name=f"checkpoints-{run.id}", type="model")
    artifact.add_file(str(checkpoint_path), name="best.ckpt", policy="immutable", skip_cache=True)
    run.log_artifact(artifact)


def _wandb_run_name(run_config: dict) -> str:
    teacher = run_config["teacher"] or "none"
    student = run_config["student"]
    seed = run_config["seed"]
    return f"teacher-{teacher}-student-{student}-seed{seed}"


def _method_name(config: BaselineConfig) -> str:
    """Name the training method for W&B grouping, including class-weighting variants."""
    distillation = config.distillation
    weighting = getattr(config, "class_weighting", None)
    if distillation is not None:
        if distillation.method == "adaptive" and weighting is not None and weighting.teacher_gap:
            return f"adaptive_gap{weighting.teacher_gap:g}"
        return distillation.method
    if weighting is None:
        return "supervised"
    return {
        "error": "adaptive_supervised",
        "fixed": "fixed_weights",
        "inverse_frequency": "inverse_frequency",
    }[weighting.mode]


def _wandb_run_config(config: BaselineConfig, run_kind: str) -> dict:
    distillation = config.distillation
    teacher = load_config(distillation.teacher.config_path).model.name if distillation else None
    return {
        "dataset": config.data.dataset,
        "method": _method_name(config),
        "student": config.model.name,
        "teacher": teacher,
        "seed": config.training.seed,
        "run_kind": run_kind,
    }


def _initialize_transfer_weights(
    model: DINOv3Mask2FormerSegmenter, checkpoint_path: Path
) -> None:
    state = _teacher_model_state(checkpoint_path)
    target_state = model.state_dict()
    for key in (
        "model.class_predictor.weight",
        "model.class_predictor.bias",
        "model.criterion.empty_weight",
    ):
        if key not in state:
            raise ValueError(f"initialization checkpoint is missing {key}")
        state[key] = target_state[key]
    model.load_state_dict(state, strict=True)


def _resolve_devices(requested: str | None, configured: int) -> int:
    """Use the configured GPU count; a command-line value must agree with it."""
    if requested is None or requested == "auto":
        return configured
    try:
        devices = int(requested)
    except ValueError:
        raise ValueError(f"--devices must be an integer, got {requested!r}") from None
    if devices != configured:
        raise ValueError(
            f"--devices {devices} does not match training.devices={configured}; "
            "set the GPU count in the config"
        )
    return devices


def main() -> None:
    args = parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("--max-steps must be positive")
    config = load_config(args.config)
    if args.init_checkpoint is not None and (
        config.model.name != "dinov3_vitl16_mask2former" or config.distillation is not None
    ):
        raise ValueError("--init-checkpoint requires supervised DINOv3 Mask2Former")
    output_dir = _output_directory(
        args,
        config.model.name,
        config.training.output_dir,
    )
    devices = _resolve_devices(args.devices, config.training.devices)
    # With several GPUs every process runs this script.  Only rank 0 creates
    # the artifact directory; the others wait for it and log to their own file.
    rank = rank_zero_only.rank
    if rank == 0:
        config = prepare_artifact_directory(config, output_dir)
    else:
        config = wait_for_artifact_directory(output_dir)
    log = configure_logging(
        output_dir, args.verbose, filename="train.log" if rank == 0 else f"train.rank{rank}.log",
    )
    L.seed_everything(config.training.seed, workers=True)

    log.info("Loading canonical baseline %s", config.model.name)
    components = build_baseline(config)
    if args.init_checkpoint is not None:
        checkpoint_path = args.init_checkpoint.resolve(strict=True)
        _initialize_transfer_weights(components.model, checkpoint_path)
        log.info(
            "Initialized transfer weights from %s (sha256=%s)",
            checkpoint_path,
            sha256_file(checkpoint_path),
        )
    log.info(
        "Dataset sizes: train=%d validation=%d test=%d; split=%s",
        len(components.train_dataset),
        len(components.validation_dataset),
        len(components.test_dataset),
        components.split_manifest.sha256,
    )
    run_kind = "smoke" if args.fast_dev_run else "full"
    wandb_config = _wandb_run_config(config, run_kind)
    trainer = create_trainer(
        output_dir=output_dir,
        max_epochs=config.training.epochs,
        precision=PRECISION[config.training.precision],
        devices=devices,
        accumulate_grad_batches=config.training.accumulate_grad_batches,
        log_every_n_steps=config.training.logging_steps,
        max_steps=args.max_steps,
        enable_nvtx_ranges=os.getenv("SEG_OPT_NVTX_RANGES") == "1",
        fast_dev_run=args.fast_dev_run,
        enable_wandb=not args.offline,
        wandb_run_name=_wandb_run_name(wandb_config),
        wandb_config=wandb_config,
    )
    if trainer.logger is not None:
        trainer.logger.log_hyperparams({**resolved_config(config), **wandb_config})

    log.info("Starting %s run", "smoke" if args.fast_dev_run else "full")
    trainer.fit(
        components.module,
        train_dataloaders=components.train_loader,
        val_dataloaders=components.validation_loader,
    )
    checkpoint_path = Path(_checkpoint_callback(trainer).best_model_path)
    if not checkpoint_path.is_file():
        raise RuntimeError("training completed without checkpoints/best.ckpt")
    _log_best_checkpoint(trainer, checkpoint_path, run_kind=run_kind)

    artifact = evaluate_checkpoint(
        config,
        components,
        checkpoint_path,
        output_dir,
        devices=devices,
        run_kind=run_kind,
        mask_variant=config.data.mask_variant,
        trainer=trainer,
        include_validation_samples=True,
    )
    log.info(
        "Run complete: val mIoU=%.4f, test mIoU=%.4f, artifacts=%s",
        artifact["validation"]["miou"],
        artifact["test"]["miou"],
        output_dir.resolve(),
    )


if __name__ == "__main__":
    main()
