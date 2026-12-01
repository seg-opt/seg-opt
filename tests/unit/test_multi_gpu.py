import threading
import time

import pytest
from lightning.pytorch.strategies import DDPStrategy

from scripts.evaluate import wait_for_artifact_directory
from scripts.train import _resolve_devices
from src.data.dataloaders import DistributedEpochSampler, make_dataloaders
from src.train.trainer import create_trainer
from src.utils.utils import TrainingConfig, write_resolved_config
from tests.unit.test_submit_hydra import load_hydra_config


def _training(**overrides):
    values = dict(output_dir="out", batch_size=8, accumulate_grad_batches=2, learning_rate=1e-4)
    values.update(overrides)
    return TrainingConfig(**values)


def test_effective_batch_counts_devices():
    assert _training().devices == 1
    assert _training(batch_size=4, accumulate_grad_batches=1, devices=4).devices == 4
    with pytest.raises(ValueError, match="effective batch size"):
        _training(devices=2)
    for devices in (0, 9, True):
        with pytest.raises(ValueError, match="devices"):
            _training(batch_size=16, accumulate_grad_batches=1, devices=devices)


def test_sampler_shards_cover_dataset_once_per_epoch(monkeypatch):
    sampler = DistributedEpochSampler(10, seed=7)
    shards = []
    for rank in range(3):
        monkeypatch.setattr(DistributedEpochSampler, "_world", staticmethod(lambda r=rank: (3, r)))
        assert len(sampler) == 4
        shards.append(list(sampler))
    combined = [index for shard in shards for index in shard]
    assert len(combined) == 12 and set(combined) == set(range(10))
    # Ten items over three ranks: two are repeated so every rank gets four.
    assert len(combined) - len(set(combined)) == 2

    first = shards[0]
    sampler.set_epoch(1)
    monkeypatch.setattr(DistributedEpochSampler, "_world", staticmethod(lambda: (3, 0)))
    assert list(sampler) != first


def test_single_process_sampler_is_a_permutation():
    sampler = DistributedEpochSampler(6, seed=1)
    assert sorted(sampler) == list(range(6)) and len(sampler) == 6


def test_only_training_loader_is_sharded():
    train, val, test = make_dataloaders(list(range(10)), list(range(5)), list(range(5)),
                                        batch_size=2, num_workers=0, devices=2)
    assert isinstance(train.sampler, DistributedEpochSampler)
    assert not isinstance(val.sampler, DistributedEpochSampler)
    assert not isinstance(test.sampler, DistributedEpochSampler)
    single, _, _ = make_dataloaders(list(range(10)), [0], [0], batch_size=2, num_workers=0)
    assert not isinstance(single.sampler, DistributedEpochSampler)


def test_trainer_uses_ddp_and_sync_batchnorm_for_several_devices(tmp_path):
    trainer = create_trainer(tmp_path, 1, precision="32-true", devices=2,
                             enable_wandb=False, fast_dev_run=True)
    assert isinstance(trainer.strategy, DDPStrategy)
    assert trainer._accelerator_connector._layer_sync is not None  # SyncBatchNorm
    assert trainer._accelerator_connector.use_distributed_sampler is False

    single = create_trainer(tmp_path / "one", 1, precision="32-true", devices=1,
                            enable_wandb=False, fast_dev_run=True)
    assert not isinstance(single.strategy, DDPStrategy)
    assert single._accelerator_connector._layer_sync is None
    assert single._accelerator_connector.use_distributed_sampler is True


def test_cli_devices_must_match_config():
    assert _resolve_devices(None, 2) == 2
    assert _resolve_devices("auto", 2) == 2
    assert _resolve_devices("2", 2) == 2
    with pytest.raises(ValueError, match="does not match"):
        _resolve_devices("1", 2)


def test_non_zero_ranks_wait_for_rank_zero_config(tmp_path):
    config = load_hydra_config(tmp_path, "dataset=lunar", "method=supervised",
                               "teacher=none", "student=fast_scnn")
    output = tmp_path / "run"
    output.mkdir()

    def write_later():
        time.sleep(0.3)
        write_resolved_config(config, output / "config.yaml")

    writer = threading.Thread(target=write_later)
    writer.start()
    loaded = wait_for_artifact_directory(output, timeout_seconds=10, poll_seconds=0.05)
    writer.join()
    assert loaded == config

    with pytest.raises(TimeoutError):
        wait_for_artifact_directory(tmp_path / "missing", timeout_seconds=0.1, poll_seconds=0.05)
