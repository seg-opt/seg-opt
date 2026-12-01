import math
from collections.abc import Iterator

import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler


DEFAULT_NUM_WORKERS = 2


class DistributedEpochSampler(Sampler[int]):
    """Shuffle a dataset each epoch and give every process its own shard.

    Like ``torch.utils.data.DistributedSampler``, but the process group is read
    when the sampler is used rather than when it is built, because the data
    loaders exist before Lightning starts the distributed processes.  All ranks
    draw the same permutation from ``seed + epoch``; the last few indices are
    repeated so every rank gets the same number of samples.
    """

    def __init__(self, dataset_size: int, seed: int) -> None:
        if dataset_size <= 0:
            raise ValueError("dataset_size must be positive")
        self.dataset_size = dataset_size
        self.seed = seed
        self.epoch = 0

    @staticmethod
    def _world() -> tuple[int, int]:
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size(), dist.get_rank()
        return 1, 0

    def __len__(self) -> int:
        world_size, _ = self._world()
        return math.ceil(self.dataset_size / world_size)

    def __iter__(self) -> Iterator[int]:
        world_size, rank = self._world()
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.dataset_size, generator=generator).tolist()
        total = math.ceil(self.dataset_size / world_size) * world_size
        while len(order) < total:
            order += order[: total - len(order)]
        return iter(order[rank:total:world_size])

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = DEFAULT_NUM_WORKERS,
    drop_last: bool = False,
    seed: int | None = None,
    distributed: bool = False,
) -> DataLoader:
    """Build a loader; ``distributed`` shards a shuffled dataset across processes."""
    generator = None
    sampler = None
    if distributed:
        if not shuffle or seed is None:
            raise ValueError("distributed loading is only used for the shuffled training set")
        sampler = DistributedEpochSampler(len(dataset), seed)
        shuffle = False
    elif seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
        prefetch_factor= 4 if num_workers > 0 else None,
        generator=generator,
    )


def make_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int,
    num_workers: int = DEFAULT_NUM_WORKERS,
    seed: int = 42,
    devices: int = 1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test loaders.

    With ``devices > 1`` only the training set is split between processes.
    Every process evaluates the full validation and test sets, so the
    all-reduced confusion matrices give exactly the single-GPU metrics.
    """
    return tuple(
        make_dataloader(
            dataset,
            batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            seed=seed if shuffle else None,
            distributed=shuffle and devices > 1,
        )
        for dataset, shuffle in (
            (train_dataset, True), (val_dataset, False), (test_dataset, False)
        )
    )


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {name: tensor.to(device, non_blocking=True) for name, tensor in batch.items()}
