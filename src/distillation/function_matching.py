import math

import torch
from torch.nn import functional as F


def mixed_view(
    images: torch.Tensor,
    labels: torch.Tensor,
    *,
    min_zoom: float,
    cutmix_probability: float,
    ignore_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zoom-crop every sample, then CutMix it with the next sample in the batch."""
    # Nearest resampling and CutMix only copy existing label values, so
    # ignore_index survives without special handling.
    del ignore_index
    batch, _, height, width = images.shape
    # Parameters come from the CPU torch generator: no per-sample GPU syncs.
    zoom = torch.empty(batch).uniform_(min_zoom, 1.0).tolist()
    crop_position = torch.rand(batch, 2).tolist()
    mix = (torch.rand(batch) < cutmix_probability).tolist()
    lam = torch.rand(batch).tolist()
    center = torch.rand(batch, 2).tolist()

    zoomed_images, zoomed_labels = [], []
    for index in range(batch):
        crop_height = max(1, round(zoom[index] * height))
        crop_width = max(1, round(zoom[index] * width))
        top = int(crop_position[index][0] * (height - crop_height + 1))
        left = int(crop_position[index][1] * (width - crop_width + 1))
        rows = slice(top, top + crop_height)
        columns = slice(left, left + crop_width)
        zoomed_images.append(F.interpolate(
            images[index:index + 1, :, rows, columns],
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ))
        zoomed_labels.append(F.interpolate(
            labels[index:index + 1, None, rows, columns].float(),
            size=(height, width),
            mode="nearest-exact",
        )[:, 0].to(labels.dtype))
    images = torch.cat(zoomed_images)
    labels = torch.cat(zoomed_labels)

    # With a batch of one the source is the sample itself, so CutMix is a no-op.
    source_images = images.roll(-1, dims=0)
    source_labels = labels.roll(-1, dims=0)
    for index in range(batch):
        if not mix[index]:
            continue
        cut_ratio = math.sqrt(1.0 - lam[index])
        cut_height = int(height * cut_ratio)
        cut_width = int(width * cut_ratio)
        center_y = int(center[index][0] * height)
        center_x = int(center[index][1] * width)
        rows = slice(
            max(center_y - cut_height // 2, 0), min(center_y + cut_height // 2, height)
        )
        columns = slice(
            max(center_x - cut_width // 2, 0), min(center_x + cut_width // 2, width)
        )
        images[index, :, rows, columns] = source_images[index, :, rows, columns]
        labels[index, rows, columns] = source_labels[index, rows, columns]
    return images, labels
