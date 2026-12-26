import pytest
import torch

from src.distillation.function_matching import mixed_view


def coordinate_batch(batch=4, height=32, width=32):
    rows = torch.arange(height).view(1, height, 1).expand(batch, height, width)
    columns = torch.arange(width).view(1, 1, width).expand(batch, height, width)
    samples = torch.arange(batch).view(batch, 1, 1).expand(batch, height, width)
    images = torch.stack([rows, columns, samples], dim=1).float()
    labels = (samples * height + rows) * width + columns
    return images, labels


def test_mixed_view_preserves_shapes_dtypes_and_device():
    images, labels = coordinate_batch()
    mixed_images, mixed_labels = mixed_view(
        images, labels, min_zoom=0.5, cutmix_probability=1.0, ignore_index=255
    )
    assert mixed_images.shape == images.shape
    assert mixed_labels.shape == labels.shape
    assert mixed_images.dtype == images.dtype
    assert mixed_labels.dtype == labels.dtype
    assert mixed_images.device == images.device


@pytest.mark.parametrize("seed", range(5))
def test_images_and_labels_stay_geometrically_consistent(seed):
    images, labels = coordinate_batch()
    height, width = labels.shape[-2:]
    torch.manual_seed(seed)
    mixed_images, mixed_labels = mixed_view(
        images, labels, min_zoom=0.5, cutmix_probability=1.0, ignore_index=-1
    )
    sample, position = mixed_labels.div(height * width, rounding_mode="floor"), mixed_labels % (height * width)
    rows, columns = position.div(width, rounding_mode="floor"), position % width

    # The image encodes linear coordinate ramps, so bilinear resampling yields
    # the exact sampling centre; each label must be the source pixel nearest it.
    assert torch.equal(sample.float(), mixed_images[:, 2])
    assert torch.equal(rows.float(), torch.floor(mixed_images[:, 0] + 0.5))
    assert torch.equal(columns.float(), torch.floor(mixed_images[:, 1] + 0.5))
    assert (sample != torch.arange(4).view(4, 1, 1)).any()


def test_ignore_index_is_preserved_and_never_invented():
    labels = torch.full((4, 32, 32), 255)
    labels[:, 8:24, 8:24] = 1
    images = torch.randn(4, 3, 32, 32)
    torch.manual_seed(0)
    _, mixed_labels = mixed_view(
        images, labels, min_zoom=0.5, cutmix_probability=1.0, ignore_index=255
    )
    assert set(mixed_labels.unique().tolist()) == {1, 255}


def test_without_zoom_or_cutmix_the_input_is_unchanged():
    images, labels = coordinate_batch()
    mixed_images, mixed_labels = mixed_view(
        images, labels, min_zoom=1.0, cutmix_probability=0.0, ignore_index=255
    )
    assert torch.equal(mixed_images, images)
    assert torch.equal(mixed_labels, labels)


def test_cutmix_is_a_no_op_for_a_single_sample():
    images, labels = coordinate_batch(batch=1)
    torch.manual_seed(0)
    mixed = mixed_view(images, labels, min_zoom=0.5, cutmix_probability=1.0, ignore_index=255)
    torch.manual_seed(0)
    zoomed = mixed_view(images, labels, min_zoom=0.5, cutmix_probability=0.0, ignore_index=255)
    assert torch.equal(mixed[0], zoomed[0])
    assert torch.equal(mixed[1], zoomed[1])


def test_mixed_view_is_reproducible_under_a_fixed_seed():
    images, labels = coordinate_batch()
    torch.manual_seed(3)
    first = mixed_view(images, labels, min_zoom=0.5, cutmix_probability=0.5, ignore_index=255)
    torch.manual_seed(3)
    second = mixed_view(images, labels, min_zoom=0.5, cutmix_probability=0.5, ignore_index=255)
    assert torch.equal(first[0], second[0])
    assert torch.equal(first[1], second[1])
