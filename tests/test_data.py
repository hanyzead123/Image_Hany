
import numpy as np
import pandas as pd
import cv2

from src.data import (
    gaussian_noise,
    salt_pepper_noise,
    split_dataset,
    create_manifest,
    load_mask
)


def test_gaussian_reproducibility():
    image = np.full((50, 50), 128, dtype=np.uint8)

    first = gaussian_noise(image, 15, 42)
    second = gaussian_noise(image, 15, 42)

    assert np.array_equal(first, second)
    assert first.dtype == np.uint8


def test_salt_pepper_reproducibility():
    image = np.full((50, 50), 128, dtype=np.uint8)

    first = salt_pepper_noise(image, 0.05, 42)
    second = salt_pepper_noise(image, 0.05, 42)

    assert np.array_equal(first, second)


def test_dataset_split():
    manifest = pd.DataFrame({
        "image_id": range(100)
    })

    development, test = split_dataset(manifest, 0.7, 42)

    assert len(development) == 70
    assert len(test) == 30

    assert not (
        set(development["image_id"])
        & set(test["image_id"])
    )


def test_split_reproducibility():
    manifest = pd.DataFrame({
        "image_id": range(100)
    })

    first, _ = split_dataset(manifest, 0.7, 42)
    second, _ = split_dataset(manifest, 0.7, 42)

    assert first.equals(second)


def test_manifest(tmp_path):
    images = tmp_path / "images"
    masks = tmp_path / "masks"

    images.mkdir()
    masks.mkdir()

    image = np.full((10, 10), 128, dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=np.uint8)

    cv2.imwrite(str(images / "sample.jpg"), image)
    cv2.imwrite(str(masks / "sample_mask.png"), mask)

    manifest = create_manifest(images, masks)

    assert len(manifest) == 1


def test_binary_mask(tmp_path):
    mask = np.array([
        [0, 255],
        [255, 0]
    ], dtype=np.uint8)

    path = tmp_path / "mask.png"

    cv2.imwrite(str(path), mask)

    result = load_mask(path)

    assert np.array_equal(
        result,
        np.array([[0, 1], [1, 0]])
    )
