
import numpy as np
import pytest

from src.metrics import (
    mse,
    psnr,
    iou,
    dice,
    precision,
    recall,
    crack_percentage,
    area_error,
    absolute_count_error
)


def test_mse():
    original = np.array([
        [10, 20],
        [30, 40]
    ], dtype=np.uint8)

    processed = np.array([
        [10, 25],
        [25, 40]
    ], dtype=np.uint8)

    assert mse(original, processed) == 12.5


def test_psnr():
    original = np.zeros((2, 2), dtype=np.uint8)
    processed = np.full((2, 2), 10, dtype=np.uint8)

    expected = 10 * np.log10(255 ** 2 / 100)

    assert psnr(original, processed) == pytest.approx(expected)


def test_identical_images():
    image = np.ones((3, 3), dtype=np.uint8)

    assert mse(image, image) == 0
    assert np.isinf(psnr(image, image))


def example_masks():
    prediction = np.array([
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 0]
    ])

    ground_truth = np.array([
        [1, 0, 0],
        [0, 1, 1],
        [0, 0, 0]
    ])

    return prediction, ground_truth


def test_iou():
    prediction, ground_truth = example_masks()

    assert iou(prediction, ground_truth) == 0.5


def test_dice():
    prediction, ground_truth = example_masks()

    assert dice(prediction, ground_truth) == pytest.approx(2 / 3)


def test_precision():
    prediction, ground_truth = example_masks()

    assert precision(
        prediction, ground_truth
    ) == pytest.approx(2 / 3)


def test_recall():
    prediction, ground_truth = example_masks()

    assert recall(
        prediction, ground_truth
    ) == pytest.approx(2 / 3)


def test_empty_masks():
    mask = np.zeros((3, 3))

    assert iou(mask, mask) == 1.0


def test_crack_percentage():
    mask = np.array([
        [1, 0],
        [1, 0]
    ])

    assert crack_percentage(mask) == 50.0


def test_area_error():
    prediction = np.array([[1, 1], [0, 0]])
    ground_truth = np.array([[1, 0], [0, 0]])

    assert area_error(prediction, ground_truth) == 25.0


def test_count_error():
    assert absolute_count_error(8, 10) == 2


def test_shape_mismatch():
    with pytest.raises(ValueError):
        iou(np.zeros((2, 2)), np.zeros((3, 3)))
