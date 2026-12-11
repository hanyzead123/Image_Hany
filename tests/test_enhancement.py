
"""Tests for classical spatial enhancement methods."""

import numpy as np
import pytest

from src.enhancement import (
    negative_numpy,
    negative_opencv,
    log_transform,
    gamma_numpy,
    gamma_opencv,
    contrast_stretch,
    histogram_equalization_numpy,
    histogram_equalization_opencv,
    clahe,
    mean_filter_numpy,
    mean_filter_opencv,
    gaussian_filter,
    median_filter,
    laplacian_sharpen,
    gradient_sharpen,
    illumination_correction,
    resize_for_processing
)


@pytest.fixture
def image():
    rng = np.random.default_rng(42)

    return rng.integers(
        0, 256,
        size=(32, 32),
        dtype=np.uint8
    )


def test_negative_manual():
    patch = np.array(
        [
            [0, 50, 100],
            [120, 128, 150],
            [200, 230, 255]
        ],
        dtype=np.uint8
    )

    expected = np.array(
        [
            [255, 205, 155],
            [135, 127, 105],
            [55, 25, 0]
        ],
        dtype=np.uint8
    )

    assert np.array_equal(
        negative_numpy(patch),
        expected
    )


def test_negative_library(image):
    assert np.array_equal(
        negative_numpy(image),
        negative_opencv(image)
    )


def test_log_endpoints():
    image = np.array(
        [[0, 255]],
        dtype=np.uint8
    )

    assert np.array_equal(
        log_transform(image),
        image
    )


def test_gamma_identity(image):
    assert np.array_equal(
        gamma_numpy(image, 1.0),
        image
    )


@pytest.mark.parametrize("gamma", [0.5, 1.0, 1.2, 2.0])
def test_gamma_library(image, gamma):
    assert np.array_equal(
        gamma_numpy(image, gamma),
        gamma_opencv(image, gamma)
    )


def test_gamma_manual():
    patch = np.array(
        [[0, 128, 255]],
        dtype=np.uint8
    )

    expected = np.array(
        [[0, 64, 255]],
        dtype=np.uint8
    )

    assert np.array_equal(
        gamma_numpy(patch, 2.0),
        expected
    )


def test_invalid_gamma(image):
    with pytest.raises(ValueError):
        gamma_numpy(image, 0)


def test_contrast_stretch():
    image = np.array(
        [[50, 100, 150]],
        dtype=np.uint8
    )

    result = contrast_stretch(
        image,
        0,
        100
    )

    assert result[0, 0] == 0
    assert result[0, 2] == 255


def test_constant_contrast():
    image = np.full(
        (5, 5),
        100,
        dtype=np.uint8
    )

    assert np.array_equal(
        contrast_stretch(image),
        image
    )


def test_histogram_manual():
    image = np.array(
        [
            [0, 0, 1],
            [1, 2, 2],
            [2, 3, 3]
        ],
        dtype=np.uint8
    )

    expected = np.array(
        [
            [0, 0, 73],
            [73, 182, 182],
            [182, 255, 255]
        ],
        dtype=np.uint8
    )

    assert np.array_equal(
        histogram_equalization_numpy(image),
        expected
    )


def test_histogram_library(image):
    manual = histogram_equalization_numpy(image)
    library = histogram_equalization_opencv(image)

    difference = np.abs(
        manual.astype(np.int16)
        - library.astype(np.int16)
    )

    assert difference.max() <= 1


def test_mean_manual():
    patch = np.array(
        [
            [10, 20, 30],
            [40, 50, 60],
            [70, 80, 90]
        ],
        dtype=np.uint8
    )

    result = mean_filter_numpy(patch, 3)

    assert result[1, 1] == 50


@pytest.mark.parametrize("kernel_size", [3, 5, 7])
def test_mean_library(image, kernel_size):
    manual = mean_filter_numpy(
        image,
        kernel_size
    )

    library = mean_filter_opencv(
        image,
        kernel_size
    )

    difference = np.abs(
        manual.astype(np.int16)
        - library.astype(np.int16)
    )

    assert difference.max() <= 1


def test_invalid_kernel(image):
    with pytest.raises(ValueError):
        mean_filter_numpy(image, 4)


@pytest.mark.parametrize(
    "method",
    [
        clahe,
        gaussian_filter,
        median_filter,
        laplacian_sharpen,
        gradient_sharpen,
        illumination_correction
    ]
)
def test_output_properties(image, method):
    result = method(image)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_constant_illumination():
    image = np.full(
        (32, 32),
        100,
        dtype=np.uint8
    )

    result = illumination_correction(image)

    assert np.all(result == 180)


def test_resize():
    image = np.zeros(
        (2000, 1000),
        dtype=np.uint8
    )

    result = resize_for_processing(
        image,
        1024
    )

    assert result.shape == (1024, 512)


def test_no_upscaling(image):
    result = resize_for_processing(
        image,
        1024
    )

    assert np.array_equal(result, image)
