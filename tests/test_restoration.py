
"""Tests for classical image restoration methods."""

import numpy as np
import pytest

from src.restoration import (
    arithmetic_mean,
    geometric_mean_numpy,
    median_numpy,
    median_library,
    maximum_numpy,
    maximum_library,
    minimum_numpy,
    minimum_library,
    midpoint_filter,
    alpha_trimmed_mean,
    gaussian_restoration,
    add_gaussian_noise,
    add_salt_pepper_noise,
    restoration_methods
)


@pytest.fixture
def image():
    rng = np.random.default_rng(42)

    return rng.integers(
        0, 256,
        size=(32, 32),
        dtype=np.uint8
    )


@pytest.fixture
def noisy_patch():
    return np.array(
        [
            [10, 20, 30],
            [40, 255, 60],
            [70, 80, 90]
        ],
        dtype=np.uint8
    )


def test_median_manual(noisy_patch):
    result = median_numpy(noisy_patch, 3)

    assert result[1, 1] == 60


@pytest.mark.parametrize("kernel_size", [3, 5, 7])
def test_median_library(image, kernel_size):
    assert np.array_equal(
        median_numpy(image, kernel_size),
        median_library(image, kernel_size)
    )


def test_maximum_manual(noisy_patch):
    result = maximum_numpy(noisy_patch, 3)

    assert result[1, 1] == 255


def test_minimum_manual(noisy_patch):
    result = minimum_numpy(noisy_patch, 3)

    assert result[1, 1] == 10


@pytest.mark.parametrize("kernel_size", [3, 5, 7])
def test_maximum_library(image, kernel_size):
    assert np.array_equal(
        maximum_numpy(image, kernel_size),
        maximum_library(image, kernel_size)
    )


@pytest.mark.parametrize("kernel_size", [3, 5, 7])
def test_minimum_library(image, kernel_size):
    assert np.array_equal(
        minimum_numpy(image, kernel_size),
        minimum_library(image, kernel_size)
    )


def test_midpoint_manual(noisy_patch):
    result = midpoint_filter(noisy_patch, 3)

    assert result[1, 1] == 132


def test_alpha_trimmed_manual(noisy_patch):
    result = alpha_trimmed_mean(
        noisy_patch,
        kernel_size=3,
        d=2
    )

    assert result[1, 1] == 56


def test_alpha_trimmed_invalid(image):
    with pytest.raises(ValueError):
        alpha_trimmed_mean(image, 3, d=3)


def test_geometric_constant():
    image = np.full(
        (5, 5),
        50,
        dtype=np.uint8
    )

    assert np.array_equal(
        geometric_mean_numpy(image),
        image
    )


def test_geometric_zero():
    image = np.full(
        (3, 3),
        50,
        dtype=np.uint8
    )

    image[1, 1] = 0

    result = geometric_mean_numpy(image)

    assert result[1, 1] == 0


def test_gaussian_reproducibility(image):
    first = add_gaussian_noise(
        image, sigma=15, seed=42
    )

    second = add_gaussian_noise(
        image, sigma=15, seed=42
    )

    assert np.array_equal(first, second)


def test_salt_pepper_reproducibility(image):
    first = add_salt_pepper_noise(
        image, amount=0.05, seed=42
    )

    second = add_salt_pepper_noise(
        image, amount=0.05, seed=42
    )

    assert np.array_equal(first, second)


def test_zero_gaussian_noise(image):
    assert np.array_equal(
        add_gaussian_noise(image, sigma=0),
        image
    )


def test_zero_impulse_noise(image):
    assert np.array_equal(
        add_salt_pepper_noise(image, amount=0),
        image
    )


def test_noise_pixel_count():
    image = np.full(
        (10, 10),
        128,
        dtype=np.uint8
    )

    noisy = add_salt_pepper_noise(
        image,
        amount=0.1,
        seed=42
    )

    assert np.count_nonzero(noisy != image) == 10


def test_restoration_outputs(image):
    methods = restoration_methods()

    assert len(methods) == 8

    for name, method in methods.items():
        result = method(image)

        assert result.shape == image.shape, name
        assert result.dtype == np.uint8, name


def test_constant_mean():
    image = np.full(
        (5, 5),
        100,
        dtype=np.uint8
    )

    assert np.array_equal(
        arithmetic_mean(image),
        image
    )


def test_constant_gaussian():
    image = np.full(
        (5, 5),
        100,
        dtype=np.uint8
    )

    assert np.array_equal(
        gaussian_restoration(image),
        image
    )
