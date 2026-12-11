
"""Classical image restoration and noise removal methods."""

import cv2
import numpy as np
from scipy import ndimage
from numpy.lib.stride_tricks import sliding_window_view

from src.enhancement import (
    validate_image,
    validate_kernel,
    to_uint8,
    mean_filter_numpy,
    mean_filter_opencv,
    gaussian_filter,
    median_filter
)


def get_windows(image, kernel_size):
    """Return reflected sliding neighborhoods."""
    validate_image(image)
    validate_kernel(kernel_size)

    p = kernel_size // 2

    padded = np.pad(
        image,
        p,
        mode="reflect"
    )

    return sliding_window_view(
        padded,
        (kernel_size, kernel_size)
    )


def arithmetic_mean(image, kernel_size=3):
    """Arithmetic mean restoration."""
    return mean_filter_opencv(image, kernel_size)


def geometric_mean_numpy(image, kernel_size=3):
    """Calculate geometric neighborhood means."""
    windows = get_windows(image, kernel_size)

    values = windows.astype(np.float64)

    has_zero = np.any(
        values == 0,
        axis=(-2, -1)
    )

    safe_values = np.maximum(values, 1.0)

    result = np.exp(
        np.mean(
            np.log(safe_values),
            axis=(-2, -1)
        )
    )

    result[has_zero] = 0

    return to_uint8(result)


def median_numpy(image, kernel_size=3):
    """Calculate neighborhood medians using NumPy."""
    windows = get_windows(image, kernel_size)

    result = np.median(
        windows,
        axis=(-2, -1)
    )

    return to_uint8(result)


def median_library(image, kernel_size=3):
    """Library median reference with reflected boundaries."""
    return median_filter(image, kernel_size)


def maximum_numpy(image, kernel_size=3):
    """Select the maximum neighborhood intensity."""
    windows = get_windows(image, kernel_size)

    return windows.max(
        axis=(-2, -1)
    ).astype(np.uint8)


def maximum_library(image, kernel_size=3):
    """SciPy maximum filter reference."""
    validate_image(image)
    validate_kernel(kernel_size)

    return ndimage.maximum_filter(
        image,
        size=kernel_size,
        mode="mirror"
    )


def minimum_numpy(image, kernel_size=3):
    """Select the minimum neighborhood intensity."""
    windows = get_windows(image, kernel_size)

    return windows.min(
        axis=(-2, -1)
    ).astype(np.uint8)


def minimum_library(image, kernel_size=3):
    """SciPy minimum filter reference."""
    validate_image(image)
    validate_kernel(kernel_size)

    return ndimage.minimum_filter(
        image,
        size=kernel_size,
        mode="mirror"
    )


def midpoint_filter(image, kernel_size=3):
    """Calculate the average of neighborhood extremes."""
    minimum = minimum_library(
        image,
        kernel_size
    ).astype(np.float64)

    maximum = maximum_library(
        image,
        kernel_size
    ).astype(np.float64)

    return to_uint8(
        (minimum + maximum) / 2.0
    )


def alpha_trimmed_mean(image, kernel_size=3, d=2):
    """Remove d extreme samples before calculating the mean."""
    validate_image(image)
    validate_kernel(kernel_size)

    count = kernel_size * kernel_size

    if not isinstance(d, (int, np.integer)):
        raise ValueError("Trim parameter must be an integer.")

    if d < 0 or d >= count or d % 2 != 0:
        raise ValueError("Trim parameter must be valid and even.")

    windows = get_windows(
        image,
        kernel_size
    )

    flattened = windows.reshape(
        image.shape[0],
        image.shape[1],
        count
    )

    ordered = np.sort(
        flattened,
        axis=-1
    )

    trim = d // 2

    if trim > 0:
        ordered = ordered[..., trim:count - trim]

    result = ordered.mean(axis=-1)

    return to_uint8(result)


def gaussian_restoration(
    image,
    kernel_size=3,
    sigma=1.0
):
    """Gaussian weighted noise restoration."""
    return gaussian_filter(
        image,
        kernel_size,
        sigma
    )


def add_gaussian_noise(image, sigma=15, seed=42):
    """Generate reproducible additive Gaussian noise."""
    validate_image(image)

    if sigma < 0:
        raise ValueError("Sigma cannot be negative.")

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        0,
        sigma,
        image.shape
    )

    result = image.astype(np.float64) + noise

    return to_uint8(result)


def add_salt_pepper_noise(
    image,
    amount=0.03,
    seed=42
):
    """Generate reproducible salt-and-pepper corruption."""
    validate_image(image)

    if not 0 <= amount <= 1:
        raise ValueError("Noise amount must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    result = image.copy()
    flat = result.ravel()

    count = int(round(image.size * amount))

    indices = rng.choice(
        image.size,
        size=count,
        replace=False
    )

    half = count // 2

    flat[indices[:half]] = 0
    flat[indices[half:]] = 255

    return result


def restoration_methods(
    kernel_size=3,
    sigma=1.0,
    alpha_trim=2
):
    """Return the restoration methods for controlled experiments."""
    return {
        "arithmetic_mean": lambda image: arithmetic_mean(
            image, kernel_size
        ),
        "geometric_mean": lambda image: geometric_mean_numpy(
            image, kernel_size
        ),
        "median": lambda image: median_library(
            image, kernel_size
        ),
        "maximum": lambda image: maximum_library(
            image, kernel_size
        ),
        "minimum": lambda image: minimum_library(
            image, kernel_size
        ),
        "midpoint": lambda image: midpoint_filter(
            image, kernel_size
        ),
        "alpha_trimmed": lambda image: alpha_trimmed_mean(
            image, kernel_size, alpha_trim
        ),
        "gaussian": lambda image: gaussian_restoration(
            image, kernel_size, sigma
        )
    }
