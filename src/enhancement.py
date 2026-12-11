
"""Classical spatial image enhancement methods."""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


BORDER = cv2.BORDER_REFLECT_101


def validate_image(image):
    """Require a nonempty 8-bit grayscale image."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")

    if image.ndim != 2 or image.size == 0:
        raise ValueError("Expected a nonempty grayscale image.")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image.")

    return image


def validate_kernel(kernel_size):
    """Require a positive odd kernel size."""
    if not isinstance(kernel_size, (int, np.integer)):
        raise ValueError("Kernel size must be an integer.")

    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd.")


def to_uint8(image):
    """Round and clip values to the valid intensity range."""
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def negative_numpy(image):
    """Compute the negative transformation using NumPy."""
    validate_image(image)
    return 255 - image


def negative_opencv(image):
    """OpenCV reference implementation."""
    validate_image(image)
    return cv2.bitwise_not(image)


def log_transform(image):
    """Expand lower intensity values using a logarithm."""
    validate_image(image)

    c = 255.0 / np.log1p(255.0)
    result = c * np.log1p(image.astype(np.float64))

    return to_uint8(result)


def gamma_numpy(image, gamma=1.2):
    """Apply power-law intensity transformation."""
    validate_image(image)

    if gamma <= 0:
        raise ValueError("Gamma must be positive.")

    normalized = image.astype(np.float64) / 255.0
    result = 255.0 * np.power(normalized, gamma)

    return to_uint8(result)


def gamma_opencv(image, gamma=1.2):
    """Apply gamma correction using an OpenCV lookup table."""
    validate_image(image)

    if gamma <= 0:
        raise ValueError("Gamma must be positive.")

    values = np.arange(256, dtype=np.float64) / 255.0
    lut = to_uint8(255.0 * np.power(values, gamma))

    return cv2.LUT(image, lut)


def contrast_stretch(image, low=2, high=98):
    """Stretch the selected percentile intensity range."""
    validate_image(image)

    if not 0 <= low < high <= 100:
        raise ValueError("Invalid contrast percentiles.")

    lower, upper = np.percentile(image, [low, high])

    if upper <= lower:
        return image.copy()

    result = (
        (image.astype(np.float64) - lower)
        * 255.0
        / (upper - lower)
    )

    return to_uint8(result)


def histogram_equalization_numpy(image):
    """Perform histogram equalization using a cumulative histogram."""
    validate_image(image)

    histogram = np.bincount(
        image.ravel(),
        minlength=256
    )

    cdf = histogram.cumsum()
    nonzero = cdf[histogram > 0]

    cdf_min = nonzero[0]
    denominator = image.size - cdf_min

    if denominator == 0:
        return image.copy()

    lut = to_uint8(
        (cdf - cdf_min) * 255.0 / denominator
    )

    return lut[image]


def histogram_equalization_opencv(image):
    """OpenCV histogram equalization reference."""
    validate_image(image)
    return cv2.equalizeHist(image)


def clahe(image, clip_limit=2.0, grid_size=8):
    """Apply contrast-limited adaptive histogram equalization."""
    validate_image(image)

    if clip_limit <= 0 or grid_size < 1:
        raise ValueError("Invalid CLAHE parameters.")

    operator = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(grid_size, grid_size)
    )

    return operator.apply(image)


def mean_filter_numpy(image, kernel_size=3):
    """Compute arithmetic neighborhood means using NumPy."""
    validate_image(image)
    validate_kernel(kernel_size)

    padding = kernel_size // 2

    padded = np.pad(
        image,
        padding,
        mode="reflect"
    )

    windows = sliding_window_view(
        padded,
        (kernel_size, kernel_size)
    )

    result = windows.mean(axis=(-2, -1))

    return to_uint8(result)


def mean_filter_opencv(image, kernel_size=3):
    """OpenCV mean filter reference."""
    validate_image(image)
    validate_kernel(kernel_size)

    return cv2.blur(
        image,
        (kernel_size, kernel_size),
        borderType=BORDER
    )


def gaussian_filter(image, kernel_size=3, sigma=1.0):
    """Apply Gaussian weighted smoothing."""
    validate_image(image)
    validate_kernel(kernel_size)

    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=BORDER
    )


def median_filter(image, kernel_size=3):
    """Apply median filtering with explicit reflection padding."""
    validate_image(image)
    validate_kernel(kernel_size)

    if kernel_size == 1:
        return image.copy()

    p = kernel_size // 2

    padded = cv2.copyMakeBorder(
        image,
        p, p, p, p,
        BORDER
    )

    filtered = cv2.medianBlur(
        padded,
        kernel_size
    )

    return filtered[p:-p, p:-p]


def laplacian_sharpen(image, amount=0.5):
    """Sharpen using the second spatial derivative."""
    validate_image(image)

    source = image.astype(np.float32)

    laplacian = cv2.Laplacian(
        source,
        cv2.CV_32F,
        ksize=1,
        borderType=BORDER
    )

    result = source - amount * laplacian

    return to_uint8(result)


def gradient_sharpen(image, amount=0.25):
    """Enhance details using Sobel gradient magnitude."""
    validate_image(image)

    source = image.astype(np.float32)

    gx = cv2.Sobel(
        source,
        cv2.CV_32F,
        1, 0,
        ksize=3,
        borderType=BORDER
    )

    gy = cv2.Sobel(
        source,
        cv2.CV_32F,
        0, 1,
        ksize=3,
        borderType=BORDER
    )

    magnitude = np.hypot(gx, gy)

    result = source + amount * magnitude

    return to_uint8(result)


def illumination_correction(image, sigma=25.0):
    """Subtract a smooth background estimate."""
    validate_image(image)

    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    source = image.astype(np.float32)

    background = cv2.GaussianBlur(
        source,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=BORDER
    )

    corrected = source - background + 180.0

    return to_uint8(corrected)


def resize_for_processing(image, max_dimension=1024):
    """Resize while preserving the original aspect ratio."""
    validate_image(image)

    if max_dimension < 1:
        raise ValueError("Maximum dimension must be positive.")

    height, width = image.shape

    scale = min(
        1.0,
        max_dimension / max(height, width)
    )

    if scale == 1.0:
        return image.copy()

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )
