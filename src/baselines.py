
import cv2
import numpy as np


def fixed_threshold_numpy(image, threshold=127):
    """Implement inverse thresholding using NumPy."""
    return (image <= threshold).astype(np.uint8)


def fixed_threshold_opencv(image, threshold=127):
    """Equivalent OpenCV implementation."""
    _, mask = cv2.threshold(
        image,
        threshold,
        1,
        cv2.THRESH_BINARY_INV
    )

    return mask


def otsu_threshold_numpy(image):
    """Calculate Otsu threshold using NumPy."""
    histogram = np.bincount(
        image.ravel(),
        minlength=256
    ).astype(np.float64)

    probability = histogram / histogram.sum()

    intensity = np.arange(256)

    cumulative_weight = np.cumsum(probability)
    cumulative_mean = np.cumsum(probability * intensity)

    total_mean = cumulative_mean[-1]

    denominator = cumulative_weight * (1 - cumulative_weight)

    variance = np.zeros(256, dtype=np.float64)

    valid = denominator > 0

    variance[valid] = (
        total_mean * cumulative_weight[valid]
        - cumulative_mean[valid]
    ) ** 2 / denominator[valid]

    threshold = int(np.argmax(variance))

    mask = fixed_threshold_numpy(image, threshold)

    return threshold, mask


def otsu_threshold_opencv(image):
    """Calculate Otsu threshold using OpenCV."""
    threshold, mask = cv2.threshold(
        image,
        0,
        1,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    return int(threshold), mask


def morphological_opening(mask, kernel_size=3):
    """Apply erosion followed by dilation."""
    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8
    )

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def baseline_trivial(image, threshold=127):
    """Baseline 1: fixed inverse threshold."""
    return fixed_threshold_numpy(image, threshold)


def baseline_simple(image, kernel_size=3):
    """Baseline 2: Otsu threshold and opening."""
    _, mask = otsu_threshold_opencv(image)

    return morphological_opening(mask, kernel_size)
