
"""Classical segmentation and edge detection for concrete cracks."""

import cv2
import numpy as np

from numpy.lib.stride_tricks import sliding_window_view

from src.enhancement import (
    validate_image,
    validate_kernel,
    to_uint8
)


BORDER = cv2.BORDER_REFLECT_101


# ==========================================================
# 1. GLOBAL THRESHOLDING
# ==========================================================

def fixed_threshold_numpy(image, threshold=127):
    """Segment dark cracks using a fixed threshold."""
    validate_image(image)

    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")

    return (image <= threshold).astype(np.uint8)


def fixed_threshold_opencv(image, threshold=127):
    """OpenCV reference implementation."""
    validate_image(image)

    if not 0 <= threshold <= 255:
        raise ValueError("Threshold must be between 0 and 255.")

    _, mask = cv2.threshold(
        image,
        threshold,
        1,
        cv2.THRESH_BINARY_INV
    )

    return mask


def otsu_threshold_numpy(image):
    """Calculate Otsu's threshold using NumPy."""
    validate_image(image)

    histogram = np.bincount(
        image.ravel(),
        minlength=256
    ).astype(np.float64)

    probabilities = histogram / image.size

    intensities = np.arange(256, dtype=np.float64)

    weights = np.cumsum(probabilities)

    means = np.cumsum(
        probabilities * intensities
    )

    global_mean = means[-1]

    denominator = weights * (1.0 - weights)

    variance = np.zeros(256, dtype=np.float64)

    valid = denominator > 1e-15

    variance[valid] = (
        (global_mean * weights[valid] - means[valid]) ** 2
        / denominator[valid]
    )

    threshold = int(np.argmax(variance))

    mask = fixed_threshold_numpy(image, threshold)

    return threshold, mask


def otsu_threshold_opencv(image):
    """OpenCV reference Otsu implementation."""
    validate_image(image)

    threshold, mask = cv2.threshold(
        image,
        0,
        1,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    return int(threshold), mask


def iterative_threshold(
    image,
    tolerance=0.5,
    max_iterations=100
):
    """Calculate a threshold using iterative class means."""
    validate_image(image)

    if tolerance <= 0 or max_iterations < 1:
        raise ValueError("Invalid convergence parameters.")

    source = image.astype(np.float64)

    threshold = float(
        (source.min() + source.max()) / 2.0
    )

    for _ in range(max_iterations):

        lower = source[source <= threshold]
        upper = source[source > threshold]

        if lower.size == 0 or upper.size == 0:
            break

        new_threshold = (
            lower.mean() + upper.mean()
        ) / 2.0

        difference = abs(
            new_threshold - threshold
        )

        threshold = new_threshold

        if difference < tolerance:
            break

    mask = (source <= threshold).astype(np.uint8)

    return float(threshold), mask


# ==========================================================
# 2. ADAPTIVE THRESHOLDING
# ==========================================================

def validate_block_size(block_size):
    """Validate an adaptive threshold neighborhood."""
    validate_kernel(block_size)

    if block_size < 3:
        raise ValueError("Block size must be at least 3.")


def adaptive_mean_numpy(
    image,
    block_size=31,
    c=10
):
    """Adaptive mean threshold using an integral image."""
    validate_image(image)
    validate_block_size(block_size)

    if not np.isfinite(c):
        raise ValueError("C must be finite.")

    pad = block_size // 2

    padded = np.pad(
        image.astype(np.float64),
        pad,
        mode="edge"
    )

    integral = np.pad(
        padded,
        ((1, 0), (1, 0)),
        mode="constant"
    )

    integral = integral.cumsum(
        axis=0
    ).cumsum(axis=1)

    k = block_size

    sums = (
        integral[k:, k:]
        - integral[:-k, k:]
        - integral[k:, :-k]
        + integral[:-k, :-k]
    )

    local_mean = sums / (k * k)

    # Match OpenCV's integer local mean and
    # inverse threshold convention.
    local_mean = np.rint(local_mean)

    threshold = local_mean - np.floor(c)

    return (
        image.astype(np.float64) <= threshold
    ).astype(np.uint8)


def adaptive_mean_opencv(
    image,
    block_size=31,
    c=10
):
    """OpenCV adaptive mean threshold."""
    validate_image(image)
    validate_block_size(block_size)

    return cv2.adaptiveThreshold(
        image,
        1,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c
    )


def adaptive_gaussian(
    image,
    block_size=31,
    c=10
):
    """Adaptive Gaussian weighted threshold."""
    validate_image(image)
    validate_block_size(block_size)

    return cv2.adaptiveThreshold(
        image,
        1,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        c
    )


def local_std_threshold(
    image,
    block_size=31,
    k=0.5
):
    """Segment dark pixels using local mean and deviation."""
    validate_image(image)
    validate_block_size(block_size)

    if not np.isfinite(k) or k < 0:
        raise ValueError("K must be finite and nonnegative.")

    source = image.astype(np.float64)

    local_mean = cv2.boxFilter(
        source,
        cv2.CV_64F,
        (block_size, block_size),
        normalize=True,
        borderType=BORDER
    )

    local_squared_mean = cv2.boxFilter(
        source ** 2,
        cv2.CV_64F,
        (block_size, block_size),
        normalize=True,
        borderType=BORDER
    )

    variance = np.maximum(
        local_squared_mean - local_mean ** 2,
        0
    )

    local_std = np.sqrt(variance)

    threshold = local_mean - k * local_std

    return (
        (source < threshold)
        & (local_std > 0)
    ).astype(np.uint8)


# ==========================================================
# 3. MANUAL SPATIAL CORRELATION
# ==========================================================

def correlate_numpy(image, kernel):
    """Apply a spatial correlation mask using NumPy."""
    validate_image(image)

    kernel = np.asarray(
        kernel,
        dtype=np.float64
    )

    if kernel.ndim != 2 or kernel.size == 0:
        raise ValueError("Expected a nonempty 2D kernel.")

    rows, cols = kernel.shape

    top = rows // 2
    bottom = rows - top - 1

    left = cols // 2
    right = cols - left - 1

    padded = np.pad(
        image.astype(np.float64),
        ((top, bottom), (left, right)),
        mode="reflect"
    )

    windows = sliding_window_view(
        padded,
        kernel.shape
    )

    return np.einsum(
        "ijkl,kl->ij",
        windows,
        kernel
    )


def correlate_opencv(image, kernel):
    """OpenCV reference spatial correlation."""
    validate_image(image)

    kernel = np.asarray(
        kernel,
        dtype=np.float64
    )

    return cv2.filter2D(
        image.astype(np.float64),
        cv2.CV_64F,
        kernel,
        borderType=BORDER
    )


# ==========================================================
# 4. GRADIENT OPERATORS
# ==========================================================

ROBERTS_X = np.array([
    [1, 0],
    [0, -1]
], dtype=np.float64)

ROBERTS_Y = np.array([
    [0, 1],
    [-1, 0]
], dtype=np.float64)


PREWITT_X = np.array([
    [-1, 0, 1],
    [-1, 0, 1],
    [-1, 0, 1]
], dtype=np.float64)

PREWITT_Y = PREWITT_X.T.copy()


SOBEL_X = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
], dtype=np.float64)

SOBEL_Y = SOBEL_X.T.copy()


def gradient_response(
    image,
    kernel_x,
    kernel_y,
    implementation="numpy"
):
    """Calculate gradient components and magnitude."""
    validate_image(image)

    if implementation == "numpy":
        correlate = correlate_numpy

    elif implementation == "opencv":
        correlate = correlate_opencv

    else:
        raise ValueError("Unknown implementation.")

    gx = correlate(image, kernel_x)
    gy = correlate(image, kernel_y)

    magnitude = np.hypot(gx, gy)

    direction = np.arctan2(gy, gx)

    return {
        "gx": gx,
        "gy": gy,
        "magnitude": magnitude,
        "direction": direction
    }


def roberts_numpy(image):
    """Roberts gradient operator."""
    return gradient_response(
        image,
        ROBERTS_X,
        ROBERTS_Y
    )


def roberts_opencv(image):
    """OpenCV reference Roberts operator."""
    return gradient_response(
        image,
        ROBERTS_X,
        ROBERTS_Y,
        implementation="opencv"
    )


def prewitt_numpy(image):
    """Prewitt gradient operator."""
    return gradient_response(
        image,
        PREWITT_X,
        PREWITT_Y
    )


def prewitt_opencv(image):
    """OpenCV reference Prewitt operator."""
    return gradient_response(
        image,
        PREWITT_X,
        PREWITT_Y,
        implementation="opencv"
    )


def sobel_numpy(image):
    """Sobel gradient operator."""
    return gradient_response(
        image,
        SOBEL_X,
        SOBEL_Y
    )


def sobel_opencv(image):
    """OpenCV reference Sobel operator."""
    validate_image(image)

    source = image.astype(np.float64)

    gx = cv2.Sobel(
        source,
        cv2.CV_64F,
        1, 0,
        ksize=3,
        borderType=BORDER
    )

    gy = cv2.Sobel(
        source,
        cv2.CV_64F,
        0, 1,
        ksize=3,
        borderType=BORDER
    )

    return {
        "gx": gx,
        "gy": gy,
        "magnitude": np.hypot(gx, gy),
        "direction": np.arctan2(gy, gx)
    }


# ==========================================================
# 5. SECOND-ORDER DERIVATIVES
# ==========================================================

LAPLACIAN_KERNEL = np.array([
    [0, 1, 0],
    [1, -4, 1],
    [0, 1, 0]
], dtype=np.float64)


def laplacian_numpy(image):
    """Calculate the signed Laplacian response."""
    return correlate_numpy(
        image,
        LAPLACIAN_KERNEL
    )


def laplacian_opencv(image):
    """OpenCV reference Laplacian."""
    validate_image(image)

    return cv2.Laplacian(
        image.astype(np.float64),
        cv2.CV_64F,
        ksize=1,
        borderType=BORDER
    )


def log_response(
    image,
    kernel_size=5,
    sigma=1.0
):
    """Laplacian of Gaussian response."""
    validate_image(image)
    validate_kernel(kernel_size)

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma must be positive.")

    smoothed = cv2.GaussianBlur(
        image.astype(np.float64),
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=BORDER
    )

    return cv2.Laplacian(
        smoothed,
        cv2.CV_64F,
        ksize=1,
        borderType=BORDER
    )


def zero_crossing(
    response,
    min_difference=10.0
):
    """Detect significant Laplacian zero crossings."""
    response = np.asarray(
        response,
        dtype=np.float64
    )

    if response.ndim != 2 or response.size == 0:
        raise ValueError("Expected a nonempty 2D response.")

    if min_difference < 0:
        raise ValueError("Difference must be nonnegative.")

    padded = np.pad(
        response,
        1,
        mode="edge"
    )

    windows = sliding_window_view(
        padded,
        (3, 3)
    )

    local_min = windows.min(axis=(-2, -1))
    local_max = windows.max(axis=(-2, -1))

    crossings = (
        (local_min < 0)
        & (local_max > 0)
        & (
            local_max - local_min
            >= min_difference
        )
    )

    return crossings.astype(np.uint8)


# ==========================================================
# 6. RESPONSE THRESHOLDING
# ==========================================================

def normalize_response(response):
    """Normalize an absolute response for visualization."""
    response = np.abs(
        np.asarray(response, dtype=np.float64)
    )

    maximum = response.max()

    if maximum <= 0:
        return np.zeros(
            response.shape,
            dtype=np.uint8
        )

    return to_uint8(
        response * 255.0 / maximum
    )


def response_to_mask(
    response,
    percentile=90
):
    """Convert strong response values into a binary mask."""
    if not 0 <= percentile <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    magnitude = np.abs(
        np.asarray(response, dtype=np.float64)
    )

    if magnitude.ndim != 2 or magnitude.size == 0:
        raise ValueError("Expected a nonempty 2D response.")

    positive = magnitude[magnitude > 0]

    if positive.size == 0:
        return np.zeros(
            magnitude.shape,
            dtype=np.uint8
        )

    threshold = np.percentile(
        positive,
        percentile
    )

    return (
        (magnitude >= threshold)
        & (magnitude > 0)
    ).astype(np.uint8)


# ==========================================================
# 7. CANNY EDGE DETECTION
# ==========================================================

def canny_edges(
    image,
    low_threshold=50,
    high_threshold=150,
    kernel_size=3,
    sigma=1.0
):
    """Apply Gaussian smoothing and Canny detection."""
    validate_image(image)
    validate_kernel(kernel_size)

    if not 0 <= low_threshold < high_threshold:
        raise ValueError("Invalid Canny thresholds.")

    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Sigma must be positive.")

    smoothed = cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        sigmaX=sigma,
        sigmaY=sigma,
        borderType=BORDER
    )

    edges = cv2.Canny(
        smoothed,
        low_threshold,
        high_threshold,
        L2gradient=True
    )

    return (edges > 0).astype(np.uint8)


# ==========================================================
# 8. POINT DETECTION
# ==========================================================

POINT_KERNEL = np.array([
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1]
], dtype=np.float64)


def point_response_numpy(image):
    """Detect isolated intensity changes."""
    return correlate_numpy(
        image,
        POINT_KERNEL
    )


def point_response_opencv(image):
    """OpenCV reference point detection."""
    return correlate_opencv(
        image,
        POINT_KERNEL
    )


def detect_points(image, threshold=100):
    """Return significant isolated point responses."""
    if threshold <= 0:
        raise ValueError("Threshold must be positive.")

    response = point_response_numpy(image)

    return (
        np.abs(response) >= threshold
    ).astype(np.uint8)


# ==========================================================
# 9. DIRECTIONAL LINE DETECTION
# ==========================================================

LINE_KERNELS = {
    "horizontal": np.array([
        [-1, -1, -1],
        [2, 2, 2],
        [-1, -1, -1]
    ], dtype=np.float64),

    "vertical": np.array([
        [-1, 2, -1],
        [-1, 2, -1],
        [-1, 2, -1]
    ], dtype=np.float64),

    "diagonal_45": np.array([
        [-1, -1, 2],
        [-1, 2, -1],
        [2, -1, -1]
    ], dtype=np.float64),

    "diagonal_135": np.array([
        [2, -1, -1],
        [-1, 2, -1],
        [-1, -1, 2]
    ], dtype=np.float64)
}


def line_responses(
    image,
    implementation="numpy"
):
    """Calculate four directional line responses."""
    validate_image(image)

    if implementation == "numpy":
        correlate = correlate_numpy

    elif implementation == "opencv":
        correlate = correlate_opencv

    else:
        raise ValueError("Unknown implementation.")

    return {
        name: correlate(image, kernel)
        for name, kernel in LINE_KERNELS.items()
    }


def detect_lines(
    image,
    percentile=90,
    dark_lines=True
):
    """Combine directional responses for line detection."""
    responses = line_responses(image)

    if dark_lines:
        magnitudes = [
            np.maximum(-response, 0)
            for response in responses.values()
        ]

    else:
        magnitudes = [
            np.maximum(response, 0)
            for response in responses.values()
        ]

    combined = np.maximum.reduce(magnitudes)

    return response_to_mask(
        combined,
        percentile
    )


# ==========================================================
# 10. EDGE LINKING
# ==========================================================

def validate_binary_mask(mask):
    """Validate a binary mask containing only 0 and 1."""
    validate_image(mask)

    if not np.all(
        (mask == 0) | (mask == 1)
    ):
        raise ValueError("Mask must contain only 0 and 1.")


def link_edges(
    mask,
    kernel_size=3,
    iterations=1
):
    """Connect nearby edge fragments using closing."""
    validate_binary_mask(mask)
    validate_kernel(kernel_size)

    if iterations < 1:
        raise ValueError("Iterations must be positive.")

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size)
    )

    linked = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=iterations
    )

    return (linked > 0).astype(np.uint8)


# ==========================================================
# 11. UNIFIED SEGMENTATION INTERFACE
# ==========================================================

def segment(
    image,
    method="adaptive_gaussian",
    **parameters
):
    """Execute a selected segmentation method."""
    validate_image(image)

    threshold = parameters.get("threshold", 127)

    block_size = parameters.get("block_size", 31)

    c = parameters.get("c", 10)

    percentile = parameters.get("percentile", 90)

    if method == "fixed":
        return fixed_threshold_numpy(
            image, threshold
        )

    if method == "otsu":
        return otsu_threshold_opencv(image)[1]

    if method == "iterative":
        return iterative_threshold(image)[1]

    if method == "adaptive_mean":
        return adaptive_mean_opencv(
            image, block_size, c
        )

    if method == "adaptive_gaussian":
        return adaptive_gaussian(
            image, block_size, c
        )

    if method == "local_std":
        return local_std_threshold(
            image,
            block_size,
            parameters.get("k", 0.5)
        )

    if method == "roberts":
        response = roberts_numpy(image)["magnitude"]

        return response_to_mask(
            response, percentile
        )

    if method == "prewitt":
        response = prewitt_numpy(image)["magnitude"]

        return response_to_mask(
            response, percentile
        )

    if method == "sobel":
        response = sobel_numpy(image)["magnitude"]

        return response_to_mask(
            response, percentile
        )

    if method == "laplacian":
        response = laplacian_numpy(image)

        return response_to_mask(
            response, percentile
        )

    if method == "log":
        response = log_response(
            image,
            parameters.get("kernel_size", 5),
            parameters.get("sigma", 1.0)
        )

        return zero_crossing(
            response,
            parameters.get("min_difference", 10.0)
        )

    if method == "canny":
        return canny_edges(
            image,
            parameters.get("low_threshold", 50),
            parameters.get("high_threshold", 150),
            parameters.get("kernel_size", 3),
            parameters.get("sigma", 1.0)
        )

    if method == "points":
        return detect_points(
            image,
            parameters.get("threshold", 100)
        )

    if method == "lines":
        return detect_lines(
            image,
            percentile,
            dark_lines=True
        )

    raise ValueError(
        f"Unknown segmentation method: {method}"
    )
