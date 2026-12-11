
"""Classical binary and grayscale morphological operations."""

import cv2
import numpy as np

from scipy import ndimage
from skimage.morphology import skeletonize
from numpy.lib.stride_tricks import sliding_window_view


def validate_mask(mask):
    """Validate a nonempty binary uint8 mask."""

    if not isinstance(mask, np.ndarray):
        raise ValueError("Mask must be a NumPy array.")

    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Mask must be a nonempty 2D array.")

    if mask.dtype != np.uint8:
        raise ValueError("Mask must have uint8 data type.")

    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Mask values must be 0 or 1.")


def validate_size(size):
    """Validate an odd positive kernel size."""

    if not isinstance(size, (int, np.integer)):
        raise ValueError("Kernel size must be an integer.")

    if size < 1 or size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd.")


def structuring_element(size=3, shape="ellipse"):
    """Create a binary morphological structuring element."""

    validate_size(size)

    shapes = {
        "rectangle": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS
    }

    if shape not in shapes:
        raise ValueError(f"Unknown kernel shape: {shape}")

    return cv2.getStructuringElement(
        shapes[shape],
        (size, size)
    )


def validate_kernel(kernel):
    """Validate a binary structuring element."""

    if not isinstance(kernel, np.ndarray):
        raise ValueError("Kernel must be a NumPy array.")

    if kernel.ndim != 2 or kernel.size == 0:
        raise ValueError("Kernel must be a nonempty 2D array.")

    if any(size % 2 == 0 for size in kernel.shape):
        raise ValueError("Kernel dimensions must be odd.")

    if not np.all((kernel == 0) | (kernel == 1)):
        raise ValueError("Kernel must be binary.")

    if not kernel.any():
        raise ValueError("Kernel cannot be empty.")


def morphology_windows(mask, kernel):
    """Construct neighborhoods with zero padding."""

    validate_mask(mask)
    validate_kernel(kernel)

    py = kernel.shape[0] // 2
    px = kernel.shape[1] // 2

    padded = np.pad(
        mask,
        ((py, py), (px, px)),
        mode="constant",
        constant_values=0
    )

    return sliding_window_view(
        padded,
        kernel.shape
    )


def erosion_numpy(mask, kernel):
    """Erode foreground using a NumPy implementation."""

    windows = morphology_windows(mask, kernel)

    selected = windows[..., kernel.astype(bool)]

    return np.all(
        selected == 1,
        axis=-1
    ).astype(np.uint8)


def dilation_numpy(mask, kernel):
    """Dilate foreground using a NumPy implementation."""

    windows = morphology_windows(mask, kernel)

    selected = windows[..., kernel.astype(bool)]

    return np.any(
        selected == 1,
        axis=-1
    ).astype(np.uint8)


def erosion_opencv(mask, kernel):

    validate_mask(mask)
    validate_kernel(kernel)

    return cv2.erode(
        mask,
        kernel.astype(np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def dilation_opencv(mask, kernel):

    validate_mask(mask)
    validate_kernel(kernel)

    return cv2.dilate(
        mask,
        kernel.astype(np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0
    )


def opening_numpy(mask, kernel):

    return dilation_numpy(
        erosion_numpy(mask, kernel),
        kernel
    )


def closing_numpy(mask, kernel):

    return erosion_numpy(
        dilation_numpy(mask, kernel),
        kernel
    )


def opening_opencv(mask, kernel):

    return dilation_opencv(
        erosion_opencv(mask, kernel),
        kernel
    )


def closing_opencv(mask, kernel):

    return erosion_opencv(
        dilation_opencv(mask, kernel),
        kernel
    )


def boundary_extraction(mask, kernel=None):

    validate_mask(mask)

    if kernel is None:
        kernel = structuring_element(3, "cross")

    eroded = erosion_opencv(mask, kernel)

    return mask - eroded


def morphological_gradient(mask, kernel=None):

    validate_mask(mask)

    if kernel is None:
        kernel = structuring_element(3, "ellipse")

    return (
        dilation_opencv(mask, kernel)
        - erosion_opencv(mask, kernel)
    )


def connectivity_structure(connectivity=8):

    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")

    return ndimage.generate_binary_structure(
        2,
        1 if connectivity == 4 else 2
    )


def connected_components(mask, connectivity=8):

    validate_mask(mask)
    connectivity_structure(connectivity)

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=connectivity,
            ltype=cv2.CV_32S
        )
    )

    components = []

    for label in range(1, count):

        x, y, width, height, area = stats[label]

        components.append({
            "label": int(label),
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "area": int(area),
            "centroid_x": float(centroids[label, 0]),
            "centroid_y": float(centroids[label, 1])
        })

    return labels, components


def remove_small_objects(
    mask,
    minimum_area=20,
    connectivity=8
):

    validate_mask(mask)

    if minimum_area < 1:
        raise ValueError("Minimum area must be positive.")

    labels, components = connected_components(
        mask,
        connectivity
    )

    keep = np.zeros(
        len(components) + 1,
        dtype=np.uint8
    )

    for component in components:

        if component["area"] >= minimum_area:
            keep[component["label"]] = 1

    return keep[labels]


def fill_holes(mask, connectivity=4):

    validate_mask(mask)

    structure = connectivity_structure(connectivity)

    return ndimage.binary_fill_holes(
        mask.astype(bool),
        structure=structure
    ).astype(np.uint8)


def fill_small_holes(
    mask,
    maximum_area=30,
    connectivity=4
):

    validate_mask(mask)

    if maximum_area < 0:
        raise ValueError("Maximum hole area cannot be negative.")

    filled = fill_holes(mask, connectivity)

    holes = (filled - mask).astype(np.uint8)

    labels, components = connected_components(
        holes,
        connectivity
    )

    keep = np.zeros(
        len(components) + 1,
        dtype=np.uint8
    )

    for component in components:

        if component["area"] <= maximum_area:
            keep[component["label"]] = 1

    return np.maximum(
        mask,
        keep[labels]
    )


def skeleton_mask(mask):

    validate_mask(mask)

    return skeletonize(
        mask.astype(bool)
    ).astype(np.uint8)


def validate_gray(image):

    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 2
        or image.size == 0
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected a nonempty grayscale uint8 image.")


def top_hat(image, size=15, shape="ellipse"):

    validate_gray(image)

    kernel = structuring_element(size, shape)

    return cv2.morphologyEx(
        image,
        cv2.MORPH_TOPHAT,
        kernel,
        borderType=cv2.BORDER_REFLECT_101
    )


def black_hat(image, size=15, shape="ellipse"):

    validate_gray(image)

    kernel = structuring_element(size, shape)

    return cv2.morphologyEx(
        image,
        cv2.MORPH_BLACKHAT,
        kernel,
        borderType=cv2.BORDER_REFLECT_101
    )


def refine_mask(
    mask,
    kernel_size=3,
    kernel_shape="ellipse",
    minimum_area=20,
    maximum_hole_area=30,
    apply_opening=False,
    apply_closing=True
):

    """Apply configurable morphological refinement."""

    validate_mask(mask)

    kernel = structuring_element(
        kernel_size,
        kernel_shape
    )

    result = mask.copy()

    if apply_opening:
        result = opening_opencv(result, kernel)

    if apply_closing:
        result = closing_opencv(result, kernel)

    result = remove_small_objects(
        result,
        minimum_area=minimum_area
    )

    result = fill_small_holes(
        result,
        maximum_area=maximum_hole_area
    )

    return result
