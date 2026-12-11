
"""Measurement of segmented concrete crack regions."""

import cv2
import numpy as np

from scipy import ndimage

from src.morphology import (
    validate_mask,
    connected_components,
    skeleton_mask
)


def crack_area(mask):

    validate_mask(mask)

    return int(np.count_nonzero(mask))


def crack_percentage(mask):

    return crack_area(mask) / mask.size * 100.0


def component_count(mask, connectivity=8):

    _, components = connected_components(
        mask,
        connectivity
    )

    return len(components)


def skeleton_length(skeleton):

    """Estimate centerline length using pixel adjacency."""

    validate_mask(skeleton)

    s = skeleton.astype(bool)

    horizontal = np.count_nonzero(
        s[:, :-1] & s[:, 1:]
    )

    vertical = np.count_nonzero(
        s[:-1, :] & s[1:, :]
    )

    diagonal1 = (
        s[:-1, :-1] & s[1:, 1:]
        & ~s[:-1, 1:] & ~s[1:, :-1]
    )

    diagonal2 = (
        s[:-1, 1:] & s[1:, :-1]
        & ~s[:-1, :-1] & ~s[1:, 1:]
    )

    diagonal = (
        np.count_nonzero(diagonal1)
        + np.count_nonzero(diagonal2)
    )

    neighbors = ndimage.convolve(
        s.astype(np.uint8),
        np.array([
            [1, 1, 1],
            [1, 0, 1],
            [1, 1, 1]
        ], dtype=np.uint8),
        mode="constant",
        cval=0
    )

    isolated = np.count_nonzero(
        s & (neighbors == 0)
    )

    return float(
        horizontal
        + vertical
        + np.sqrt(2) * diagonal
        + isolated
    )


def estimate_crack_width(mask, skeleton=None):

    validate_mask(mask)

    if skeleton is None:
        skeleton = skeleton_mask(mask)

    validate_mask(skeleton)

    if skeleton.shape != mask.shape:
        raise ValueError("Skeleton shape mismatch.")

    if np.any(skeleton > mask):
        raise ValueError("Skeleton must be inside foreground.")

    if not skeleton.any():
        return {
            "mean_width_px": 0.0,
            "median_width_px": 0.0,
            "max_width_px": 0.0
        }

    padded = np.pad(
        mask,
        1,
        mode="constant",
        constant_values=0
    )

    distance = ndimage.distance_transform_edt(
        padded
    )[1:-1, 1:-1]

    widths = np.maximum(
        1.0,
        2.0 * distance[skeleton.astype(bool)] - 1.0
    )

    return {
        "mean_width_px": float(widths.mean()),
        "median_width_px": float(np.median(widths)),
        "max_width_px": float(widths.max())
    }


def coverage_category(percentage):

    """Experimental coverage categories, not safety ratings."""

    if not 0 <= percentage <= 100:
        raise ValueError("Percentage must be between 0 and 100.")

    if percentage == 0:
        return "none"

    if percentage < 0.1:
        return "trace"

    if percentage < 1.0:
        return "low"

    if percentage < 5.0:
        return "moderate"

    return "high"


def measure_cracks(
    mask,
    minimum_crack_percentage=0.1,
    connectivity=8
):

    validate_mask(mask)

    if not 0 <= minimum_crack_percentage <= 100:
        raise ValueError("Invalid coverage threshold.")

    _, components = connected_components(
        mask,
        connectivity
    )

    area = crack_area(mask)
    percentage = crack_percentage(mask)

    skeleton = skeleton_mask(mask)

    widths = estimate_crack_width(
        mask,
        skeleton
    )

    areas = [
        component["area"]
        for component in components
    ]

    return {
        "image_height": int(mask.shape[0]),
        "image_width": int(mask.shape[1]),
        "crack_area_pixels": area,
        "crack_percentage": percentage,
        "component_count": len(components),
        "largest_component_area": max(areas, default=0),
        "mean_component_area": (
            float(np.mean(areas)) if areas else 0.0
        ),
        "skeleton_pixels": int(skeleton.sum()),
        "estimated_length_px": skeleton_length(skeleton),
        "coverage_category": coverage_category(percentage),
        "crack_detected": bool(
            area > 0
            and percentage >= minimum_crack_percentage
        ),
        "components": components,
        **widths
    }


def create_overlay(
    image,
    mask,
    alpha=0.45,
    draw_boxes=True
):

    """Create an RGB visualization of detected cracks."""

    validate_mask(mask)

    if image.dtype != np.uint8:
        raise ValueError("Image must be uint8.")

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    if image.ndim == 2:

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB
        )

    elif image.ndim == 3 and image.shape[2] == 3:

        rgb = image.copy()

    else:

        raise ValueError("Expected grayscale or RGB image.")

    if rgb.shape[:2] != mask.shape:
        raise ValueError("Image and mask shapes must match.")

    output = rgb.copy()

    foreground = mask.astype(bool)

    output[foreground] = np.rint(
        (1 - alpha) * rgb[foreground]
        + alpha * np.array([255, 0, 0])
    ).astype(np.uint8)

    if draw_boxes:

        _, components = connected_components(mask)

        for item in components:

            x = item["x"]
            y = item["y"]

            cv2.rectangle(
                output,
                (x, y),
                (
                    x + item["width"] - 1,
                    y + item["height"] - 1
                ),
                (0, 255, 0),
                1
            )

    return output
