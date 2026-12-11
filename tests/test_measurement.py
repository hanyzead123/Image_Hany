
"""Tests for crack measurement."""

import numpy as np
import pytest

from src.measurement import (
    crack_area,
    crack_percentage,
    component_count,
    skeleton_length,
    estimate_crack_width,
    coverage_category,
    measure_cracks,
    create_overlay
)


@pytest.fixture
def mask():

    result = np.zeros((10, 10), dtype=np.uint8)

    result[2:4, 2:4] = 1

    return result


def test_crack_area(mask):

    assert crack_area(mask) == 4


def test_crack_percentage(mask):

    assert crack_percentage(mask) == pytest.approx(4.0)


def test_component_count(mask):

    assert component_count(mask) == 1


def test_horizontal_length():

    skeleton = np.zeros((5, 5), dtype=np.uint8)

    skeleton[2, :] = 1

    assert skeleton_length(skeleton) == pytest.approx(4)


def test_vertical_length():

    skeleton = np.zeros((5, 5), dtype=np.uint8)

    skeleton[:, 2] = 1

    assert skeleton_length(skeleton) == pytest.approx(4)


def test_diagonal_length():

    skeleton = np.eye(5, dtype=np.uint8)

    assert skeleton_length(skeleton) == pytest.approx(
        4 * np.sqrt(2)
    )


def test_isolated_pixel_length():

    skeleton = np.zeros((5, 5), dtype=np.uint8)

    skeleton[2, 2] = 1

    assert skeleton_length(skeleton) == 1


def test_single_pixel_width():

    mask = np.zeros((5, 5), dtype=np.uint8)

    mask[2, 2] = 1

    result = estimate_crack_width(mask)

    assert result["mean_width_px"] == 1


def test_three_pixel_width():

    mask = np.zeros((15, 15), dtype=np.uint8)

    mask[3:12, 6:9] = 1

    skeleton = np.zeros_like(mask)

    skeleton[5:10, 7] = 1

    result = estimate_crack_width(mask, skeleton)

    assert result["mean_width_px"] == pytest.approx(3)


@pytest.mark.parametrize(
    "percentage, expected",
    [
        (0, "none"),
        (0.05, "trace"),
        (0.1, "low"),
        (0.9, "low"),
        (1.0, "moderate"),
        (4.9, "moderate"),
        (5.0, "high")
    ]
)
def test_coverage_category(percentage, expected):

    assert coverage_category(percentage) == expected


def test_measure_cracks(mask):

    result = measure_cracks(mask)

    assert result["crack_area_pixels"] == 4
    assert result["crack_percentage"] == pytest.approx(4)
    assert result["component_count"] == 1
    assert result["largest_component_area"] == 4
    assert result["crack_detected"] is True

    component = result["components"][0]

    assert component["x"] == 2
    assert component["y"] == 2
    assert component["width"] == 2
    assert component["height"] == 2


def test_empty_measurement():

    mask = np.zeros((10, 10), dtype=np.uint8)

    result = measure_cracks(mask)

    assert result["crack_area_pixels"] == 0
    assert result["component_count"] == 0
    assert result["estimated_length_px"] == 0
    assert result["mean_width_px"] == 0
    assert result["crack_detected"] is False


def test_overlay(mask):

    image = np.full((10, 10), 100, dtype=np.uint8)

    result = create_overlay(
        image,
        mask,
        alpha=1,
        draw_boxes=False
    )

    assert result.shape == (10, 10, 3)

    np.testing.assert_array_equal(
        result[2, 2],
        [255, 0, 0]
    )

    np.testing.assert_array_equal(
        result[0, 0],
        [100, 100, 100]
    )


def test_invalid_percentage():

    with pytest.raises(ValueError):
        coverage_category(-1)


def test_invalid_overlay_shape(mask):

    image = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError):
        create_overlay(image, mask)
