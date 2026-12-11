
"""Tests for morphological operations."""

import numpy as np
import pytest

from src.morphology import (
    validate_mask,
    structuring_element,
    erosion_numpy,
    erosion_opencv,
    dilation_numpy,
    dilation_opencv,
    opening_numpy,
    opening_opencv,
    closing_numpy,
    closing_opencv,
    boundary_extraction,
    morphological_gradient,
    connected_components,
    remove_small_objects,
    fill_holes,
    fill_small_holes,
    skeleton_mask,
    top_hat,
    black_hat,
    refine_mask
)


@pytest.fixture
def square():

    mask = np.zeros((5, 5), dtype=np.uint8)

    mask[1:4, 1:4] = 1

    return mask


@pytest.fixture
def random_mask():

    rng = np.random.default_rng(42)

    return (
        rng.random((64, 64)) > 0.5
    ).astype(np.uint8)


def test_manual_erosion(square):

    kernel = structuring_element(3, "rectangle")

    expected = np.zeros((5, 5), dtype=np.uint8)

    expected[2, 2] = 1

    np.testing.assert_array_equal(
        erosion_numpy(square, kernel),
        expected
    )


def test_manual_dilation(square):

    kernel = structuring_element(3, "rectangle")

    expected = np.ones((5, 5), dtype=np.uint8)

    np.testing.assert_array_equal(
        dilation_numpy(square, kernel),
        expected
    )


@pytest.mark.parametrize(
    "shape",
    ["rectangle", "ellipse", "cross"]
)
@pytest.mark.parametrize("size", [3, 5, 7])
@pytest.mark.parametrize(
    "numpy_method, library_method",
    [
        (erosion_numpy, erosion_opencv),
        (dilation_numpy, dilation_opencv),
        (opening_numpy, opening_opencv),
        (closing_numpy, closing_opencv)
    ]
)
def test_numpy_vs_opencv(
    random_mask,
    shape,
    size,
    numpy_method,
    library_method
):

    kernel = structuring_element(size, shape)

    np.testing.assert_array_equal(
        numpy_method(random_mask, kernel),
        library_method(random_mask, kernel)
    )


def test_opening_removes_noise():

    mask = np.zeros((15, 15), dtype=np.uint8)

    mask[4:11, 4:11] = 1
    mask[1, 1] = 1

    result = opening_numpy(
        mask,
        structuring_element(3, "rectangle")
    )

    assert result.sum() == 49
    assert result[1, 1] == 0


def test_closing_fills_gap():

    mask = np.zeros((15, 15), dtype=np.uint8)

    mask[4:11, 3:7] = 1
    mask[4:11, 8:12] = 1

    result = closing_numpy(
        mask,
        structuring_element(3, "rectangle")
    )

    assert result[7, 7] == 1


def test_boundary(square):

    result = boundary_extraction(
        square,
        structuring_element(3, "rectangle")
    )

    assert result.sum() == 8


def test_gradient(square):

    result = morphological_gradient(
        square,
        structuring_element(3, "rectangle")
    )

    assert result.sum() == 24


def test_connected_components():

    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[1:3, 1:3] = 1
    mask[5:8, 5:8] = 1

    labels, components = connected_components(mask)

    assert len(components) == 2

    assert sorted(
        item["area"] for item in components
    ) == [4, 9]

    assert labels.shape == mask.shape


def test_connectivity():

    mask = np.eye(3, dtype=np.uint8)

    _, components4 = connected_components(mask, 4)
    _, components8 = connected_components(mask, 8)

    assert len(components4) == 3
    assert len(components8) == 1


def test_remove_small_objects():

    mask = np.zeros((10, 10), dtype=np.uint8)

    mask[1, 1] = 1
    mask[4:7, 4:7] = 1

    result = remove_small_objects(
        mask,
        minimum_area=4
    )

    assert result.sum() == 9


def test_fill_holes():

    mask = np.zeros((7, 7), dtype=np.uint8)

    mask[1:6, 1:6] = 1
    mask[3, 3] = 0

    result = fill_holes(mask)

    assert result.sum() == 25


def test_fill_small_holes():

    mask = np.zeros((15, 15), dtype=np.uint8)

    mask[1:14, 1:14] = 1
    mask[3, 3] = 0
    mask[7:10, 7:10] = 0

    result = fill_small_holes(
        mask,
        maximum_area=2
    )

    assert result[3, 3] == 1
    assert result[8, 8] == 0


def test_skeleton():

    mask = np.zeros((20, 20), dtype=np.uint8)

    mask[3:17, 8:12] = 1

    result = skeleton_mask(mask)

    assert 0 < result.sum() < mask.sum()
    assert np.all(result <= mask)


def test_top_hat():

    image = np.full((15, 15), 50, dtype=np.uint8)

    image[7, 7] = 200

    result = top_hat(image, size=3)

    assert result[7, 7] == 150


def test_black_hat():

    image = np.full((15, 15), 200, dtype=np.uint8)

    image[7, 7] = 50

    result = black_hat(image, size=3)

    assert result[7, 7] == 150


@pytest.mark.parametrize("size", [0, 2, 4, -3])
def test_invalid_kernel_size(size):

    with pytest.raises(ValueError):
        structuring_element(size)


def test_invalid_kernel_shape():

    with pytest.raises(ValueError):
        structuring_element(3, "unknown")


def test_invalid_mask():

    mask = np.full((5, 5), 255, dtype=np.uint8)

    with pytest.raises(ValueError):
        validate_mask(mask)


def test_empty_foreground():

    mask = np.zeros((10, 10), dtype=np.uint8)

    result = refine_mask(mask)

    assert result.sum() == 0


def test_refine_output(random_mask):

    result = refine_mask(random_mask)

    assert result.shape == random_mask.shape
    assert result.dtype == np.uint8
    assert np.all((result == 0) | (result == 1))
