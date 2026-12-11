
"""Unit tests for classical segmentation methods."""

import numpy as np
import pytest

from src.metrics import iou

from src.segmentation import (
    fixed_threshold_numpy,
    fixed_threshold_opencv,
    otsu_threshold_numpy,
    otsu_threshold_opencv,
    iterative_threshold,
    adaptive_mean_numpy,
    adaptive_mean_opencv,
    adaptive_gaussian,
    local_std_threshold,
    correlate_numpy,
    correlate_opencv,
    roberts_numpy,
    roberts_opencv,
    prewitt_numpy,
    prewitt_opencv,
    sobel_numpy,
    sobel_opencv,
    laplacian_numpy,
    laplacian_opencv,
    log_response,
    zero_crossing,
    normalize_response,
    response_to_mask,
    canny_edges,
    point_response_numpy,
    point_response_opencv,
    detect_points,
    line_responses,
    detect_lines,
    link_edges,
    segment
)


# ==========================================================
# TEST FIXTURES
# ==========================================================

@pytest.fixture
def patch():
    """Small image for manual calculations."""
    return np.array([
        [10, 20, 30],
        [40, 50, 60],
        [70, 80, 90]
    ], dtype=np.uint8)


@pytest.fixture
def random_image():
    """Reproducible random grayscale image."""
    rng = np.random.default_rng(42)

    return rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )


@pytest.fixture
def crack_image():
    """Synthetic dark crack and exact ground truth."""
    image = np.full(
        (64, 64),
        200,
        dtype=np.uint8
    )

    image[:, 30:34] = 40

    ground_truth = np.zeros_like(image)

    ground_truth[:, 30:34] = 1

    return image, ground_truth


# ==========================================================
# 1. FIXED THRESHOLDING
# ==========================================================

def test_fixed_threshold_manual(patch):

    expected = np.array([
        [1, 1, 1],
        [1, 1, 0],
        [0, 0, 0]
    ], dtype=np.uint8)

    result = fixed_threshold_numpy(
        patch,
        threshold=50
    )

    np.testing.assert_array_equal(
        result,
        expected
    )


@pytest.mark.parametrize(
    "threshold",
    [0, 50, 127, 200, 255]
)
def test_fixed_numpy_vs_opencv(
    random_image,
    threshold
):

    numpy_result = fixed_threshold_numpy(
        random_image,
        threshold
    )

    opencv_result = fixed_threshold_opencv(
        random_image,
        threshold
    )

    np.testing.assert_array_equal(
        numpy_result,
        opencv_result
    )


@pytest.mark.parametrize(
    "threshold",
    [-1, 256]
)
def test_invalid_fixed_threshold(
    patch,
    threshold
):

    with pytest.raises(ValueError):

        fixed_threshold_numpy(
            patch,
            threshold
        )


# ==========================================================
# 2. OTSU THRESHOLDING
# ==========================================================

def test_otsu_manual():

    image = np.array([
        [20, 20, 20],
        [20, 200, 200],
        [200, 200, 200]
    ], dtype=np.uint8)

    expected = (image == 20).astype(np.uint8)

    threshold, mask = otsu_threshold_numpy(
        image
    )

    assert threshold == 20

    np.testing.assert_array_equal(
        mask,
        expected
    )


def test_otsu_numpy_vs_opencv(random_image):

    numpy_threshold, numpy_mask = (
        otsu_threshold_numpy(random_image)
    )

    opencv_threshold, opencv_mask = (
        otsu_threshold_opencv(random_image)
    )

    assert numpy_threshold == opencv_threshold

    np.testing.assert_array_equal(
        numpy_mask,
        opencv_mask
    )


def test_otsu_constant_image():

    image = np.full(
        (10, 10),
        100,
        dtype=np.uint8
    )

    numpy_threshold, numpy_mask = (
        otsu_threshold_numpy(image)
    )

    opencv_threshold, opencv_mask = (
        otsu_threshold_opencv(image)
    )

    assert numpy_threshold == opencv_threshold

    np.testing.assert_array_equal(
        numpy_mask,
        opencv_mask
    )


# ==========================================================
# 3. ITERATIVE THRESHOLDING
# ==========================================================

def test_iterative_threshold_manual():

    image = np.array([
        [10, 20, 30],
        [40, 50, 60],
        [70, 80, 90]
    ], dtype=np.uint8)

    threshold, mask = iterative_threshold(
        image
    )

    assert threshold == pytest.approx(52.5)

    expected = np.array([
        [1, 1, 1],
        [1, 1, 0],
        [0, 0, 0]
    ], dtype=np.uint8)

    np.testing.assert_array_equal(
        mask,
        expected
    )


def test_iterative_two_classes(crack_image):

    image, ground_truth = crack_image

    threshold, mask = iterative_threshold(
        image
    )

    assert threshold == pytest.approx(120)

    np.testing.assert_array_equal(
        mask,
        ground_truth
    )


def test_iterative_invalid_tolerance(patch):

    with pytest.raises(ValueError):

        iterative_threshold(
            patch,
            tolerance=0
        )


# ==========================================================
# 4. ADAPTIVE THRESHOLDING
# ==========================================================

def test_adaptive_mean_manual():

    image = np.array([
        [100, 100, 100],
        [100, 20, 100],
        [100, 100, 100]
    ], dtype=np.uint8)

    expected = np.array([
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0]
    ], dtype=np.uint8)

    result = adaptive_mean_numpy(
        image,
        block_size=3,
        c=10
    )

    np.testing.assert_array_equal(
        result,
        expected
    )


@pytest.mark.parametrize(
    "block_size",
    [3, 7, 15, 31]
)
@pytest.mark.parametrize(
    "c",
    [0, 5, 10, 5.5]
)
def test_adaptive_mean_numpy_vs_opencv(
    random_image,
    block_size,
    c
):

    numpy_result = adaptive_mean_numpy(
        random_image,
        block_size,
        c
    )

    opencv_result = adaptive_mean_opencv(
        random_image,
        block_size,
        c
    )

    np.testing.assert_array_equal(
        numpy_result,
        opencv_result
    )


@pytest.mark.parametrize(
    "block_size",
    [1, 2, 4, -3]
)
def test_invalid_block_size(
    patch,
    block_size
):

    with pytest.raises(ValueError):

        adaptive_mean_numpy(
            patch,
            block_size
        )


def test_adaptive_gaussian_dark_center():

    image = np.full(
        (9, 9),
        200,
        dtype=np.uint8
    )

    image[4, 4] = 20

    result = adaptive_gaussian(
        image,
        block_size=5,
        c=10
    )

    assert result[4, 4] == 1

    assert result.sum() == 1


def test_local_std_constant_image():

    image = np.full(
        (10, 10),
        100,
        dtype=np.uint8
    )

    result = local_std_threshold(
        image,
        block_size=3
    )

    assert result.sum() == 0


def test_local_std_dark_center():

    image = np.full(
        (9, 9),
        200,
        dtype=np.uint8
    )

    image[4, 4] = 20

    result = local_std_threshold(
        image,
        block_size=5,
        k=0.5
    )

    assert result[4, 4] == 1

    assert result.sum() == 1


# ==========================================================
# 5. SPATIAL CORRELATION
# ==========================================================

def test_correlation_manual(patch):

    kernel = np.ones(
        (3, 3),
        dtype=np.float64
    )

    result = correlate_numpy(
        patch,
        kernel
    )

    assert result[1, 1] == pytest.approx(450)


@pytest.mark.parametrize(
    "kernel",
    [
        np.array([[1, 0], [0, -1]]),
        np.ones((3, 3)),
        np.arange(25).reshape(5, 5)
    ]
)
def test_correlation_numpy_vs_opencv(
    random_image,
    kernel
):

    numpy_result = correlate_numpy(
        random_image,
        kernel
    )

    opencv_result = correlate_opencv(
        random_image,
        kernel
    )

    np.testing.assert_allclose(
        numpy_result,
        opencv_result,
        rtol=0,
        atol=1e-9
    )


# ==========================================================
# 6. ROBERTS OPERATOR
# ==========================================================

def test_roberts_manual(patch):

    result = roberts_numpy(patch)

    assert result["gx"][1, 1] == pytest.approx(-40)

    assert result["gy"][1, 1] == pytest.approx(-20)

    assert result["magnitude"][1, 1] == pytest.approx(
        np.sqrt(2000)
    )


def test_roberts_numpy_vs_opencv(random_image):

    numpy_result = roberts_numpy(random_image)

    opencv_result = roberts_opencv(random_image)

    for key in ["gx", "gy", "magnitude", "direction"]:

        np.testing.assert_allclose(
            numpy_result[key],
            opencv_result[key],
            rtol=0,
            atol=1e-9
        )


# ==========================================================
# 7. PREWITT OPERATOR
# ==========================================================

def test_prewitt_manual(patch):

    result = prewitt_numpy(patch)

    assert result["gx"][1, 1] == pytest.approx(60)

    assert result["gy"][1, 1] == pytest.approx(180)

    assert result["magnitude"][1, 1] == pytest.approx(
        np.sqrt(36000)
    )


def test_prewitt_numpy_vs_opencv(random_image):

    numpy_result = prewitt_numpy(random_image)

    opencv_result = prewitt_opencv(random_image)

    for key in ["gx", "gy", "magnitude", "direction"]:

        np.testing.assert_allclose(
            numpy_result[key],
            opencv_result[key],
            rtol=0,
            atol=1e-9
        )


# ==========================================================
# 8. SOBEL OPERATOR
# ==========================================================

def test_sobel_manual(patch):

    result = sobel_numpy(patch)

    assert result["gx"][1, 1] == pytest.approx(80)

    assert result["gy"][1, 1] == pytest.approx(240)

    assert result["magnitude"][1, 1] == pytest.approx(
        np.sqrt(64000)
    )


def test_sobel_numpy_vs_opencv(random_image):

    numpy_result = sobel_numpy(random_image)

    opencv_result = sobel_opencv(random_image)

    for key in ["gx", "gy", "magnitude", "direction"]:

        np.testing.assert_allclose(
            numpy_result[key],
            opencv_result[key],
            rtol=0,
            atol=1e-9
        )


@pytest.mark.parametrize(
    "operator",
    [
        roberts_numpy,
        prewitt_numpy,
        sobel_numpy
    ]
)
def test_gradient_constant_image(operator):

    image = np.full(
        (10, 10),
        150,
        dtype=np.uint8
    )

    result = operator(image)

    assert np.all(result["gx"] == 0)

    assert np.all(result["gy"] == 0)

    assert np.all(result["magnitude"] == 0)


# ==========================================================
# 9. LAPLACIAN AND LOG
# ==========================================================

def test_laplacian_manual():

    image = np.array([
        [10, 10, 10],
        [10, 100, 10],
        [10, 10, 10]
    ], dtype=np.uint8)

    result = laplacian_numpy(image)

    assert result[1, 1] == pytest.approx(-360)


def test_laplacian_numpy_vs_opencv(random_image):

    numpy_result = laplacian_numpy(random_image)

    opencv_result = laplacian_opencv(random_image)

    np.testing.assert_allclose(
        numpy_result,
        opencv_result,
        rtol=0,
        atol=1e-9
    )


def test_laplacian_constant_image():

    image = np.full(
        (10, 10),
        100,
        dtype=np.uint8
    )

    assert np.all(
        laplacian_numpy(image) == 0
    )


def test_log_constant_image():

    image = np.full(
        (10, 10),
        100,
        dtype=np.uint8
    )

    result = log_response(image)

    np.testing.assert_allclose(
        result,
        0,
        rtol=0,
        atol=1e-9
    )


def test_log_output_shape(random_image):

    result = log_response(random_image)

    assert result.shape == random_image.shape

    assert result.dtype == np.float64


def test_zero_crossing_manual():

    response = np.array([
        [-20, 0, 20],
        [-20, 0, 20],
        [-20, 0, 20]
    ], dtype=np.float64)

    expected = np.array([
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0]
    ], dtype=np.uint8)

    result = zero_crossing(
        response,
        min_difference=10
    )

    np.testing.assert_array_equal(
        result,
        expected
    )


def test_zero_crossing_weak_response():

    response = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ], dtype=np.float64)

    result = zero_crossing(
        response,
        min_difference=10
    )

    assert result.sum() == 0


# ==========================================================
# 10. RESPONSE THRESHOLDING
# ==========================================================

def test_normalize_response():

    response = np.array([
        [-100, 0, 100],
        [0, 50, 0]
    ], dtype=np.float64)

    expected = np.array([
        [255, 0, 255],
        [0, 128, 0]
    ], dtype=np.uint8)

    result = normalize_response(response)

    np.testing.assert_array_equal(
        result,
        expected
    )


def test_normalize_zero_response():

    response = np.zeros(
        (5, 5),
        dtype=np.float64
    )

    result = normalize_response(response)

    assert result.dtype == np.uint8

    assert result.sum() == 0


def test_response_percentile_manual():

    response = np.array([
        [0, 10, 20],
        [30, 40, 50]
    ], dtype=np.float64)

    expected = np.array([
        [0, 0, 0],
        [1, 1, 1]
    ], dtype=np.uint8)

    result = response_to_mask(
        response,
        percentile=50
    )

    np.testing.assert_array_equal(
        result,
        expected
    )


def test_response_zero_mask():

    response = np.zeros((5, 5))

    result = response_to_mask(response)

    assert result.sum() == 0


# ==========================================================
# 11. CANNY EDGE DETECTION
# ==========================================================

def test_canny_constant_image():

    image = np.full(
        (64, 64),
        100,
        dtype=np.uint8
    )

    result = canny_edges(image)

    assert result.sum() == 0


def test_canny_detects_step_edge():

    image = np.zeros(
        (64, 64),
        dtype=np.uint8
    )

    image[:, 32:] = 255

    result = canny_edges(image)

    assert result.sum() > 0

    assert result[:, :29].sum() == 0

    assert result[:, 35:].sum() == 0


def test_canny_invalid_thresholds(patch):

    with pytest.raises(ValueError):

        canny_edges(
            patch,
            low_threshold=150,
            high_threshold=50
        )


# ==========================================================
# 12. POINT DETECTION
# ==========================================================

def test_point_response_manual():

    image = np.array([
        [10, 10, 10],
        [10, 100, 10],
        [10, 10, 10]
    ], dtype=np.uint8)

    result = point_response_numpy(image)

    assert result[1, 1] == pytest.approx(720)


def test_point_numpy_vs_opencv(random_image):

    numpy_result = point_response_numpy(
        random_image
    )

    opencv_result = point_response_opencv(
        random_image
    )

    np.testing.assert_allclose(
        numpy_result,
        opencv_result,
        rtol=0,
        atol=1e-9
    )


def test_detect_isolated_point():

    image = np.full(
        (9, 9),
        10,
        dtype=np.uint8
    )

    image[4, 4] = 100

    result = detect_points(
        image,
        threshold=500
    )

    assert result[4, 4] == 1

    assert result.sum() == 1


# ==========================================================
# 13. DIRECTIONAL LINE DETECTION
# ==========================================================

def test_horizontal_line_manual():

    image = np.array([
        [200, 200, 200],
        [40, 40, 40],
        [200, 200, 200]
    ], dtype=np.uint8)

    responses = line_responses(image)

    assert responses["horizontal"][1, 1] == pytest.approx(
        -960
    )

    assert responses["vertical"][1, 1] == pytest.approx(
        0
    )


def test_vertical_line_manual():

    image = np.array([
        [200, 40, 200],
        [200, 40, 200],
        [200, 40, 200]
    ], dtype=np.uint8)

    responses = line_responses(image)

    assert responses["vertical"][1, 1] == pytest.approx(
        -960
    )

    assert responses["horizontal"][1, 1] == pytest.approx(
        0
    )


def test_line_numpy_vs_opencv(random_image):

    numpy_result = line_responses(
        random_image,
        implementation="numpy"
    )

    opencv_result = line_responses(
        random_image,
        implementation="opencv"
    )

    for name in numpy_result:

        np.testing.assert_allclose(
            numpy_result[name],
            opencv_result[name],
            rtol=0,
            atol=1e-9
        )


def test_detect_lines_constant_image():

    image = np.full(
        (10, 10),
        100,
        dtype=np.uint8
    )

    result = detect_lines(image)

    assert result.sum() == 0


# ==========================================================
# 14. EDGE LINKING
# ==========================================================

def test_link_edges_closes_gap():

    mask = np.zeros(
        (15, 15),
        dtype=np.uint8
    )

    mask[6:9, 2:7] = 1

    mask[6:9, 8:13] = 1

    result = link_edges(
        mask,
        kernel_size=3
    )

    assert mask[7, 7] == 0

    assert result[7, 7] == 1


def test_link_edges_empty_mask():

    mask = np.zeros(
        (10, 10),
        dtype=np.uint8
    )

    result = link_edges(mask)

    assert result.sum() == 0


def test_link_edges_invalid_mask():

    mask = np.full(
        (10, 10),
        255,
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        link_edges(mask)


# ==========================================================
# 15. UNIFIED SEGMENTATION INTERFACE
# ==========================================================

METHODS = [
    "fixed",
    "otsu",
    "iterative",
    "adaptive_mean",
    "adaptive_gaussian",
    "local_std",
    "roberts",
    "prewitt",
    "sobel",
    "laplacian",
    "log",
    "canny",
    "points",
    "lines"
]


@pytest.mark.parametrize(
    "method",
    METHODS
)
def test_segment_binary_output(
    random_image,
    method
):

    result = segment(
        random_image,
        method
    )

    assert result.shape == random_image.shape

    assert result.dtype == np.uint8

    assert np.all(
        (result == 0) | (result == 1)
    )


@pytest.mark.parametrize(
    "method",
    [
        "fixed",
        "otsu",
        "iterative",
        "adaptive_mean",
        "adaptive_gaussian",
        "local_std"
    ]
)
def test_region_segmentation_accuracy(
    crack_image,
    method
):

    image, ground_truth = crack_image

    prediction = segment(
        image,
        method
    )

    score = iou(
        prediction,
        ground_truth
    )

    assert score == pytest.approx(1.0)


def test_unknown_segmentation_method(patch):

    with pytest.raises(ValueError):

        segment(
            patch,
            method="unknown"
        )


def test_invalid_image_dtype():

    image = np.ones(
        (10, 10),
        dtype=np.float64
    )

    with pytest.raises(ValueError):

        segment(image)


def test_invalid_image_dimensions():

    image = np.zeros(
        (10, 10, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        segment(image)

