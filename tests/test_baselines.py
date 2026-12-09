
import numpy as np

from src.baselines import (
    fixed_threshold_numpy,
    fixed_threshold_opencv,
    otsu_threshold_numpy,
    otsu_threshold_opencv,
    morphological_opening,
    baseline_trivial,
    baseline_simple
)


def test_fixed_threshold_manual():
    image = np.array([
        [10, 50, 200],
        [127, 128, 255],
        [30, 100, 180]
    ], dtype=np.uint8)

    expected = np.array([
        [1, 1, 0],
        [1, 0, 0],
        [1, 1, 0]
    ], dtype=np.uint8)

    assert np.array_equal(
        fixed_threshold_numpy(image),
        expected
    )


def test_fixed_threshold_library():
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256, size=(100, 100), dtype=np.uint8
    )

    assert np.array_equal(
        fixed_threshold_numpy(image),
        fixed_threshold_opencv(image)
    )


def test_otsu_library():
    image = np.array([
        [10, 10, 10, 10],
        [10, 10, 10, 10],
        [200, 200, 200, 200],
        [200, 200, 200, 200]
    ], dtype=np.uint8)

    numpy_threshold, numpy_mask = otsu_threshold_numpy(image)

    cv_threshold, cv_mask = otsu_threshold_opencv(image)

    assert numpy_threshold == cv_threshold
    assert np.array_equal(numpy_mask, cv_mask)


def test_opening_removes_small_object():
    mask = np.zeros((9, 9), dtype=np.uint8)

    mask[1, 1] = 1
    mask[4:7, 4:7] = 1

    result = morphological_opening(mask)

    assert result[1, 1] == 0
    assert result.sum() == 9


def test_baseline_outputs():
    image = np.full((20, 20), 200, dtype=np.uint8)
    image[5:15, 8:12] = 20

    for baseline in [baseline_trivial, baseline_simple]:
        mask = baseline(image)

        assert mask.shape == image.shape
        assert set(np.unique(mask)).issubset({0, 1})
