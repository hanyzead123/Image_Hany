
"""End-to-end pipeline integration tests."""

import numpy as np
import pytest

from src.pipeline import (
    run_pipeline,
    load_pipeline_config
)


@pytest.fixture
def image():

    result = np.full(
        (128, 128),
        200,
        dtype=np.uint8
    )

    result[20:108, 60:68] = 40

    return result


@pytest.mark.parametrize(
    "method",
    [
        "baseline_1",
        "baseline_2",
        "pipeline_a",
        "pipeline_b",
        "pipeline_c"
    ]
)
def test_pipeline_output(image, method):

    result = run_pipeline(image, method)

    mask = result["mask"]

    assert mask.shape == image.shape
    assert mask.dtype == np.uint8

    assert np.all((mask == 0) | (mask == 1))

    assert 0 <= result["crack_percentage"] <= 100

    assert result["time_seconds"] >= 0

    assert result["measurements"]["crack_area_pixels"] == (
        int(mask.sum())
    )


@pytest.mark.parametrize(
    "method",
    ["pipeline_a", "pipeline_b", "pipeline_c"]
)
def test_deterministic_pipeline(image, method):

    first = run_pipeline(
        image,
        method,
        measure=False
    )

    second = run_pipeline(
        image,
        method,
        measure=False
    )

    np.testing.assert_array_equal(
        first["mask"],
        second["mask"]
    )


def test_intermediate_stages(image):

    result = run_pipeline(
        image,
        "pipeline_c",
        return_intermediate=True
    )

    assert "frequency_filter" in result["intermediate"]
    assert "morphology" in result["intermediate"]


def test_resize_restoration(image):

    config = load_pipeline_config()

    config["max_image_dimension"] = 64

    result = run_pipeline(
        image,
        "pipeline_a",
        config=config,
        return_intermediate=True
    )

    assert result["intermediate"]["resize"].shape == (64, 64)

    assert result["mask"].shape == image.shape


def test_unknown_pipeline(image):

    with pytest.raises(ValueError):

        run_pipeline(image, "unknown")


def test_invalid_image():

    with pytest.raises(ValueError):

        run_pipeline(
            np.zeros((10, 10, 3), dtype=np.uint8)
        )


def test_disable_measurement(image):

    result = run_pipeline(
        image,
        "pipeline_a",
        measure=False
    )

    assert "measurements" not in result
