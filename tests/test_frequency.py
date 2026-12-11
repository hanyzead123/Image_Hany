
"""Unit tests for frequency-domain image processing."""

import numpy as np
import pytest

from src.frequency import (
    direct_dft2_numpy,
    direct_idft2_numpy,
    dft_numpy,
    idft_numpy,
    dft_opencv,
    idft_opencv,
    magnitude_spectrum,
    spectrum_image,
    distance_grid,
    ideal_lowpass,
    butterworth_lowpass,
    gaussian_lowpass,
    ideal_highpass,
    butterworth_highpass,
    gaussian_highpass,
    make_filter,
    apply_transfer,
    frequency_filter,
    frequency_sharpen,
    reconstruction_error
)


@pytest.fixture
def image():
    rng = np.random.default_rng(42)

    return rng.integers(
        0, 256,
        size=(32, 40),
        dtype=np.uint8
    )


def test_direct_dft_manual():
    patch = np.arange(
        1, 10,
        dtype=np.float64
    ).reshape(3, 3)

    expected = np.array([
        [45, -4.5 + 2.598076211j, -4.5 - 2.598076211j],
        [-13.5 + 7.794228634j, 0, 0],
        [-13.5 - 7.794228634j, 0, 0]
    ])

    actual = direct_dft2_numpy(patch)

    assert np.allclose(
        actual,
        expected,
        atol=1e-8
    )


def test_direct_dft_matches_fft():
    patch = np.arange(25).reshape(5, 5)

    direct = direct_dft2_numpy(patch)

    efficient = dft_numpy(
        patch,
        centered=False
    )

    assert np.allclose(
        direct,
        efficient,
        atol=1e-8
    )


def test_direct_idft():
    patch = np.arange(9).reshape(3, 3)

    reconstructed = direct_idft2_numpy(
        direct_dft2_numpy(patch)
    )

    assert np.allclose(
        reconstructed,
        patch,
        atol=1e-8
    )


def test_direct_dft_size_limit():
    with pytest.raises(ValueError):
        direct_dft2_numpy(
            np.zeros((65, 65))
        )


@pytest.mark.parametrize("centered", [True, False])
def test_dft_opencv(image, centered):
    manual = dft_numpy(image, centered)
    reference = dft_opencv(image, centered)

    assert np.allclose(
        manual,
        reference,
        atol=1e-8
    )


@pytest.mark.parametrize("centered", [True, False])
def test_idft_opencv(image, centered):
    spectrum = dft_numpy(image, centered)

    manual = idft_numpy(spectrum, centered)
    reference = idft_opencv(spectrum, centered)

    assert np.allclose(
        manual,
        reference,
        atol=1e-8
    )


@pytest.mark.parametrize(
    "shape",
    [(31, 41), (32, 40), (31, 40)]
)
def test_fft_reconstruction(shape):
    rng = np.random.default_rng(42)

    image = rng.integers(
        0, 256,
        size=shape,
        dtype=np.uint8
    )

    reconstructed = idft_numpy(
        dft_numpy(image)
    )

    assert np.allclose(
        reconstructed.real,
        image,
        atol=1e-8
    )

    assert np.max(
        np.abs(reconstructed.imag)
    ) < 1e-8


def test_dc_component():
    image = np.full(
        (5, 5),
        10,
        dtype=np.uint8
    )

    spectrum = dft_numpy(image)

    assert np.isclose(
        spectrum[2, 2],
        250
    )

    spectrum[2, 2] = 0

    assert np.allclose(
        spectrum,
        0,
        atol=1e-8
    )


def test_distance_grid():
    distance = distance_grid((3, 3))

    expected = np.array([
        [np.sqrt(2), 1, np.sqrt(2)],
        [1, 0, 1],
        [np.sqrt(2), 1, np.sqrt(2)]
    ])

    assert np.allclose(
        distance,
        expected
    )


def test_ideal_manual():
    expected = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0]
    ])

    assert np.array_equal(
        ideal_lowpass((3, 3), 1),
        expected
    )


def test_butterworth_manual():
    transfer = butterworth_lowpass(
        (3, 3),
        cutoff=1,
        order=2
    )

    expected = np.array([
        [0.2, 0.5, 0.2],
        [0.5, 1.0, 0.5],
        [0.2, 0.5, 0.2]
    ])

    assert np.allclose(
        transfer,
        expected
    )


def test_gaussian_manual():
    transfer = gaussian_lowpass(
        (3, 3),
        cutoff=1
    )

    expected = np.array([
        [np.exp(-1), np.exp(-0.5), np.exp(-1)],
        [np.exp(-0.5), 1, np.exp(-0.5)],
        [np.exp(-1), np.exp(-0.5), np.exp(-1)]
    ])

    assert np.allclose(
        transfer,
        expected
    )


@pytest.mark.parametrize(
    "lowpass,highpass",
    [
        (ideal_lowpass, ideal_highpass),
        (butterworth_lowpass, butterworth_highpass),
        (gaussian_lowpass, gaussian_highpass)
    ]
)
def test_complementary_filters(lowpass, highpass):
    low = lowpass((31, 41), 10)
    high = highpass((31, 41), 10)

    assert np.allclose(
        low + high,
        1.0
    )


@pytest.mark.parametrize(
    "filter_type",
    ["ideal", "butterworth", "gaussian"]
)
@pytest.mark.parametrize("pass_type", ["low", "high"])
def test_transfer_range(filter_type, pass_type):
    transfer = make_filter(
        (32, 40),
        filter_type,
        pass_type,
        cutoff=10
    )

    assert transfer.shape == (32, 40)
    assert transfer.min() >= 0
    assert transfer.max() <= 1


@pytest.mark.parametrize(
    "filter_type",
    ["ideal", "butterworth", "gaussian"]
)
def test_constant_lowpass(filter_type):
    image = np.full(
        (32, 40),
        100,
        dtype=np.uint8
    )

    result = frequency_filter(
        image,
        filter_type,
        "low",
        cutoff=10,
        pad=8
    )

    assert np.array_equal(
        result["image"],
        image
    )


@pytest.mark.parametrize(
    "filter_type",
    ["ideal", "butterworth", "gaussian"]
)
def test_constant_highpass(filter_type):
    image = np.full(
        (32, 40),
        100,
        dtype=np.uint8
    )

    result = frequency_filter(
        image,
        filter_type,
        "high",
        cutoff=10,
        pad=8
    )

    assert np.allclose(
        result["raw"],
        0,
        atol=1e-8
    )


def test_identity_transfer(image):
    transfer = np.ones(image.shape)

    result = apply_transfer(
        image,
        transfer
    )

    assert np.allclose(
        result["raw"],
        image,
        atol=1e-8
    )


def test_transfer_shape_mismatch(image):
    with pytest.raises(ValueError):
        apply_transfer(
            image,
            np.ones((3, 3))
        )


def test_spectrum_output(image):
    spectrum = dft_numpy(image)

    magnitude = magnitude_spectrum(spectrum)
    display = spectrum_image(spectrum)

    assert magnitude.shape == image.shape
    assert np.all(magnitude >= 0)
    assert display.shape == image.shape
    assert display.dtype == np.uint8


@pytest.mark.parametrize(
    "filter_type",
    ["ideal", "butterworth", "gaussian"]
)
def test_filter_output(image, filter_type):
    result = frequency_filter(
        image,
        filter_type,
        cutoff=10,
        pad=8
    )

    assert result["image"].shape == image.shape
    assert result["image"].dtype == np.uint8
    assert result["raw"].dtype == np.float64
    assert result["imaginary_error"] < 1e-8


def test_low_high_reconstruction(image):
    low = frequency_filter(
        image,
        "gaussian",
        "low",
        cutoff=10,
        pad=8
    )

    high = frequency_filter(
        image,
        "gaussian",
        "high",
        cutoff=10,
        pad=8
    )

    assert np.allclose(
        low["raw"] + high["raw"],
        image,
        atol=1e-8
    )


def test_sharpen_identity(image):
    result = frequency_sharpen(
        image,
        amount=0
    )

    assert np.array_equal(
        result,
        image
    )


def test_sharpen_output(image):
    result = frequency_sharpen(
        image,
        cutoff=10,
        amount=0.5
    )

    assert result.shape == image.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "cutoff",
    [0, -1, np.inf, np.nan]
)
def test_invalid_cutoff(cutoff):
    with pytest.raises(ValueError):
        gaussian_lowpass(
            (5, 5),
            cutoff
        )


def test_invalid_order():
    with pytest.raises(ValueError):
        butterworth_lowpass(
            (5, 5),
            cutoff=2,
            order=0
        )


def test_invalid_filter_type():
    with pytest.raises(ValueError):
        make_filter(
            (5, 5),
            filter_type="unknown"
        )


def test_invalid_pass_type():
    with pytest.raises(ValueError):
        make_filter(
            (5, 5),
            pass_type="unknown"
        )


def test_reconstruction_error(image):
    result = reconstruction_error(image)

    assert result["max_absolute_error"] < 1e-8
    assert result["mean_squared_error"] < 1e-16
    assert result["max_imaginary_error"] < 1e-8
