
"""Classical frequency-domain image processing."""

import cv2
import numpy as np

from src.enhancement import validate_image, to_uint8


def direct_dft2_numpy(image):
    """Calculate the 2D DFT using Fourier matrices."""
    source = np.asarray(image, dtype=np.complex128)

    if source.ndim != 2 or source.size == 0:
        raise ValueError("Expected a nonempty 2D array.")

    rows, cols = source.shape

    if max(rows, cols) > 64:
        raise ValueError("Direct DFT is limited to small patches.")

    x = np.arange(rows)
    y = np.arange(cols)

    row_matrix = np.exp(
        -2j * np.pi * np.outer(x, x) / rows
    )

    col_matrix = np.exp(
        -2j * np.pi * np.outer(y, y) / cols
    )

    return row_matrix @ source @ col_matrix


def direct_idft2_numpy(spectrum):
    """Calculate the direct inverse 2D DFT."""
    source = np.asarray(spectrum, dtype=np.complex128)

    if source.ndim != 2 or source.size == 0:
        raise ValueError("Expected a nonempty 2D spectrum.")

    rows, cols = source.shape

    if max(rows, cols) > 64:
        raise ValueError("Direct IDFT is limited to small patches.")

    x = np.arange(rows)
    y = np.arange(cols)

    row_matrix = np.exp(
        2j * np.pi * np.outer(x, x) / rows
    )

    col_matrix = np.exp(
        2j * np.pi * np.outer(y, y) / cols
    )

    return (
        row_matrix @ source @ col_matrix
    ) / (rows * cols)


def dft_numpy(image, centered=True):
    """Calculate an efficient Fourier transform."""
    source = np.asarray(image)

    if source.ndim != 2 or source.size == 0:
        raise ValueError("Expected a nonempty 2D array.")

    spectrum = np.fft.fft2(source)

    if centered:
        spectrum = np.fft.fftshift(spectrum)

    return spectrum


def idft_numpy(spectrum, centered=True):
    """Reconstruct an image from Fourier coefficients."""
    source = np.asarray(spectrum)

    if source.ndim != 2 or source.size == 0:
        raise ValueError("Expected a nonempty 2D spectrum.")

    if centered:
        source = np.fft.ifftshift(source)

    return np.fft.ifft2(source)


def dft_opencv(image, centered=True):
    """OpenCV reference Fourier transform."""
    source = np.asarray(image, dtype=np.float64)

    if source.ndim != 2 or source.size == 0:
        raise ValueError("Expected a nonempty 2D array.")

    transformed = cv2.dft(
        source,
        flags=cv2.DFT_COMPLEX_OUTPUT
    )

    spectrum = (
        transformed[..., 0]
        + 1j * transformed[..., 1]
    )

    if centered:
        spectrum = np.fft.fftshift(spectrum)

    return spectrum


def idft_opencv(spectrum, centered=True):
    """OpenCV reference inverse Fourier transform."""
    source = np.asarray(spectrum, dtype=np.complex128)

    if source.ndim != 2 or source.size == 0:
        raise ValueError("Expected a nonempty 2D spectrum.")

    if centered:
        source = np.fft.ifftshift(source)

    channels = np.ascontiguousarray(
        np.stack(
            [source.real, source.imag],
            axis=-1
        ),
        dtype=np.float64
    )

    result = cv2.idft(
        channels,
        flags=cv2.DFT_SCALE | cv2.DFT_COMPLEX_OUTPUT
    )

    return result[..., 0] + 1j * result[..., 1]


def magnitude_spectrum(spectrum):
    """Calculate the logarithmic magnitude spectrum."""
    return np.log1p(np.abs(spectrum))


def spectrum_image(spectrum):
    """Convert the magnitude spectrum into a display image."""
    magnitude = magnitude_spectrum(spectrum)

    minimum = magnitude.min()
    maximum = magnitude.max()

    if maximum <= minimum:
        return np.zeros(
            magnitude.shape,
            dtype=np.uint8
        )

    normalized = (
        (magnitude - minimum)
        * 255.0
        / (maximum - minimum)
    )

    return to_uint8(normalized)


def distance_grid(shape):
    """Calculate distances from the centered DC component."""
    if len(shape) != 2 or min(shape) < 1:
        raise ValueError("Expected a valid 2D shape.")

    rows, cols = shape

    y = np.arange(rows) - rows // 2
    x = np.arange(cols) - cols // 2

    xx, yy = np.meshgrid(x, y)

    return np.hypot(xx, yy)


def validate_cutoff(cutoff):
    """Validate the cutoff frequency."""
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Cutoff must be finite and positive.")


def ideal_lowpass(shape, cutoff):
    """Construct an Ideal low-pass filter."""
    validate_cutoff(cutoff)

    distance = distance_grid(shape)

    return (distance <= cutoff).astype(np.float64)


def butterworth_lowpass(shape, cutoff, order=2):
    """Construct a Butterworth low-pass filter."""
    validate_cutoff(cutoff)

    if not isinstance(order, (int, np.integer)):
        raise ValueError("Order must be an integer.")

    if order < 1:
        raise ValueError("Order must be positive.")

    distance = distance_grid(shape)

    return 1.0 / (
        1.0 + (distance / cutoff) ** (2 * order)
    )


def gaussian_lowpass(shape, cutoff):
    """Construct a Gaussian low-pass filter."""
    validate_cutoff(cutoff)

    distance = distance_grid(shape)

    return np.exp(
        -(distance ** 2) / (2.0 * cutoff ** 2)
    )


def ideal_highpass(shape, cutoff):
    """Construct an Ideal high-pass filter."""
    return 1.0 - ideal_lowpass(shape, cutoff)


def butterworth_highpass(shape, cutoff, order=2):
    """Construct a Butterworth high-pass filter."""
    return 1.0 - butterworth_lowpass(
        shape, cutoff, order
    )


def gaussian_highpass(shape, cutoff):
    """Construct a Gaussian high-pass filter."""
    return 1.0 - gaussian_lowpass(shape, cutoff)


def make_filter(
    shape,
    filter_type="butterworth",
    pass_type="low",
    cutoff=40,
    order=2
):
    """Create the requested frequency filter."""
    if pass_type not in {"low", "high"}:
        raise ValueError("Pass type must be low or high.")

    if filter_type == "ideal":
        transfer = ideal_lowpass(shape, cutoff)

    elif filter_type == "butterworth":
        transfer = butterworth_lowpass(
            shape, cutoff, order
        )

    elif filter_type == "gaussian":
        transfer = gaussian_lowpass(shape, cutoff)

    else:
        raise ValueError(
            f"Unknown filter type: {filter_type}"
        )

    if pass_type == "high":
        transfer = 1.0 - transfer

    return transfer


def apply_transfer(image, transfer, pad=0):
    """Apply a frequency transfer function."""
    validate_image(image)

    if not isinstance(pad, (int, np.integer)) or pad < 0:
        raise ValueError("Padding must be a nonnegative integer.")

    source = image.astype(np.float64)

    if pad:
        source = np.pad(
            source,
            pad,
            mode="reflect"
        )

    transfer = np.asarray(
        transfer,
        dtype=np.float64
    )

    if source.shape != transfer.shape:
        raise ValueError(
            "Transfer function and padded image shapes differ."
        )

    original_spectrum = dft_numpy(source)

    filtered_spectrum = original_spectrum * transfer

    reconstructed = idft_numpy(filtered_spectrum)

    imaginary_error = float(
        np.max(np.abs(reconstructed.imag))
    )

    result = reconstructed.real

    if pad:
        result = result[pad:-pad, pad:-pad]

    return {
        "raw": result,
        "original_spectrum": original_spectrum,
        "filtered_spectrum": filtered_spectrum,
        "transfer": transfer,
        "imaginary_error": imaginary_error
    }


def frequency_filter(
    image,
    filter_type="butterworth",
    pass_type="low",
    cutoff=40,
    order=2,
    pad=32
):
    """Filter an image in the frequency domain."""
    validate_image(image)

    if not isinstance(pad, (int, np.integer)) or pad < 0:
        raise ValueError("Padding must be a nonnegative integer.")

    padded_shape = (
        image.shape[0] + 2 * pad,
        image.shape[1] + 2 * pad
    )

    transfer = make_filter(
        padded_shape,
        filter_type,
        pass_type,
        cutoff,
        order
    )

    result = apply_transfer(
        image,
        transfer,
        pad
    )

    if pass_type == "low":
        result["image"] = to_uint8(result["raw"])

    else:
        result["image"] = to_uint8(
            result["raw"] + 128.0
        )

    return result


def frequency_sharpen(
    image,
    filter_type="gaussian",
    cutoff=40,
    order=2,
    amount=0.5,
    pad=32
):
    """Sharpen using signed high-frequency details."""
    validate_image(image)

    if not np.isfinite(amount) or amount < 0:
        raise ValueError("Sharpening amount must be nonnegative.")

    highpass = frequency_filter(
        image,
        filter_type=filter_type,
        pass_type="high",
        cutoff=cutoff,
        order=order,
        pad=pad
    )

    sharpened = (
        image.astype(np.float64)
        + amount * highpass["raw"]
    )

    return to_uint8(sharpened)


def reconstruction_error(image):
    """Measure Fourier reconstruction accuracy."""
    spectrum = dft_numpy(image)

    reconstructed = idft_numpy(spectrum)

    difference = (
        image.astype(np.float64)
        - reconstructed.real
    )

    return {
        "max_absolute_error": float(
            np.max(np.abs(difference))
        ),
        "mean_squared_error": float(
            np.mean(difference ** 2)
        ),
        "max_imaginary_error": float(
            np.max(np.abs(reconstructed.imag))
        )
    }
