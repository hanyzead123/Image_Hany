
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import (
    load_image,
    load_mask,
    load_config,
    gaussian_noise,
    salt_pepper_noise
)

from src.metrics import mse, psnr, iou


OUTPUT = Path("experiments/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)


def save_figure(fig, name):
    """Save and close a Matplotlib figure."""
    fig.tight_layout()
    fig.savefig(OUTPUT / name, dpi=180)
    plt.close(fig)


def fourier_spectrum(image):
    """Calculate centered log-magnitude Fourier spectrum."""
    transform = np.fft.fft2(image)
    centered = np.fft.fftshift(transform)

    return np.log1p(np.abs(centered))


def analyze_statistics(manifest):
    """Calculate development-set image characteristics."""
    records = []

    for row in manifest.itertuples():
        image = load_image(row.image_path)

        background = cv2.GaussianBlur(
            image.astype(np.float32),
            (0, 0),
            sigmaX=20
        )

        records.append({
            "image_id": row.image_id,
            "image_path": row.image_path,
            "mask_path": row.mask_path,
            "width": image.shape[1],
            "height": image.shape[0],
            "dtype": str(image.dtype),
            "minimum": int(image.min()),
            "maximum": int(image.max()),
            "mean_intensity": float(image.mean()),
            "contrast_std": float(image.std()),
            "illumination_variation": float(background.std()),
            "laplacian_variance": float(
                cv2.Laplacian(image, cv2.CV_64F).var()
            )
        })

    return pd.DataFrame(records)


def histogram_analysis(image, name):
    """Plot the image and its intensity histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original grayscale image")
    axes[0].axis("off")

    axes[1].hist(
        image.ravel(),
        bins=256,
        range=(0, 256),
        color="gray"
    )

    axes[1].set_title("Intensity histogram")
    axes[1].set_xlabel("Intensity")
    axes[1].set_ylabel("Pixel count")

    save_figure(fig, f"histogram_{name}.png")


def frequency_analysis(image, name):
    """Plot the original image and its Fourier spectrum."""
    spectrum = fourier_spectrum(image)

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original image")

    axes[1].imshow(spectrum, cmap="gray")
    axes[1].set_title("Centered log-magnitude spectrum")

    for axis in axes:
        axis.axis("off")

    save_figure(fig, f"frequency_{name}.png")


def threshold_mask(image):
    """Use a fixed threshold for the resolution studies."""
    return (image <= 127).astype(np.uint8)


def resolution_study(image, mask):
    """Compare reduced spatial resolutions."""
    height, width = image.shape

    scales = [1.0, 0.5, 0.25, 0.125]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    results = []

    for axis, scale in zip(axes, scales):
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        reduced = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        restored = cv2.resize(
            reduced,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        score = iou(threshold_mask(restored), mask)

        axis.imshow(restored, cmap="gray", vmin=0, vmax=255)
        axis.set_title(
            f"{new_width} x {new_height}\nIoU: {score:.3f}"
        )
        axis.axis("off")

        results.append({
            "scale": scale,
            "width": new_width,
            "height": new_height,
            "iou": score
        })

    save_figure(fig, "resolution_study.png")

    return pd.DataFrame(results)


def quantize_image(image, levels):
    """Reduce the number of grayscale intensity levels."""
    normalized = image.astype(np.float64) / 255

    quantized = np.round(
        normalized * (levels - 1)
    ) / (levels - 1)

    return np.round(quantized * 255).astype(np.uint8)


def gray_level_study(image, mask):
    """Compare images at different intensity resolutions."""
    levels_list = [256, 64, 16, 4, 2]

    fig, axes = plt.subplots(1, 5, figsize=(18, 4))

    results = []

    for axis, levels in zip(axes, levels_list):
        quantized = quantize_image(image, levels)

        score = iou(threshold_mask(quantized), mask)

        axis.imshow(
            quantized, cmap="gray", vmin=0, vmax=255
        )

        axis.set_title(f"{levels} levels\nIoU: {score:.3f}")
        axis.axis("off")

        results.append({
            "gray_levels": levels,
            "iou": score
        })

    save_figure(fig, "gray_level_study.png")

    return pd.DataFrame(results)


def noise_analysis(image, config):
    """Generate two noise types at three levels each."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))

    records = []

    for row in range(2):
        axes[row, 0].imshow(image, cmap="gray")
        axes[row, 0].set_title("Reference image")

    for index, std in enumerate(config["gaussian_noise_std"]):
        noisy = gaussian_noise(image, std, config["random_seed"])

        axes[0, index + 1].imshow(
            noisy, cmap="gray", vmin=0, vmax=255
        )

        axes[0, index + 1].set_title(
            f"Gaussian std={std}\nPSNR={psnr(image, noisy):.2f}"
        )

        records.append({
            "noise_type": "gaussian",
            "level": std,
            "seed": config["random_seed"],
            "mse": mse(image, noisy),
            "psnr": psnr(image, noisy)
        })

    for index, amount in enumerate(config["salt_pepper_amount"]):
        noisy = salt_pepper_noise(
            image, amount, config["random_seed"]
        )

        axes[1, index + 1].imshow(
            noisy, cmap="gray", vmin=0, vmax=255
        )

        axes[1, index + 1].set_title(
            f"Salt & pepper {amount:.0%}\n"
            f"PSNR={psnr(image, noisy):.2f}"
        )

        records.append({
            "noise_type": "salt_pepper",
            "level": amount,
            "seed": config["random_seed"],
            "mse": mse(image, noisy),
            "psnr": psnr(image, noisy)
        })

    for axis in axes.ravel():
        axis.axis("off")

    save_figure(fig, "controlled_noise.png")

    return pd.DataFrame(records)


def ground_truth_analysis(image, mask):
    """Visualize the original image and its reference mask."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original")

    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")

    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    overlay[mask == 1] = [255, 0, 0]

    axes[2].imshow(overlay)
    axes[2].set_title("Crack overlay")

    for axis in axes:
        axis.axis("off")

    save_figure(fig, "ground_truth_overlay.png")


def main():
    config = load_config()

    development = pd.read_csv(
        "data/processed/development.csv"
    )

    results_directory = Path("experiments/results")
    results_directory.mkdir(parents=True, exist_ok=True)

    statistics = analyze_statistics(development)

    statistics.to_csv(
        results_directory / "image_statistics.csv",
        index=False
    )

    median_contrast = statistics["contrast_std"].median()

    typical_index = (
        statistics["contrast_std"] - median_contrast
    ).abs().idxmin()

    typical = statistics.loc[typical_index]

    difficult = statistics.loc[
        statistics["contrast_std"].idxmin()
    ]

    typical_image = load_image(typical["image_path"])
    difficult_image = load_image(difficult["image_path"])

    mask = load_mask(
        typical["mask_path"],
        config["mask_foreground"]
    )

    histogram_analysis(typical_image, "typical")
    histogram_analysis(difficult_image, "low_contrast")

    frequency_analysis(typical_image, "typical")
    frequency_analysis(difficult_image, "low_contrast")

    ground_truth_analysis(typical_image, mask)

    resolution_study(typical_image, mask).to_csv(
        results_directory / "resolution_study.csv",
        index=False
    )

    gray_level_study(typical_image, mask).to_csv(
        results_directory / "gray_level_study.csv",
        index=False
    )

    noise_analysis(typical_image, config).to_csv(
        results_directory / "noise_study.csv",
        index=False
    )

    print("IMAGE ANALYSIS COMPLETED")
    print(f"Development images analyzed: {len(statistics)}")
    print(f"Typical image: {typical['image_id']}")
    print(f"Low-contrast image: {difficult['image_id']}")
    print("Figures saved in experiments/figures")
    print("Statistics saved in experiments/results")


if __name__ == "__main__":
    main()
