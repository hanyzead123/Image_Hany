
"""Frequency-domain experiments for concrete crack detection."""

import argparse
import json
import uuid

from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import load_image, load_mask
from src.metrics import mse, psnr, iou

from src.frequency import (
    dft_numpy,
    dft_opencv,
    idft_numpy,
    idft_opencv,
    magnitude_spectrum,
    frequency_filter,
    frequency_sharpen,
    reconstruction_error
)


# ==========================================================
# CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

FIGURES = ROOT / "experiments/figures/milestone3/frequency"
RESULTS = ROOT / "experiments/results/milestone3/frequency"

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_SIDE = 1024
CUTOFFS = [20, 40, 80]
ORDERS = [1, 2, 4]
FILTERS = ["ideal", "butterworth", "gaussian"]
PAD = 32
THRESHOLD = 127


# ==========================================================
# DATA LOADING
# ==========================================================

def resolve_path(path):
    """Resolve dataset paths relative to the project."""
    path = Path(path)

    if path.is_absolute():
        return path

    return ROOT / path


def select_images():
    """Select three reproducible development images."""
    development = pd.read_csv(
        ROOT / "data/processed/development.csv",
        dtype={"image_id": str}
    )

    normalized_ids = development["image_id"].str.zfill(3)

    selected = []

    for image_id in ["025", "109"]:
        matches = development.index[
            normalized_ids == image_id
        ].tolist()

        if matches:
            selected.append(matches[0])

    remaining = development.drop(index=selected)

    additional = remaining.sample(
        n=3 - len(selected),
        random_state=SEED
    )

    selected.extend(additional.index.tolist())

    return development.loc[selected].reset_index(drop=True)


def resize_image(image):
    """Resize while preserving the aspect ratio."""
    height, width = image.shape

    scale = min(
        1.0,
        MAX_SIDE / max(height, width)
    )

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


# ==========================================================
# CONTROLLED NOISE
# ==========================================================

def gaussian_noise(image, sigma=15):
    """Add reproducible Gaussian noise."""
    rng = np.random.default_rng(SEED)

    noise = rng.normal(
        0,
        sigma,
        image.shape
    )

    noisy = image.astype(np.float64) + noise

    return np.clip(
        np.rint(noisy), 0, 255
    ).astype(np.uint8)


def salt_pepper_noise(image, amount=0.03):
    """Add reproducible salt-and-pepper noise."""
    rng = np.random.default_rng(SEED)

    output = image.copy()

    count = round(amount * image.size)

    indices = rng.choice(
        image.size,
        size=count,
        replace=False
    )

    flat = output.ravel()

    half = count // 2

    flat[indices[:half]] = 0
    flat[indices[half:]] = 255

    return output


# ==========================================================
# EVALUATION
# ==========================================================

def segmentation_iou(image, ground_truth):
    """Calculate IoU at the original mask resolution."""
    prediction = (
        image <= THRESHOLD
    ).astype(np.uint8)

    height, width = ground_truth.shape

    prediction = cv2.resize(
        prediction,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    return float(iou(prediction, ground_truth))


def timed_call(function):
    """Execute a function and measure its runtime."""
    start = perf_counter()

    output = function()

    elapsed = perf_counter() - start

    return output, elapsed


def save_grid(images, filename, columns=4):
    """Save a comparison grid."""
    rows = int(np.ceil(len(images) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 4, rows * 3.5),
        squeeze=False
    )

    for ax in axes.ravel():
        ax.axis("off")

    for ax, (title, image) in zip(
        axes.ravel(),
        images.items()
    ):
        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(title, fontsize=10)

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# EXPERIMENT 1: FOURIER VERIFICATION
# ==========================================================

def verify_fourier(image, image_id):
    """Compare NumPy and OpenCV Fourier transforms."""
    numpy_dft = dft_numpy(image)
    opencv_dft = dft_opencv(image)

    numpy_inverse = idft_numpy(numpy_dft)
    opencv_inverse = idft_opencv(numpy_dft)

    errors = reconstruction_error(image)

    result = {
        "image_id": image_id,
        "dft_max_difference": float(
            np.max(np.abs(numpy_dft - opencv_dft))
        ),
        "idft_max_difference": float(
            np.max(
                np.abs(numpy_inverse - opencv_inverse)
            )
        ),
        **errors
    }

    np.testing.assert_allclose(
        numpy_dft,
        opencv_dft,
        rtol=1e-8,
        atol=1e-6
    )

    np.testing.assert_allclose(
        numpy_inverse.real,
        image,
        atol=1e-8
    )

    return result


# ==========================================================
# EXPERIMENT 2: LOW-PASS FILTERS
# ==========================================================

def compare_lowpass(image, ground_truth, image_id):
    """Compare spatial and frequency-domain restoration."""
    records = []

    noise_cases = [
        ("gaussian", 15, gaussian_noise(image)),
        ("salt_pepper", 0.03, salt_pepper_noise(image))
    ]

    for noise_type, noise_level, noisy in noise_cases:

        outputs = {
            "Original reference": image,
            "Noisy input": noisy
        }

        def record(method, restored, elapsed,
                   cutoff=None, order=None):

            score = float(psnr(image, restored))

            records.append({
                "image_id": image_id,
                "noise_type": noise_type,
                "noise_level": noise_level,
                "method": method,
                "cutoff": cutoff,
                "order": order,
                "seed": SEED,
                "mse": float(mse(image, restored)),
                "psnr": score,
                "iou": segmentation_iou(
                    restored, ground_truth
                ),
                "time_seconds": elapsed
            })

            return score

        record("no_filter", noisy, 0.0)

        spatial_methods = {
            "spatial_mean": lambda: cv2.blur(
                noisy, (3, 3)
            ),
            "spatial_gaussian": lambda: cv2.GaussianBlur(
                noisy, (3, 3), 1.0
            ),
            "spatial_median": lambda: cv2.medianBlur(
                noisy, 3
            )
        }

        for method, function in spatial_methods.items():

            restored, elapsed = timed_call(function)

            score = record(
                method, restored, elapsed
            )

            outputs[
                f"{method}\nPSNR={score:.2f}"
            ] = restored

        for filter_type in FILTERS:
            for cutoff in CUTOFFS:

                result, elapsed = timed_call(
                    lambda: frequency_filter(
                        noisy,
                        filter_type=filter_type,
                        pass_type="low",
                        cutoff=cutoff,
                        order=2,
                        pad=PAD
                    )
                )

                restored = result["image"]

                score = record(
                    f"frequency_{filter_type}",
                    restored,
                    elapsed,
                    cutoff,
                    2 if filter_type == "butterworth"
                    else None
                )

                outputs[
                    f"{filter_type}, D0={cutoff}\n"
                    f"PSNR={score:.2f}"
                ] = restored

        save_grid(
            outputs,
            f"{image_id}_lowpass_{noise_type}.png"
        )

    return records


# ==========================================================
# EXPERIMENT 3: HIGH-PASS AND SHARPENING
# ==========================================================

def compare_highpass(image, ground_truth, image_id):
    """Compare high-pass details and sharpening."""
    records = []

    baseline_iou = segmentation_iou(
        image, ground_truth
    )

    records.append({
        "image_id": image_id,
        "method": "no_sharpening",
        "cutoff": None,
        "amount": 0,
        "iou": baseline_iou,
        "time_seconds": 0.0
    })

    details = {
        "Original": image
    }

    sharpened_images = {
        f"Original\nIoU={baseline_iou:.3f}": image
    }

    for filter_type in FILTERS:
        for cutoff in CUTOFFS:

            result = frequency_filter(
                image,
                filter_type=filter_type,
                pass_type="high",
                cutoff=cutoff,
                order=2,
                pad=PAD
            )

            details[
                f"{filter_type}, D0={cutoff}"
            ] = result["image"]

            sharpened, elapsed = timed_call(
                lambda: frequency_sharpen(
                    image,
                    filter_type=filter_type,
                    cutoff=cutoff,
                    order=2,
                    amount=0.5,
                    pad=PAD
                )
            )

            score = segmentation_iou(
                sharpened,
                ground_truth
            )

            records.append({
                "image_id": image_id,
                "method": filter_type,
                "cutoff": cutoff,
                "amount": 0.5,
                "iou": score,
                "time_seconds": elapsed
            })

            sharpened_images[
                f"{filter_type}, D0={cutoff}\n"
                f"IoU={score:.3f}"
            ] = sharpened

    save_grid(
        details,
        f"{image_id}_highpass.png"
    )

    save_grid(
        sharpened_images,
        f"{image_id}_sharpening.png"
    )

    return records


# ==========================================================
# EXPERIMENT 4: BUTTERWORTH ORDER
# ==========================================================

def compare_orders(image, ground_truth, image_id):
    """Compare Butterworth filter orders."""
    records = []

    noisy = gaussian_noise(image)

    outputs = {
        "Original reference": image,
        "Noisy input": noisy
    }

    for order in ORDERS:

        result, elapsed = timed_call(
            lambda: frequency_filter(
                noisy,
                filter_type="butterworth",
                pass_type="low",
                cutoff=40,
                order=order,
                pad=PAD
            )
        )

        restored = result["image"]

        score = float(psnr(image, restored))

        records.append({
            "image_id": image_id,
            "method": "butterworth",
            "noise_type": "gaussian",
            "noise_level": 15,
            "cutoff": 40,
            "order": order,
            "seed": SEED,
            "mse": float(mse(image, restored)),
            "psnr": score,
            "iou": segmentation_iou(
                restored, ground_truth
            ),
            "time_seconds": elapsed
        })

        outputs[
            f"Order={order}\nPSNR={score:.2f}"
        ] = restored

    save_grid(
        outputs,
        f"{image_id}_butterworth_orders.png"
    )

    return records


# ==========================================================
# EXPERIMENT 5: FREQUENCY SPECTRA
# ==========================================================

def compare_spectra(image, image_id):
    """Visualize spectra before and after filtering."""
    fig, axes = plt.subplots(
        3, 3,
        figsize=(13, 12)
    )

    for index, filter_type in enumerate(FILTERS):

        result = frequency_filter(
            image,
            filter_type=filter_type,
            pass_type="low",
            cutoff=40,
            order=2,
            pad=PAD
        )

        before = magnitude_spectrum(
            result["original_spectrum"]
        )

        after = magnitude_spectrum(
            result["filtered_spectrum"]
        )

        vmax = before.max()

        axes[index, 0].imshow(
            before,
            cmap="gray",
            vmin=0,
            vmax=vmax
        )

        axes[index, 0].set_title(
            f"{filter_type}: before"
        )

        axes[index, 1].imshow(
            result["transfer"],
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[index, 1].set_title(
            "Transfer function"
        )

        axes[index, 2].imshow(
            after,
            cmap="gray",
            vmin=0,
            vmax=vmax
        )

        axes[index, 2].set_title(
            "Filtered spectrum"
        )

    for ax in axes.ravel():
        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{image_id}_frequency_spectra.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================================
# EXPERIMENT 6: RINGING ARTIFACTS
# ==========================================================

def ringing_experiment():
    """Measure overshoot around a synthetic step edge."""
    image = np.zeros(
        (256, 256),
        dtype=np.uint8
    )

    image[:, 128:] = 255

    records = []

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.plot(
        image[128],
        label="Original step",
        linestyle="--",
        color="black"
    )

    outputs = {
        "Original step edge": image
    }

    for filter_type in FILTERS:

        result = frequency_filter(
            image,
            filter_type=filter_type,
            pass_type="low",
            cutoff=20,
            order=2,
            pad=PAD
        )

        raw = result["raw"]

        profile = raw[128]

        overshoot = max(
            0.0,
            float(profile.max() - 255)
        )

        undershoot = max(
            0.0,
            float(-profile.min())
        )

        records.append({
            "method": filter_type,
            "cutoff": 20,
            "order": 2 if filter_type == "butterworth"
            else None,
            "overshoot": overshoot,
            "undershoot": undershoot,
            "total_ringing": overshoot + undershoot
        })

        ax.plot(
            profile,
            label=filter_type
        )

        outputs[filter_type] = result["image"]

    ax.set_title("Frequency filter ringing comparison")
    ax.set_xlabel("Pixel position")
    ax.set_ylabel("Raw intensity")
    ax.set_xlim(90, 165)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "ringing_profiles.png",
        dpi=150
    )

    plt.close(fig)

    save_grid(
        outputs,
        "ringing_comparison.png"
    )

    return records


# ==========================================================
# EXPERIMENT LOGGING
# ==========================================================

def log_experiments(dataframe, author, stage):
    """Append measured development experiments to the log."""
    path = ROOT / "experiments/experiment_log.csv"

    entries = []

    for row in dataframe.to_dict("records"):

        parameters = {
            key: value
            for key, value in row.items()
            if key not in {
                "mse", "psnr", "iou", "time_seconds"
            }
            and pd.notna(value)
        }

        entries.append({
            "run_id": str(uuid.uuid4()),
            "date": datetime.now().isoformat(
                timespec="seconds"
            ),
            "author": author,
            "pipeline": "frequency_experiment",
            "stage": stage,
            "method": row["method"],
            "parameters": json.dumps(
                parameters,
                default=str
            ),
            "random_seed": SEED,
            "processing_time": row.get(
                "time_seconds", 0
            ),
            "development_metric": json.dumps({
                key: row[key]
                for key in ["mse", "psnr", "iou"]
                if key in row
            })
        })

    new_log = pd.DataFrame(entries)

    if path.exists():

        existing = pd.read_csv(path)

        # Align the new entries with the existing log.
        combined = pd.concat(
            [existing, new_log],
            ignore_index=True
        )

    else:
        combined = new_log

    combined.to_csv(
        path,
        index=False
    )


# ==========================================================
# SUMMARIES AND PLOTS
# ==========================================================

def save_summaries(lowpass, highpass, orders):

    low_summary = lowpass.groupby(
        ["noise_type", "method", "cutoff"],
        dropna=False
    ).agg(
        mean_mse=("mse", "mean"),
        mean_psnr=("psnr", "mean"),
        mean_iou=("iou", "mean"),
        mean_time_seconds=("time_seconds", "mean")
    ).reset_index()

    low_summary.to_csv(
        RESULTS / "lowpass_summary.csv",
        index=False
    )

    high_summary = highpass.groupby(
        ["method", "cutoff"],
        dropna=False
    ).agg(
        mean_iou=("iou", "mean"),
        mean_time_seconds=("time_seconds", "mean")
    ).reset_index()

    high_summary.to_csv(
        RESULTS / "highpass_summary.csv",
        index=False
    )

    order_summary = orders.groupby(
        "order"
    ).agg(
        mean_mse=("mse", "mean"),
        mean_psnr=("psnr", "mean"),
        mean_iou=("iou", "mean")
    ).reset_index()

    order_summary.to_csv(
        RESULTS / "butterworth_summary.csv",
        index=False
    )

    for noise_type in ["gaussian", "salt_pepper"]:

        subset = low_summary[
            low_summary["noise_type"] == noise_type
        ].sort_values(
            "mean_psnr",
            ascending=True
        )

        labels = [
            f"{row.method} D0={row.cutoff:g}"
            if pd.notna(row.cutoff)
            else row.method
            for row in subset.itertuples()
        ]

        fig, ax = plt.subplots(
            figsize=(11, 7)
        )

        ax.barh(
            labels,
            subset["mean_psnr"]
        )

        ax.set_xlabel("Mean PSNR (dB)")
        ax.set_title(
            f"Restoration comparison: {noise_type}"
        )

        fig.tight_layout()

        fig.savefig(
            FIGURES / f"psnr_{noise_type}.png",
            dpi=150
        )

        plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.plot(
        order_summary["order"],
        order_summary["mean_psnr"],
        marker="o"
    )

    ax.set_xticks(ORDERS)
    ax.set_xlabel("Butterworth order")
    ax.set_ylabel("Mean PSNR (dB)")
    ax.set_title("Butterworth order comparison")
    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "butterworth_order_summary.png",
        dpi=150
    )

    plt.close(fig)

    print("\nLOW-PASS SUMMARY")
    print(
        low_summary.sort_values(
            ["noise_type", "mean_psnr"],
            ascending=[True, False]
        ).to_string(index=False)
    )

    print("\nHIGH-PASS SHARPENING SUMMARY")
    print(
        high_summary.sort_values(
            "mean_iou",
            ascending=False
        ).to_string(index=False)
    )

    print("\nBUTTERWORTH ORDER SUMMARY")
    print(order_summary.to_string(index=False))


# ==========================================================
# MAIN EXECUTION
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--author",
        default="Hany Ziad Abdelaal"
    )

    args = parser.parse_args()

    start = perf_counter()

    selected = select_images()

    selected.to_csv(
        RESULTS / "selected_images.csv",
        index=False
    )

    print("=" * 65)
    print("MILESTONE 3 - FREQUENCY DOMAIN EXPERIMENTS")
    print("=" * 65)

    print(
        "Selected development images:",
        selected["image_id"].tolist()
    )

    verification_records = []
    lowpass_records = []
    highpass_records = []
    order_records = []

    for row in selected.itertuples():

        image_id = str(row.image_id).zfill(3)

        print(f"\nProcessing image {image_id}...")

        original = load_image(
            resolve_path(row.image_path)
        )

        ground_truth = load_mask(
            resolve_path(row.mask_path)
        )

        image = resize_image(original)

        print("Original shape:", original.shape)
        print("Processing shape:", image.shape)

        verification_records.append(
            verify_fourier(image, image_id)
        )

        print("Fourier verification completed.")

        lowpass_records.extend(
            compare_lowpass(
                image, ground_truth, image_id
            )
        )

        print("Low-pass experiments completed.")

        highpass_records.extend(
            compare_highpass(
                image, ground_truth, image_id
            )
        )

        print("High-pass experiments completed.")

        order_records.extend(
            compare_orders(
                image, ground_truth, image_id
            )
        )

        print("Butterworth experiments completed.")

        compare_spectra(image, image_id)

        print("Frequency spectra saved.")

    verification = pd.DataFrame(
        verification_records
    )

    lowpass = pd.DataFrame(
        lowpass_records
    )

    highpass = pd.DataFrame(
        highpass_records
    )

    orders = pd.DataFrame(
        order_records
    )

    ringing = pd.DataFrame(
        ringing_experiment()
    )

    verification.to_csv(
        RESULTS / "fourier_verification.csv",
        index=False
    )

    lowpass.to_csv(
        RESULTS / "lowpass_results.csv",
        index=False
    )

    highpass.to_csv(
        RESULTS / "highpass_results.csv",
        index=False
    )

    orders.to_csv(
        RESULTS / "butterworth_results.csv",
        index=False
    )

    ringing.to_csv(
        RESULTS / "ringing_results.csv",
        index=False
    )

    save_summaries(
        lowpass,
        highpass,
        orders
    )

    log_experiments(
        lowpass,
        args.author,
        "frequency_lowpass"
    )

    log_experiments(
        highpass,
        args.author,
        "frequency_highpass"
    )

    log_experiments(
        orders,
        args.author,
        "butterworth_order"
    )

    print("\nFOURIER VERIFICATION")
    print(verification.to_string(index=False))

    print("\nRINGING RESULTS")
    print(ringing.to_string(index=False))

    elapsed = perf_counter() - start

    print("\n" + "=" * 65)
    print("EXPERIMENTS COMPLETED")
    print("=" * 65)

    print("Development images:", len(selected))
    print("Fourier verifications:", len(verification))
    print("Low-pass evaluations:", len(lowpass))
    print("High-pass evaluations:", len(highpass))
    print("Butterworth evaluations:", len(orders))
    print("Ringing evaluations:", len(ringing))
    print(f"Total runtime: {elapsed:.2f} seconds")
    print("Results directory:", RESULTS)
    print("Figures directory:", FIGURES)


if __name__ == "__main__":
    main()
