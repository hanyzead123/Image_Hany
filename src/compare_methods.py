
"""Compare enhancement and restoration on a development image."""

from pathlib import Path
from time import perf_counter
from datetime import datetime
import json
import uuid

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import load_image
from src.metrics import mse, psnr

from src.enhancement import (
    negative_numpy,
    log_transform,
    gamma_numpy,
    contrast_stretch,
    histogram_equalization_numpy,
    clahe,
    mean_filter_opencv,
    gaussian_filter,
    median_filter,
    laplacian_sharpen,
    gradient_sharpen,
    illumination_correction,
    resize_for_processing
)

from src.restoration import (
    add_gaussian_noise,
    add_salt_pepper_noise,
    restoration_methods
)


ROOT = Path(__file__).resolve().parents[1]

FIGURES = ROOT / "experiments/figures/milestone3"
RESULTS = ROOT / "experiments/results/milestone3"

FIGURES.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def load_settings():
    path = ROOT / "configs/milestone3.json"

    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def save_grid(images, filename, columns=4):
    rows = int(np.ceil(len(images) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 4, rows * 4),
        squeeze=False
    )

    for ax in axes.ravel():
        ax.axis("off")

    for ax, (name, image) in zip(
        axes.ravel(),
        images.items()
    ):
        ax.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(name, fontsize=10)

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def select_development_image():
    development = pd.read_csv(
        ROOT / "data/processed/development.csv",
        dtype={"image_id": str}
    )

    selected = development[
        development["image_id"].str.zfill(3) == "025"
    ]

    if selected.empty:
        selected = development.iloc[[0]]

    row = selected.iloc[0]

    image_path = Path(row["image_path"])

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    image = load_image(image_path)

    return str(row["image_id"]), image


def compare_enhancement(image, config, image_id):
    settings = config["enhancement"]

    methods = {
        "Negative": negative_numpy,
        "Log": log_transform,
        "Gamma": lambda x: gamma_numpy(
            x, settings["gamma"]
        ),
        "Contrast stretch": lambda x: contrast_stretch(
            x,
            settings["contrast_low_percentile"],
            settings["contrast_high_percentile"]
        ),
        "Histogram equalization": histogram_equalization_numpy,
        "CLAHE": lambda x: clahe(
            x,
            settings["clahe_clip_limit"],
            settings["clahe_grid_size"]
        ),
        "Mean": mean_filter_opencv,
        "Gaussian": gaussian_filter,
        "Median": median_filter,
        "Laplacian sharpening": laplacian_sharpen,
        "Gradient sharpening": gradient_sharpen,
        "Illumination correction": illumination_correction
    }

    outputs = {"Original": image}
    records = []

    for name, method in methods.items():
        start = perf_counter()
        result = method(image)
        elapsed = perf_counter() - start

        outputs[name] = result

        records.append({
            "image_id": image_id,
            "method": name,
            "minimum": int(result.min()),
            "maximum": int(result.max()),
            "mean_intensity": float(result.mean()),
            "contrast_std": float(result.std()),
            "time_seconds": elapsed
        })

        print(f"Enhancement: {name} completed")

    pd.DataFrame(records).to_csv(
        RESULTS / "enhancement_comparison.csv",
        index=False
    )

    save_grid(
        outputs,
        "enhancement_comparison.png"
    )


def compare_restoration(image, config, image_id):
    seed = config["random_seed"]

    settings = config["restoration"]

    methods = restoration_methods(
        settings["kernel_size"],
        settings["gaussian_sigma"],
        settings["alpha_trim"]
    )

    noise_cases = []

    for sigma in config["experiments"]["gaussian_noise_std"]:
        noise_cases.append((
            "gaussian",
            sigma,
            add_gaussian_noise(image, sigma, seed)
        ))

    for amount in config["experiments"]["salt_pepper_amount"]:
        noise_cases.append((
            "salt_pepper",
            amount,
            add_salt_pepper_noise(image, amount, seed)
        ))

    records = []

    for noise_type, level, noisy in noise_cases:
        outputs = {
            "Original reference": image,
            "Noisy input": noisy
        }

        records.append({
            "image_id": image_id,
            "noise_type": noise_type,
            "noise_level": level,
            "method": "no_filter",
            "seed": seed,
            "mse": mse(image, noisy),
            "psnr": psnr(image, noisy),
            "time_seconds": 0.0
        })

        for name, method in methods.items():
            start = perf_counter()
            restored = method(noisy)
            elapsed = perf_counter() - start

            score = psnr(image, restored)

            records.append({
                "image_id": image_id,
                "noise_type": noise_type,
                "noise_level": level,
                "method": name,
                "seed": seed,
                "mse": mse(image, restored),
                "psnr": score,
                "time_seconds": elapsed
            })

            outputs[f"{name}\nPSNR={score:.2f} dB"] = restored

        save_grid(
            outputs,
            f"restoration_{noise_type}_{level}.png"
        )

        print(
            f"Restoration: {noise_type} "
            f"level={level} completed"
        )

    frame = pd.DataFrame(records)

    frame.to_csv(
        RESULTS / "restoration_comparison.csv",
        index=False
    )

    summary = (
        frame.groupby(
            ["noise_type", "method"],
            as_index=False
        )
        .agg(
            mean_mse=("mse", "mean"),
            mean_psnr=("psnr", "mean"),
            mean_time=("time_seconds", "mean")
        )
    )

    summary.to_csv(
        RESULTS / "restoration_summary.csv",
        index=False
    )

    for noise_type in summary["noise_type"].unique():
        subset = summary[
            summary["noise_type"] == noise_type
        ].sort_values("mean_psnr")

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            subset["method"],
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

    print("\nRESTORATION SUMMARY")
    print(summary.to_string(index=False))

    return frame


def log_restoration(records, config, image_id):
    path = ROOT / "experiments/experiment_log.csv"

    if path.exists():
        columns = pd.read_csv(
            path,
            nrows=0
        ).columns.tolist()
    else:
        columns = [
            "run_id",
            "date",
            "author",
            "pipeline",
            "stage",
            "method",
            "parameters",
            "random_seed",
            "processing_time",
            "development_metric"
        ]

    entries = []

    for row in records.to_dict("records"):
        parameters = {
            "image_id": image_id,
            "noise_type": row["noise_type"],
            "noise_level": row["noise_level"],
            "restoration": config["restoration"],
            "max_dimension": config["max_image_dimension"]
        }

        entries.append({
            "run_id": str(uuid.uuid4()),
            "date": datetime.now().isoformat(),
            "author": "Hany Ziad Abdelaal",
            "pipeline": "method_comparison",
            "stage": "restoration",
            "method": row["method"],
            "parameters": json.dumps(parameters),
            "random_seed": row["seed"],
            "processing_time": row["time_seconds"],
            "development_metric": (
                f"PSNR={row['psnr']:.6f}; "
                f"MSE={row['mse']:.6f}"
            )
        })

    pd.DataFrame(entries).reindex(
        columns=columns
    ).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False
    )


def main():
    config = load_settings()

    image_id, original = select_development_image()

    image = resize_for_processing(
        original,
        config["max_image_dimension"]
    )

    print("=" * 60)
    print("MILESTONE 3 - METHOD COMPARISON")
    print("=" * 60)
    print("Development image:", image_id)
    print("Original shape:", original.shape)
    print("Processing shape:", image.shape)

    compare_enhancement(
        image,
        config,
        image_id
    )

    records = compare_restoration(
        image,
        config,
        image_id
    )

    log_restoration(
        records,
        config,
        image_id
    )

    print("\nAll experiments completed.")
    print("Figures:", FIGURES)
    print("Results:", RESULTS)


if __name__ == "__main__":
    main()
