
from pathlib import Path
from datetime import datetime
from time import perf_counter
import argparse
import uuid

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.data import load_image, load_mask, load_config
from src.pipeline import run_pipeline

from src.metrics import (
    iou,
    dice,
    precision,
    recall,
    crack_percentage,
    area_error
)


RESULTS = Path("experiments/results")
FIGURES = Path("experiments/figures")


def save_comparison(row, config, filename):
    """Save original, ground truth and baseline outputs."""
    image = load_image(row["image_path"])

    ground_truth = load_mask(
        row["mask_path"],
        config["mask_foreground"]
    )

    first = run_pipeline(
        image, "baseline_1", config
    )["mask"]

    second = run_pipeline(
        image, "baseline_2", config
    )["mask"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))

    images = [image, ground_truth, first, second]

    titles = [
        "Original image",
        "Ground truth",
        f"Baseline 1\nIoU={iou(first, ground_truth):.3f}",
        f"Baseline 2\nIoU={iou(second, ground_truth):.3f}"
    ]

    for axis, displayed, title in zip(axes, images, titles):
        axis.imshow(displayed, cmap="gray")
        axis.set_title(title)
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=180)
    plt.close(fig)


def log_experiment(summary, config, author):
    """Append experiment records to a shared CSV."""
    path = Path("experiments/experiment_log.csv")

    records = []

    for row in summary.itertuples():
        records.append({
            "run_id": uuid.uuid4().hex[:10],
            "date": datetime.now().isoformat(timespec="seconds"),
            "author": author,
            "pipeline": row.pipeline,
            "stage": "baseline",
            "method": (
                "fixed_threshold"
                if row.pipeline == "baseline_1"
                else "otsu_opening"
            ),
            "parameters": (
                f"threshold={config['fixed_threshold']}"
                if row.pipeline == "baseline_1"
                else f"kernel={config['opening_kernel_size']}"
            ),
            "random_seed": config["random_seed"],
            "processing_time": row.total_time_seconds,
            "development_metric": row.mean_iou
        })

    pd.DataFrame(records).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False
    )


def main(author):
    config = load_config()

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    development = pd.read_csv(
        "data/processed/development.csv"
    )

    records = []

    for index, row in enumerate(development.itertuples()):
        image = load_image(row.image_path)

        ground_truth = load_mask(
            row.mask_path,
            config["mask_foreground"]
        )

        for method in ["baseline_1", "baseline_2"]:
            start = perf_counter()

            output = run_pipeline(image, method, config)

            elapsed = perf_counter() - start

            prediction = output["mask"]

            records.append({
                "image_id": row.image_id,
                "image_path": row.image_path,
                "mask_path": row.mask_path,
                "pipeline": method,
                "iou": iou(prediction, ground_truth),
                "dice": dice(prediction, ground_truth),
                "precision": precision(prediction, ground_truth),
                "recall": recall(prediction, ground_truth),
                "predicted_crack_percentage": crack_percentage(
                    prediction
                ),
                "actual_crack_percentage": crack_percentage(
                    ground_truth
                ),
                "area_error": area_error(
                    prediction, ground_truth
                ),
                "time_seconds": elapsed
            })

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1}/{len(development)}")

    results = pd.DataFrame(records)

    results.to_csv(
        RESULTS / "baseline_per_image.csv",
        index=False
    )

    summary = results.groupby("pipeline").agg(
        mean_iou=("iou", "mean"),
        std_iou=("iou", "std"),
        best_iou=("iou", "max"),
        worst_iou=("iou", "min"),
        mean_dice=("dice", "mean"),
        mean_precision=("precision", "mean"),
        mean_recall=("recall", "mean"),
        mean_area_error=("area_error", "mean"),
        mean_time_seconds=("time_seconds", "mean"),
        total_time_seconds=("time_seconds", "sum")
    ).reset_index()

    summary.to_csv(
        RESULTS / "baseline_summary.csv",
        index=False
    )

    log_experiment(summary, config, author)

    fig, axis = plt.subplots(figsize=(7, 5))

    axis.bar(
        summary["pipeline"],
        summary["mean_iou"],
        yerr=summary["std_iou"],
        capsize=5
    )

    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean IoU")
    axis.set_title("Development-set baseline comparison")

    fig.tight_layout()
    fig.savefig(FIGURES / "baseline_comparison.png", dpi=180)
    plt.close(fig)

    for method in ["baseline_1", "baseline_2"]:
        subset = results[results["pipeline"] == method]

        best = subset.loc[subset["iou"].idxmax()]
        worst = subset.loc[subset["iou"].idxmin()]

        save_comparison(
            best, config, f"{method}_best.png"
        )

        save_comparison(
            worst, config, f"{method}_worst.png"
        )

    print("\nBASELINE EVALUATION COMPLETED\n")
    print(summary.to_string(index=False))
    print("\nResults saved in experiments/results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--author",
        required=True,
        help="Name of the team member running the experiment"
    )

    args = parser.parse_args()

    main(args.author)
