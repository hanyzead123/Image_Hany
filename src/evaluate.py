
"""Development-set evaluation of complete pipelines."""

import argparse
import json
import uuid

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_image, load_mask

from src.metrics import (
    iou,
    dice,
    precision,
    recall,
    area_error
)

from src.pipeline import run_pipeline, load_pipeline_config


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "experiments/results/milestone3/pipelines"
FIGURES = ROOT / "experiments/figures/milestone3/pipelines"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

METHODS = [
    "baseline_1",
    "baseline_2",
    "pipeline_a",
    "pipeline_b",
    "pipeline_c"
]


def resolve_path(path):

    path = Path(path)

    return path if path.is_absolute() else ROOT / path


def save_comparison(image, ground_truth, outputs, image_id):

    images = {
        "Original": image,
        "Ground truth": ground_truth * 255
    }

    for method, mask in outputs.items():

        score = iou(mask, ground_truth)

        images[f"{method}\nIoU={score:.3f}"] = mask * 255

    fig, axes = plt.subplots(
        2,
        4,
        figsize=(16, 8)
    )

    axes = axes.ravel()

    for axis, (name, output) in zip(axes, images.items()):

        axis.imshow(
            output,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axis.set_title(name)
        axis.axis("off")

    for axis in axes[len(images):]:
        axis.axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"{image_id}_comparison.png",
        dpi=150
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--author", required=True)
    parser.add_argument("--count", type=int, default=30)

    args = parser.parse_args()

    config = load_pipeline_config()

    development = pd.read_csv(
        ROOT / "data/processed/development.csv",
        dtype={"image_id": str}
    )

    test = pd.read_csv(
        ROOT / "data/processed/test.csv",
        dtype={"image_id": str}
    )

    assert not (
        set(development["image_id"].str.zfill(3))
        & set(test["image_id"].str.zfill(3))
    )

    if not 1 <= args.count <= len(development):
        raise ValueError("Invalid development sample count.")

    selected = development.sample(
        n=args.count,
        random_state=config["random_seed"]
    )

    selected.to_csv(
        RESULTS / "selected_images.csv",
        index=False
    )

    records = []
    stage_records = []
    log_records = []

    for index, (_, row) in enumerate(selected.iterrows()):

        image_id = str(row["image_id"]).zfill(3)

        print(
            f"Image {index + 1}/{len(selected)}: {image_id}",
            flush=True
        )

        image = load_image(
            resolve_path(row["image_path"])
        )

        ground_truth = load_mask(
            resolve_path(row["mask_path"]),
            foreground=config["mask_foreground"]
        )

        if image.shape != ground_truth.shape:
            raise ValueError(f"Shape mismatch: {image_id}")

        outputs = {}

        for method in METHODS:

            result = run_pipeline(
                image,
                method,
                config=(
                    None if method.startswith("baseline")
                    else config
                ),
                measure=False
            )

            mask = result["mask"]

            score = iou(mask, ground_truth)

            outputs[method] = mask

            records.append({
                "image_id": image_id,
                "pipeline": method,
                "iou": score,
                "dice": dice(mask, ground_truth),
                "precision": precision(mask, ground_truth),
                "recall": recall(mask, ground_truth),
                "area_error": area_error(mask, ground_truth),
                "predicted_crack_percentage": (
                    float(mask.mean() * 100)
                ),
                "actual_crack_percentage": (
                    float(ground_truth.mean() * 100)
                ),
                "time_seconds": result["time_seconds"]
            })

            for stage, elapsed in result["stage_times"].items():

                stage_records.append({
                    "image_id": image_id,
                    "pipeline": method,
                    "stage": stage,
                    "time_seconds": elapsed
                })

            log_records.append({
                "run_id": str(uuid.uuid4()),
                "date": datetime.now().isoformat(),
                "author": args.author,
                "pipeline": method,
                "stage": "pipeline_evaluation",
                "method": method,
                "parameters": json.dumps({
                    "image_id": image_id,
                    "settings": config["pipelines"].get(method, {}),
                    "max_image_dimension": (
                        None if method.startswith("baseline")
                        else config["max_image_dimension"]
                    )
                }),
                "random_seed": config["random_seed"],
                "processing_time": result["time_seconds"],
                "development_metric": score
            })

        if index < 5:

            save_comparison(
                image,
                ground_truth,
                outputs,
                image_id
            )

    frame = pd.DataFrame(records)

    summary = (
        frame.groupby("pipeline")
        .agg(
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
        )
        .reset_index()
        .sort_values("mean_iou", ascending=False)
    )

    frame.to_csv(
        RESULTS / "pipeline_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "pipeline_summary.csv",
        index=False
    )

    pd.DataFrame(stage_records).to_csv(
        RESULTS / "stage_times.csv",
        index=False
    )

    frame.sort_values("iou").groupby(
        "pipeline"
    ).head(5).to_csv(
        RESULTS / "worst_development_cases.csv",
        index=False
    )

    log_path = ROOT / "experiments/experiment_log.csv"

    log_frame = pd.DataFrame(log_records)

    exists = log_path.exists() and log_path.stat().st_size > 0

    if exists:

        columns = pd.read_csv(log_path, nrows=0).columns

        log_frame = log_frame.reindex(columns=columns)

    log_frame.to_csv(
        log_path,
        mode="a",
        header=not exists,
        index=False
    )

    fig, axis = plt.subplots(figsize=(10, 5))

    axis.bar(
        summary["pipeline"],
        summary["mean_iou"],
        yerr=summary["std_iou"].fillna(0),
        capsize=4
    )

    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean IoU")
    axis.set_title("Development-set pipeline comparison")

    fig.tight_layout()

    fig.savefig(
        FIGURES / "pipeline_comparison.png",
        dpi=150
    )

    plt.close(fig)

    print("\nPIPELINE EVALUATION SUMMARY")

    print(summary.to_string(index=False))

    print("\nDevelopment images:", len(selected))

    print("Total pipeline evaluations:", len(frame))

    print("Final test images evaluated: 0")


if __name__ == "__main__":
    main()
