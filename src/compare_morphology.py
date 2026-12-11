
"""Evaluate morphological refinement on development images."""

import argparse
import json
import uuid

from pathlib import Path
from datetime import datetime
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_image, load_mask
from src.metrics import iou, dice, precision, recall, area_error

from src.enhancement import (
    resize_for_processing,
    gaussian_filter
)

from src.segmentation import segment

from src.morphology import (
    structuring_element,
    erosion_numpy,
    erosion_opencv,
    dilation_numpy,
    dilation_opencv,
    opening_numpy,
    opening_opencv,
    closing_numpy,
    closing_opencv,
    remove_small_objects,
    fill_small_holes,
    refine_mask
)

from src.measurement import measure_cracks, create_overlay


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "experiments/results/milestone3/morphology"
FIGURES = ROOT / "experiments/figures/milestone3/morphology"

MEASUREMENT_RESULTS = (
    ROOT / "experiments/results/milestone3/measurement"
)

MEASUREMENT_FIGURES = (
    ROOT / "experiments/figures/milestone3/measurement"
)

for directory in [
    RESULTS,
    FIGURES,
    MEASUREMENT_RESULTS,
    MEASUREMENT_FIGURES
]:
    directory.mkdir(parents=True, exist_ok=True)


def load_settings():

    with open(
        ROOT / "configs/milestone3.json",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def resolve_path(path):

    path = Path(path)

    return path if path.is_absolute() else ROOT / path


def evaluate(mask, ground_truth):

    prediction = cv2.resize(
        mask,
        (ground_truth.shape[1], ground_truth.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    return {
        "iou": iou(prediction, ground_truth),
        "dice": dice(prediction, ground_truth),
        "precision": precision(prediction, ground_truth),
        "recall": recall(prediction, ground_truth),
        "area_error": area_error(prediction, ground_truth)
    }


def candidates(mask):

    yield "none", {}, mask, 0.0

    operations = {
        "erosion": erosion_opencv,
        "dilation": dilation_opencv,
        "opening": opening_opencv,
        "closing": closing_opencv
    }

    for shape in ["rectangle", "ellipse", "cross"]:

        for size in [3, 5, 7]:

            kernel = structuring_element(size, shape)

            for name, operation in operations.items():

                start = perf_counter()

                result = operation(mask, kernel)

                yield name, {
                    "size": size,
                    "shape": shape
                }, result, perf_counter() - start

    for area in [5, 20, 50, 100]:

        start = perf_counter()

        result = remove_small_objects(mask, area)

        yield "remove_small_objects", {
            "minimum_area": area
        }, result, perf_counter() - start

    for area in [5, 30, 100]:

        start = perf_counter()

        result = fill_small_holes(mask, area)

        yield "fill_small_holes", {
            "maximum_area": area
        }, result, perf_counter() - start

    start = perf_counter()

    result = refine_mask(mask)

    yield "combined", {
        "size": 3,
        "shape": "ellipse",
        "minimum_area": 20,
        "maximum_hole_area": 30
    }, result, perf_counter() - start


def verify(mask, image_id):

    records = []

    methods = [
        ("erosion", erosion_numpy, erosion_opencv),
        ("dilation", dilation_numpy, dilation_opencv),
        ("opening", opening_numpy, opening_opencv),
        ("closing", closing_numpy, closing_opencv)
    ]

    for shape in ["rectangle", "ellipse", "cross"]:

        kernel = structuring_element(3, shape)

        for name, first, second in methods:

            a = first(mask, kernel)
            b = second(mask, kernel)

            difference = np.abs(
                a.astype(np.int16) - b.astype(np.int16)
            )

            records.append({
                "image_id": image_id,
                "method": name,
                "shape": shape,
                "array_equal": np.array_equal(a, b),
                "max_absolute_difference": difference.max()
            })

    return records


def save_grid(images, filename):

    columns = 3

    rows = int(np.ceil(len(images) / columns))

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(12, rows * 4)
    )

    axes = np.atleast_1d(axes).ravel()

    for axis, (name, image) in zip(axes, images.items()):

        axis.imshow(
            image,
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
        FIGURES / filename,
        dpi=150
    )

    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--author", required=True)
    parser.add_argument("--count", type=int, default=10)

    args = parser.parse_args()

    config = load_settings()

    development = pd.read_csv(
        ROOT / "data/processed/development.csv",
        dtype={"image_id": str}
    )

    if not 1 <= args.count <= len(development):
        raise ValueError("Invalid sample count.")

    selected = development.sample(
        n=args.count,
        random_state=config["random_seed"]
    )

    selected.to_csv(
        RESULTS / "selected_images.csv",
        index=False
    )

    records = []
    verification = []
    measurements = []
    log = []

    total_start = perf_counter()

    for index, (_, row) in enumerate(selected.iterrows()):

        image_id = str(row["image_id"]).zfill(3)

        print(
            f"Processing {index + 1}/{len(selected)}: "
            f"{image_id}",
            flush=True
        )

        original = load_image(
            resolve_path(row["image_path"])
        )

        ground_truth = load_mask(
            resolve_path(row["mask_path"]),
            foreground=config["mask_foreground"]
        )

        image = resize_for_processing(
            original,
            config["max_image_dimension"]
        )

        smoothed = gaussian_filter(image, 3, 1.0)

        masks = {
            "gaussian_fixed": segment(
                smoothed,
                "fixed",
                threshold=127
            ),
            "canny": segment(image, "canny"),
            "adaptive": segment(
                smoothed,
                "adaptive_mean",
                block_size=31,
                c=20
            )
        }

        verification.extend(
            verify(masks["gaussian_fixed"], image_id)
        )

        for source, mask in masks.items():

            visuals = {
                "Original": image,
                "Before refinement": mask * 255
            }

            for operation, parameters, result, elapsed in (
                candidates(mask)
            ):

                scores = evaluate(result, ground_truth)

                parameter_text = json.dumps(
                    parameters,
                    sort_keys=True
                )

                record = {
                    "image_id": image_id,
                    "segmentation": source,
                    "operation": operation,
                    "parameters": parameter_text,
                    "time_seconds": elapsed,
                    **scores
                }

                records.append(record)

                log.append({
                    "run_id": str(uuid.uuid4()),
                    "date": datetime.now().isoformat(),
                    "author": args.author,
                    "pipeline": source,
                    "stage": "morphology",
                    "method": operation,
                    "parameters": json.dumps({
                        "image_id": image_id,
                        **parameters
                    }),
                    "random_seed": config["random_seed"],
                    "processing_time": elapsed,
                    "development_metric": scores["iou"]
                })

                if operation == "combined":

                    visuals["Combined refinement"] = result * 255

                elif parameters == {
                    "size": 3,
                    "shape": "ellipse"
                }:

                    visuals[operation] = result * 255

            refined = refine_mask(mask)

            for stage, output in [
                ("before", mask),
                ("after", refined)
            ]:

                full_mask = cv2.resize(
                    output,
                    (
                        ground_truth.shape[1],
                        ground_truth.shape[0]
                    ),
                    interpolation=cv2.INTER_NEAREST
                )

                start = perf_counter()

                measurement = measure_cracks(full_mask)

                measurement_time = perf_counter() - start

                measurement.pop("components")

                measurements.append({
                    "image_id": image_id,
                    "segmentation": source,
                    "stage": stage,
                    "actual_crack_percentage": (
                        float(ground_truth.mean() * 100)
                    ),
                    "area_error": area_error(
                        full_mask,
                        ground_truth
                    ),
                    "time_seconds": measurement_time,
                    **measurement
                })

                log.append({
                    "run_id": str(uuid.uuid4()),
                    "date": datetime.now().isoformat(),
                    "author": args.author,
                    "pipeline": source,
                    "stage": "measurement",
                    "method": stage,
                    "parameters": json.dumps({
                        "image_id": image_id
                    }),
                    "random_seed": config["random_seed"],
                    "processing_time": measurement_time,
                    "development_metric": iou(
                        full_mask,
                        ground_truth
                    )
                })

            if index < 3:

                save_grid(
                    visuals,
                    f"{image_id}_{source}.png"
                )

                overlay = create_overlay(image, refined)

                plt.imsave(
                    MEASUREMENT_FIGURES
                    / f"{image_id}_{source}_overlay.png",
                    overlay
                )

    frame = pd.DataFrame(records)

    summary = (
        frame.groupby([
            "segmentation",
            "operation",
            "parameters"
        ])
        .agg(
            mean_iou=("iou", "mean"),
            std_iou=("iou", "std"),
            mean_dice=("dice", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_area_error=("area_error", "mean"),
            mean_time=("time_seconds", "mean")
        )
        .reset_index()
        .sort_values("mean_iou", ascending=False)
    )

    frame.to_csv(
        RESULTS / "morphology_results.csv",
        index=False
    )

    summary.to_csv(
        RESULTS / "morphology_summary.csv",
        index=False
    )

    verification_frame = pd.DataFrame(verification)

    verification_frame.to_csv(
        RESULTS / "morphology_verification.csv",
        index=False
    )

    measurement_frame = pd.DataFrame(measurements)

    measurement_frame.to_csv(
        MEASUREMENT_RESULTS / "measurement_results.csv",
        index=False
    )

    measurement_summary = (
        measurement_frame.groupby([
            "segmentation",
            "stage"
        ])
        .agg(
            mean_area_error=("area_error", "mean"),
            mean_components=("component_count", "mean"),
            mean_crack_percentage=("crack_percentage", "mean")
        )
        .reset_index()
    )

    measurement_summary.to_csv(
        MEASUREMENT_RESULTS / "measurement_summary.csv",
        index=False
    )

    log_path = ROOT / "experiments/experiment_log.csv"

    log_frame = pd.DataFrame(log)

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

    top = summary.head(15).copy()

    top["label"] = (
        top["segmentation"] + " / "
        + top["operation"] + " / "
        + top["parameters"]
    )

    fig, axis = plt.subplots(figsize=(13, 8))

    axis.barh(top["label"], top["mean_iou"])

    axis.invert_yaxis()
    axis.set_xlabel("Mean IoU")
    axis.set_xlim(0, 1)

    fig.tight_layout()

    fig.savefig(
        FIGURES / "morphology_comparison.png",
        dpi=150
    )

    plt.close(fig)

    print("\nTOP MORPHOLOGY CONFIGURATIONS")

    print(summary.head(15).to_string(index=False))

    print("\nMEASUREMENT SUMMARY")

    print(measurement_summary.to_string(index=False))

    print("\nMorphology evaluations:", len(frame))

    print("Measurement evaluations:", len(measurement_frame))

    print("Verification comparisons:", len(verification_frame))

    print(
        "Verification failures:",
        int((~verification_frame["array_equal"]).sum())
    )

    print(
        "Runtime:",
        round(perf_counter() - total_start, 2),
        "seconds"
    )


if __name__ == "__main__":
    main()
