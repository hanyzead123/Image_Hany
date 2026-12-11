
"""Compare classical segmentation methods on development images."""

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

from src.metrics import (
    iou,
    dice,
    precision,
    recall,
    area_error
)

from src.enhancement import (
    resize_for_processing,
    gaussian_filter,
    median_filter,
    illumination_correction,
    clahe
)

from src.segmentation import (
    segment,
    fixed_threshold_numpy,
    fixed_threshold_opencv,
    otsu_threshold_numpy,
    otsu_threshold_opencv,
    adaptive_mean_numpy,
    adaptive_mean_opencv,
    roberts_numpy,
    roberts_opencv,
    prewitt_numpy,
    prewitt_opencv,
    sobel_numpy,
    sobel_opencv,
    laplacian_numpy,
    laplacian_opencv,
    point_response_numpy,
    point_response_opencv,
    line_responses,
    link_edges
)


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = (
    ROOT
    / "experiments/results/milestone3/segmentation"
)

FIGURES = (
    ROOT
    / "experiments/figures/milestone3/segmentation"
)

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


METHODS = [
    "fixed",
    "otsu",
    "iterative",
    "adaptive_mean",
    "adaptive_gaussian",
    "local_std",
    "roberts",
    "prewitt",
    "sobel",
    "laplacian",
    "log",
    "canny",
    "points",
    "lines"
]

REGION_METHODS = {
    "fixed",
    "otsu",
    "iterative",
    "adaptive_mean",
    "adaptive_gaussian",
    "local_std"
}


# ==========================================================
# 2. CONFIGURATION AND DATASET
# ==========================================================

def load_config():

    path = ROOT / "configs/milestone3.json"

    with open(path, encoding="utf-8-sig") as file:
        return json.load(file)


def resolve_path(path):

    path = Path(path)

    if path.is_absolute():
        return path

    return ROOT / path


def select_images(count=10, seed=42):

    development = pd.read_csv(
        ROOT / "data/processed/development.csv",
        dtype={"image_id": str}
    )

    development["image_id"] = (
        development["image_id"].str.zfill(3)
    )

    if not 3 <= count <= len(development):
        raise ValueError("Invalid development sample size.")

    preferred = ["025", "109", "525"]

    selected = development[
        development["image_id"].isin(preferred)
    ]

    remaining = development[
        ~development["image_id"].isin(
            selected["image_id"]
        )
    ]

    extra = remaining.sample(
        n=count - len(selected),
        random_state=seed
    )

    return pd.concat(
        [selected, extra],
        ignore_index=True
    )


# ==========================================================
# 3. PREPROCESSING
# ==========================================================

def preprocessing_methods(image, config):

    settings = config["enhancement"]

    corrected = illumination_correction(
        image,
        sigma=25.0
    )

    enhanced = clahe(
        corrected,
        clip_limit=settings["clahe_clip_limit"],
        grid_size=settings["clahe_grid_size"]
    )

    return {
        "original": image,

        "gaussian": gaussian_filter(
            image,
            kernel_size=3,
            sigma=1.0
        ),

        "median": median_filter(
            image,
            kernel_size=3
        ),

        "illumination_clahe": enhanced
    }


def default_parameters(config):

    settings = config["segmentation"]

    return {
        "threshold": settings["fixed_threshold"],
        "block_size": settings["adaptive_block_size"],
        "c": settings["adaptive_c"],
        "percentile": settings["edge_percentile"],
        "k": 0.5,
        "low_threshold": 50,
        "high_threshold": 150,
        "min_difference": 10.0
    }


def predict(image, method, parameters):

    parameters = parameters.copy()

    if method == "points":
        parameters["threshold"] = 100

    return segment(
        image,
        method,
        **parameters
    )


# ==========================================================
# 4. EVALUATION METRICS
# ==========================================================

def resize_mask(mask, ground_truth):

    height, width = ground_truth.shape

    if mask.shape == ground_truth.shape:
        return mask

    return cv2.resize(
        mask,
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )


def evaluate_mask(mask, ground_truth):

    prediction = resize_mask(
        mask,
        ground_truth
    )

    return {
        "iou": float(
            iou(prediction, ground_truth)
        ),

        "dice": float(
            dice(prediction, ground_truth)
        ),

        "precision": float(
            precision(prediction, ground_truth)
        ),

        "recall": float(
            recall(prediction, ground_truth)
        ),

        "area_error": float(
            area_error(prediction, ground_truth)
        ),

        "predicted_crack_percentage": float(
            prediction.mean() * 100
        ),

        "actual_crack_percentage": float(
            ground_truth.mean() * 100
        )
    }


# ==========================================================
# 5. VISUALIZATION
# ==========================================================

def save_grid(images, filename, columns=4):

    rows = int(
        np.ceil(len(images) / columns)
    )

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(columns * 4, rows * 3.5)
    )

    axes = np.atleast_1d(axes).ravel()

    for axis, (title, image) in zip(
        axes,
        images.items()
    ):

        axis.imshow(
            image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        axis.set_title(title, fontsize=10)
        axis.axis("off")

    for axis in axes[len(images):]:
        axis.axis("off")

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)


def save_summary_plot(summary):

    pivot = summary.pivot(
        index="method",
        columns="preprocessing",
        values="mean_iou"
    )

    pivot = pivot.loc[
        pivot.max(axis=1)
        .sort_values(ascending=False)
        .index
    ]

    axis = pivot.plot(
        kind="barh",
        figsize=(12, 9)
    )

    axis.set_xlabel("Mean IoU")
    axis.set_ylabel("Segmentation method")

    axis.set_title(
        "Segmentation and preprocessing comparison"
    )

    axis.set_xlim(0, 1)
    axis.invert_yaxis()

    axis.grid(
        axis="x",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES / "segmentation_comparison.png",
        dpi=180
    )

    plt.close()


# ==========================================================
# 6. NUMPY VS OPENCV VERIFICATION
# ==========================================================

def verify_implementations(image, image_id):

    records = []

    def compare(name, first, second):

        first = np.asarray(first)
        second = np.asarray(second)

        difference = np.abs(
            first.astype(np.float64)
            - second.astype(np.float64)
        )

        maximum = float(difference.max())

        records.append({
            "image_id": image_id,
            "method": name,
            "array_equal": bool(
                np.array_equal(first, second)
            ),
            "max_absolute_difference": maximum,
            "mean_absolute_difference": float(
                difference.mean()
            ),
            "passed": maximum <= 1e-8
        })

    compare(
        "fixed_threshold",
        fixed_threshold_numpy(image),
        fixed_threshold_opencv(image)
    )

    threshold_numpy, mask_numpy = (
        otsu_threshold_numpy(image)
    )

    threshold_opencv, mask_opencv = (
        otsu_threshold_opencv(image)
    )

    compare(
        "otsu_threshold_value",
        [threshold_numpy],
        [threshold_opencv]
    )

    compare(
        "otsu_mask",
        mask_numpy,
        mask_opencv
    )

    compare(
        "adaptive_mean",
        adaptive_mean_numpy(image),
        adaptive_mean_opencv(image)
    )

    operators = {
        "roberts": (
            roberts_numpy,
            roberts_opencv
        ),

        "prewitt": (
            prewitt_numpy,
            prewitt_opencv
        ),

        "sobel": (
            sobel_numpy,
            sobel_opencv
        )
    }

    for name, (numpy_method, cv_method) in (
        operators.items()
    ):

        first = numpy_method(image)
        second = cv_method(image)

        for component in [
            "gx",
            "gy",
            "magnitude"
        ]:

            compare(
                f"{name}_{component}",
                first[component],
                second[component]
            )

    compare(
        "laplacian",
        laplacian_numpy(image),
        laplacian_opencv(image)
    )

    compare(
        "point_detection",
        point_response_numpy(image),
        point_response_opencv(image)
    )

    first = line_responses(
        image,
        implementation="numpy"
    )

    second = line_responses(
        image,
        implementation="opencv"
    )

    for name in first:

        compare(
            f"line_{name}",
            first[name],
            second[name]
        )

    return records


# ==========================================================
# 7. MAIN SEGMENTATION COMPARISON
# ==========================================================

def compare_segmentation(
    image,
    ground_truth,
    image_id,
    config,
    save_figures=False
):

    records = []

    parameters = default_parameters(config)

    processed_images = preprocessing_methods(
        image,
        config
    )

    small_ground_truth = cv2.resize(
        ground_truth,
        (image.shape[1], image.shape[0]),
        interpolation=cv2.INTER_NEAREST
    )

    for preprocessing, processed in (
        processed_images.items()
    ):

        visualizations = {
            "Processed image": processed,
            "Ground truth": small_ground_truth * 255
        }

        for method in METHODS:

            start = perf_counter()

            mask = predict(
                processed,
                method,
                parameters
            )

            elapsed = perf_counter() - start

            scores = evaluate_mask(
                mask,
                ground_truth
            )

            records.append({
                "image_id": image_id,
                "preprocessing": preprocessing,
                "method": method,

                "method_type": (
                    "region"
                    if method in REGION_METHODS
                    else "response"
                ),

                "parameters": json.dumps(
                    parameters,
                    sort_keys=True
                ),

                "time_seconds": elapsed,

                **scores
            })

            visualizations[
                f"{method}\nIoU={scores['iou']:.3f}"
            ] = mask * 255

        if save_figures:

            save_grid(
                visualizations,
                f"{image_id}_{preprocessing}.png"
            )

    return records


# ==========================================================
# 8. THRESHOLD SENSITIVITY
# ==========================================================

def threshold_study(
    image,
    ground_truth,
    image_id
):

    records = []

    experiments = [
        (
            "fixed",
            "threshold",
            [90, 110, 127, 145, 165]
        ),

        (
            "adaptive_mean",
            "c",
            [5, 10, 15, 20]
        ),

        (
            "adaptive_gaussian",
            "c",
            [5, 10, 15, 20]
        ),

        (
            "adaptive_gaussian",
            "block_size",
            [15, 31, 51]
        ),

        (
            "sobel",
            "percentile",
            [80, 90, 95, 98]
        )
    ]

    for method, parameter, values in experiments:

        for value in values:

            parameters = {
                "threshold": 127,
                "block_size": 31,
                "c": 10,
                "percentile": 90
            }

            parameters[parameter] = value

            start = perf_counter()

            mask = segment(
                image,
                method,
                **parameters
            )

            elapsed = perf_counter() - start

            scores = evaluate_mask(
                mask,
                ground_truth
            )

            records.append({
                "image_id": image_id,
                "preprocessing": "original",
                "method": method,
                "parameter": parameter,
                "value": value,

                "parameters": json.dumps(
                    parameters,
                    sort_keys=True
                ),

                "time_seconds": elapsed,

                **scores
            })

    return records


def save_threshold_plots(summary):

    for (method, parameter), group in (
        summary.groupby(["method", "parameter"])
    ):

        group = group.sort_values("value")

        fig, axis = plt.subplots(
            figsize=(7, 4)
        )

        axis.plot(
            group["value"],
            group["mean_iou"],
            marker="o"
        )

        axis.set_xlabel(parameter)
        axis.set_ylabel("Mean IoU")

        axis.set_title(
            f"{method}: {parameter} sensitivity"
        )

        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)

        fig.tight_layout()

        fig.savefig(
            FIGURES
            / f"threshold_{method}_{parameter}.png",
            dpi=150
        )

        plt.close(fig)


# ==========================================================
# 9. EDGE LINKING EXPERIMENT
# ==========================================================

def compare_edge_linking(
    image,
    ground_truth,
    image_id
):

    records = []

    visualizations = {
        "Original image": image
    }

    for method in [
        "sobel",
        "canny",
        "lines"
    ]:

        start = perf_counter()

        original_mask = segment(
            image,
            method
        )

        segmentation_time = (
            perf_counter() - start
        )

        for kernel_size in [0, 3, 5, 7]:

            start = perf_counter()

            if kernel_size == 0:

                mask = original_mask.copy()

            else:

                mask = link_edges(
                    original_mask,
                    kernel_size=kernel_size
                )

            linking_time = (
                perf_counter() - start
            )

            scores = evaluate_mask(
                mask,
                ground_truth
            )

            records.append({
                "image_id": image_id,
                "preprocessing": "original",
                "method": method,
                "kernel_size": kernel_size,

                "time_seconds": (
                    segmentation_time
                    + linking_time
                ),

                **scores
            })

            visualizations[
                f"{method}, kernel={kernel_size}"
                f"\nIoU={scores['iou']:.3f}"
            ] = mask * 255

    if image_id in ["025", "109", "525"]:

        save_grid(
            visualizations,
            f"{image_id}_edge_linking.png"
        )

    return records


# ==========================================================
# 10. RESULT SUMMARIES
# ==========================================================

def summarize(frame, group_columns):

    return (
        frame.groupby(
            group_columns,
            dropna=False
        )

        .agg(
            mean_iou=("iou", "mean"),
            std_iou=("iou", "std"),
            best_iou=("iou", "max"),
            worst_iou=("iou", "min"),
            mean_dice=("dice", "mean"),
            mean_precision=("precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_area_error=("area_error", "mean"),
            mean_time_seconds=("time_seconds", "mean")
        )

        .reset_index()

        .sort_values(
            "mean_iou",
            ascending=False
        )
    )


# ==========================================================
# 11. EXPERIMENT LOGGING
# ==========================================================

def log_experiments(
    frame,
    author,
    stage,
    config
):

    path = (
        ROOT / "experiments/experiment_log.csv"
    )

    records = []

    for record in frame.to_dict("records"):

        parameters = {
            key: value
            for key, value in record.items()
            if key in {
                "image_id",
                "preprocessing",
                "parameters",
                "parameter",
                "value",
                "kernel_size"
            }
        }

        parameters["max_image_dimension"] = (
            config["max_image_dimension"]
        )

        records.append({
            "run_id": str(uuid.uuid4()),
            "date": datetime.now().isoformat(),
            "author": author,
            "pipeline": "method_comparison",
            "stage": stage,
            "method": record["method"],

            "parameters": json.dumps(
                parameters,
                default=str
            ),

            "random_seed": config["random_seed"],

            "processing_time": (
                record["time_seconds"]
            ),

            "development_metric": record["iou"]
        })

    log = pd.DataFrame(records)

    existing = path.exists() and path.stat().st_size > 0

    if existing:

        columns = pd.read_csv(
            path,
            nrows=0
        ).columns

        log = log.reindex(columns=columns)

    log.to_csv(
        path,
        mode="a",
        header=not existing,
        index=False
    )


# ==========================================================
# 12. MAIN EXECUTION
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--author",
        required=True
    )

    parser.add_argument(
        "--count",
        type=int,
        default=10
    )

    args = parser.parse_args()

    config = load_config()

    selected = select_images(
        count=args.count,
        seed=config["random_seed"]
    )

    selected.to_csv(
        RESULTS / "selected_images.csv",
        index=False
    )

    comparison_records = []
    verification_records = []
    threshold_records = []
    linking_records = []

    total_start = perf_counter()

    print("=" * 65)
    print("MILESTONE 3 - SEGMENTATION EXPERIMENTS")
    print("=" * 65)

    print(
        "Selected development images:",
        selected["image_id"].tolist()
    )

    for _, row in selected.iterrows():

        image_id = row["image_id"]

        print(f"\nProcessing image {image_id}...")

        original = load_image(
            resolve_path(row["image_path"])
        )

        ground_truth = load_mask(
            resolve_path(row["mask_path"]),
            foreground=config["mask_foreground"]
        )

        if original.shape != ground_truth.shape:
            raise ValueError(
                f"Shape mismatch for image {image_id}"
            )

        image = resize_for_processing(
            original,
            config["max_image_dimension"]
        )

        print("Original shape:", original.shape)
        print("Processing shape:", image.shape)

        verification_records.extend(
            verify_implementations(
                image,
                image_id
            )
        )

        print("NumPy/OpenCV verification completed.")

        comparison_records.extend(
            compare_segmentation(
                image,
                ground_truth,
                image_id,
                config,
                save_figures=(
                    image_id in ["025", "109", "525"]
                )
            )
        )

        print("Segmentation comparison completed.")

        threshold_records.extend(
            threshold_study(
                image,
                ground_truth,
                image_id
            )
        )

        print("Threshold study completed.")

        linking_records.extend(
            compare_edge_linking(
                image,
                ground_truth,
                image_id
            )
        )

        print("Edge linking study completed.")

    comparison = pd.DataFrame(
        comparison_records
    )

    verification = pd.DataFrame(
        verification_records
    )

    thresholds = pd.DataFrame(
        threshold_records
    )

    linking = pd.DataFrame(
        linking_records
    )

    comparison_summary = summarize(
        comparison,
        ["preprocessing", "method", "method_type"]
    )

    threshold_summary = summarize(
        thresholds,
        ["method", "parameter", "value"]
    )

    linking_summary = summarize(
        linking,
        ["method", "kernel_size"]
    )

    outputs = {
        "segmentation_results.csv": comparison,
        "segmentation_summary.csv": comparison_summary,
        "segmentation_verification.csv": verification,
        "threshold_results.csv": thresholds,
        "threshold_summary.csv": threshold_summary,
        "edge_linking_results.csv": linking,
        "edge_linking_summary.csv": linking_summary
    }

    for filename, frame in outputs.items():

        frame.to_csv(
            RESULTS / filename,
            index=False
        )

    save_summary_plot(
        comparison_summary
    )

    save_threshold_plots(
        threshold_summary
    )

    log_experiments(
        comparison,
        args.author,
        "segmentation",
        config
    )

    log_experiments(
        thresholds,
        args.author,
        "threshold_sensitivity",
        config
    )

    log_experiments(
        linking,
        args.author,
        "edge_linking",
        config
    )

    print("\nTOP 15 SEGMENTATION CONFIGURATIONS")

    columns = [
        "preprocessing",
        "method",
        "mean_iou",
        "mean_dice",
        "mean_precision",
        "mean_recall",
        "mean_time_seconds"
    ]

    print(
        comparison_summary[columns]
        .head(15)
        .to_string(index=False)
    )

    print("\nTHRESHOLD SENSITIVITY SUMMARY")

    print(
        threshold_summary[
            [
                "method",
                "parameter",
                "value",
                "mean_iou"
            ]
        ].to_string(index=False)
    )

    print("\nEDGE LINKING SUMMARY")

    print(
        linking_summary[
            [
                "method",
                "kernel_size",
                "mean_iou"
            ]
        ].to_string(index=False)
    )

    print("\nNUMPY VS OPENCV VERIFICATION")

    verification_summary = (
        verification.groupby("method")

        .agg(
            maximum_difference=(
                "max_absolute_difference",
                "max"
            ),

            all_passed=("passed", "all")
        )

        .reset_index()
    )

    verification_summary.to_csv(
        RESULTS / "verification_summary.csv",
        index=False
    )

    print(
        verification_summary.to_string(
            index=False
        )
    )

    print("\n" + "=" * 65)
    print("EXPERIMENTS COMPLETED")
    print("=" * 65)

    print("Development images:", len(selected))

    print(
        "Segmentation evaluations:",
        len(comparison)
    )

    print(
        "Threshold evaluations:",
        len(thresholds)
    )

    print(
        "Edge linking evaluations:",
        len(linking)
    )

    print(
        "Verification comparisons:",
        len(verification)
    )

    print(
        "Verification failures:",
        int((~verification["passed"]).sum())
    )

    print(
        "Total runtime:",
        round(perf_counter() - total_start, 2),
        "seconds"
    )

    print("Results directory:", RESULTS)
    print("Figures directory:", FIGURES)


if __name__ == "__main__":
    main()
