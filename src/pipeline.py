
"""Unified classical concrete crack processing pipelines."""

import json

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from src.baselines import baseline_trivial, baseline_simple

from src.enhancement import (
    validate_image,
    resize_for_processing,
    gaussian_filter,
    median_filter,
    contrast_stretch
)

from src.frequency import frequency_filter

from src.segmentation import segment

from src.morphology import (
    structuring_element,
    closing_opencv,
    refine_mask
)

from src.measurement import measure_cracks


ROOT = Path(__file__).resolve().parents[1]


def load_pipeline_config():

    with open(
        ROOT / "configs/milestone3.json",
        encoding="utf-8-sig"
    ) as file:

        return json.load(file)


def run_pipeline(
    image,
    method="pipeline_a",
    config=None,
    return_intermediate=False,
    measure=True
):

    validate_image(image)

    timings = {}
    stages = {}

    total_start = perf_counter()

    def apply(name, function, *args, **kwargs):

        start = perf_counter()

        result = function(*args, **kwargs)

        timings[name] = perf_counter() - start

        if return_intermediate and isinstance(result, np.ndarray):
            stages[name] = result.copy()

        return result

    if method in ("baseline_1", "baseline_2"):

        if config is None:

            with open(
                ROOT / "configs/baseline.json",
                encoding="utf-8-sig"
            ) as file:

                config = json.load(file)

        if method == "baseline_1":

            mask = apply(
                "segmentation",
                baseline_trivial,
                image,
                config.get("fixed_threshold", 127)
            )

        else:

            mask = apply(
                "segmentation",
                baseline_simple,
                image,
                config.get("opening_kernel_size", 3)
            )

    else:

        if config is None:
            config = load_pipeline_config()

        if method not in config["pipelines"]:
            raise ValueError(f"Unknown pipeline: {method}")

        settings = config["pipelines"][method]

        processed = apply(
            "resize",
            resize_for_processing,
            image,
            config["max_image_dimension"]
        )

        if method == "pipeline_a":

            enhanced = apply(
                "gaussian_smoothing",
                gaussian_filter,
                processed,
                settings["kernel_size"],
                settings["sigma"]
            )

            mask = apply(
                "segmentation",
                segment,
                enhanced,
                "fixed",
                threshold=settings["threshold"]
            )

        elif method == "pipeline_b":

            restored = apply(
                "median_filter",
                median_filter,
                processed,
                settings["median_size"]
            )

            enhanced = apply(
                "contrast_stretch",
                contrast_stretch,
                restored,
                settings["contrast_low"],
                settings["contrast_high"]
            )

            mask = apply(
                "segmentation",
                segment,
                enhanced,
                "adaptive_mean",
                block_size=settings["block_size"],
                c=settings["c"]
            )

        elif method == "pipeline_c":

            restored = apply(
                "median_filter",
                median_filter,
                processed,
                settings["median_size"]
            )

            def apply_frequency():

                result = frequency_filter(
                    restored,
                    filter_type=settings["frequency_type"],
                    pass_type="low",
                    cutoff=settings["frequency_cutoff"],
                    order=settings["frequency_order"]
                )

                return result["image"]

            filtered = apply(
                "frequency_filter",
                apply_frequency
            )

            region = apply(
                "region_segmentation",
                segment,
                restored,
                "fixed",
                threshold=settings["threshold"]
            )

            edges = apply(
                "edge_detection",
                segment,
                filtered,
                "canny",
                low_threshold=settings["edge_low"],
                high_threshold=settings["edge_high"]
            )

            linked = apply(
                "edge_linking",
                closing_opencv,
                edges,
                structuring_element(
                    settings["edge_closing_size"],
                    "ellipse"
                )
            )

            def combine_regions():

                support = (
                    restored <= settings["edge_support_threshold"]
                ).astype(np.uint8)

                return np.maximum(
                    region,
                    linked & support
                )

            combined = apply(
                "region_edge_fusion",
                combine_regions
            )

            mask = apply(
                "morphology",
                refine_mask,
                combined,
                kernel_size=settings["kernel_size"],
                kernel_shape=settings["kernel_shape"],
                minimum_area=settings["minimum_area"],
                maximum_hole_area=settings["maximum_hole_area"]
            )

        else:

            raise ValueError(f"Unknown pipeline: {method}")

    if mask.shape != image.shape:

        mask = apply(
            "restore_resolution",
            cv2.resize,
            mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )

    result = {
        "method": method,
        "mask": mask,
        "crack_percentage": float(mask.mean() * 100)
    }

    if measure:

        minimum_percentage = config.get(
            "measurement",
            {}
        ).get("minimum_crack_percentage", 0.1)

        result["measurements"] = apply(
            "measurement",
            measure_cracks,
            mask,
            minimum_crack_percentage=minimum_percentage
        )

    result["stage_times"] = timings

    result["time_seconds"] = perf_counter() - total_start

    if return_intermediate:
        result["intermediate"] = stages

    return result
