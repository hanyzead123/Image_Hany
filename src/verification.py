
"""Centralized verification of NumPy implementations."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.enhancement import (
    negative_numpy,
    negative_opencv,
    gamma_numpy,
    gamma_opencv,
    histogram_equalization_numpy,
    histogram_equalization_opencv,
    mean_filter_numpy,
    mean_filter_opencv
)

from src.restoration import (
    median_numpy,
    median_library,
    maximum_numpy,
    maximum_library,
    minimum_numpy,
    minimum_library
)

from src.frequency import (
    dft_numpy,
    dft_opencv,
    idft_numpy,
    idft_opencv
)

from src.segmentation import (
    fixed_threshold_numpy,
    fixed_threshold_opencv,
    adaptive_mean_numpy,
    adaptive_mean_opencv,
    sobel_numpy,
    sobel_opencv
)

from src.morphology import (
    structuring_element,
    erosion_numpy,
    erosion_opencv,
    dilation_numpy,
    dilation_opencv,
    opening_numpy,
    opening_opencv,
    closing_numpy,
    closing_opencv
)


def main():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    mask = (image <= 127).astype(np.uint8)

    kernel = structuring_element(3, "ellipse")

    records = []

    def compare(stage, name, first, second, tolerance=0):

        a = np.asarray(first)
        b = np.asarray(second)

        difference = np.abs(
            a.astype(np.complex128)
            - b.astype(np.complex128)
        )

        maximum = float(difference.max())

        records.append({
            "stage": stage,
            "method": name,
            "array_equal": bool(np.array_equal(a, b)),
            "max_absolute_difference": maximum,
            "mean_absolute_difference": float(difference.mean()),
            "tolerance": tolerance,
            "passed": maximum <= tolerance
        })

    compare(
        "enhancement", "negative",
        negative_numpy(image),
        negative_opencv(image)
    )

    compare(
        "enhancement", "gamma",
        gamma_numpy(image),
        gamma_opencv(image)
    )

    compare(
        "enhancement", "histogram_equalization",
        histogram_equalization_numpy(image),
        histogram_equalization_opencv(image),
        tolerance=1
    )

    compare(
        "enhancement", "mean_filter",
        mean_filter_numpy(image),
        mean_filter_opencv(image),
        tolerance=1
    )

    compare(
        "restoration", "median",
        median_numpy(image),
        median_library(image)
    )

    compare(
        "restoration", "maximum",
        maximum_numpy(image),
        maximum_library(image)
    )

    compare(
        "restoration", "minimum",
        minimum_numpy(image),
        minimum_library(image)
    )

    spectrum = dft_numpy(image)

    compare(
        "frequency", "dft",
        spectrum,
        dft_opencv(image),
        tolerance=1e-8
    )

    compare(
        "frequency", "idft",
        idft_numpy(spectrum),
        idft_opencv(spectrum),
        tolerance=1e-8
    )

    compare(
        "segmentation", "fixed_threshold",
        fixed_threshold_numpy(image),
        fixed_threshold_opencv(image)
    )

    compare(
        "segmentation", "adaptive_mean",
        adaptive_mean_numpy(image),
        adaptive_mean_opencv(image)
    )

    for key in ["gx", "gy", "magnitude"]:

        compare(
            "segmentation", f"sobel_{key}",
            sobel_numpy(image)[key],
            sobel_opencv(image)[key],
            tolerance=1e-8
        )

    for name, first, second in [
        ("erosion", erosion_numpy, erosion_opencv),
        ("dilation", dilation_numpy, dilation_opencv),
        ("opening", opening_numpy, opening_opencv),
        ("closing", closing_numpy, closing_opencv)
    ]:

        compare(
            "morphology", name,
            first(mask, kernel),
            second(mask, kernel)
        )

    frame = pd.DataFrame(records)

    path = Path(
        "experiments/results/milestone3/verification_summary.csv"
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    frame.to_csv(path, index=False)

    print(frame.to_string(index=False))

    print("\nTotal comparisons:", len(frame))

    print("Passed:", int(frame["passed"].sum()))

    print("Failed:", int((~frame["passed"]).sum()))

    assert frame["passed"].all(), "Numerical verification failed."


if __name__ == "__main__":
    main()
