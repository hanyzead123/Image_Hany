
from src.baselines import (
    baseline_trivial,
    baseline_simple
)

from src.metrics import crack_percentage


def run_pipeline(image, method, config):
    """Run a selected baseline pipeline."""
    if method == "baseline_1":
        mask = baseline_trivial(
            image,
            config["fixed_threshold"]
        )

    elif method == "baseline_2":
        mask = baseline_simple(
            image,
            config["opening_kernel_size"]
        )

    else:
        raise ValueError(f"Unknown pipeline: {method}")

    return {
        "mask": mask,
        "crack_percentage": crack_percentage(mask)
    }
