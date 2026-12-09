
import numpy as np


def check_shapes(first, second):
    """Ensure both arrays have identical dimensions."""
    if first.shape != second.shape:
        raise ValueError("Arrays must have the same shape")


def mse(original, processed):
    """Calculate mean squared error."""
    check_shapes(original, processed)

    original = original.astype(np.float64)
    processed = processed.astype(np.float64)

    return float(np.mean((original - processed) ** 2))


def psnr(original, processed, max_value=255):
    """Calculate peak signal-to-noise ratio."""
    error = mse(original, processed)

    if error == 0:
        return float("inf")

    return float(
        10 * np.log10(max_value ** 2 / error)
    )


def iou(prediction, ground_truth):
    """Calculate intersection over union."""
    check_shapes(prediction, ground_truth)

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction, ground_truth
    ).sum()

    union = np.logical_or(
        prediction, ground_truth
    ).sum()

    if union == 0:
        return 1.0

    return float(intersection / union)


def dice(prediction, ground_truth):
    """Calculate Dice similarity coefficient."""
    check_shapes(prediction, ground_truth)

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    intersection = np.logical_and(
        prediction, ground_truth
    ).sum()

    total = prediction.sum() + ground_truth.sum()

    if total == 0:
        return 1.0

    return float(2 * intersection / total)


def precision(prediction, ground_truth):
    """Calculate foreground precision."""
    check_shapes(prediction, ground_truth)

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    tp = np.logical_and(prediction, ground_truth).sum()
    fp = np.logical_and(prediction, ~ground_truth).sum()

    if tp + fp == 0:
        return 1.0 if not ground_truth.any() else 0.0

    return float(tp / (tp + fp))


def recall(prediction, ground_truth):
    """Calculate foreground recall."""
    check_shapes(prediction, ground_truth)

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    tp = np.logical_and(prediction, ground_truth).sum()
    fn = np.logical_and(~prediction, ground_truth).sum()

    if tp + fn == 0:
        return 1.0

    return float(tp / (tp + fn))


def crack_percentage(mask):
    """Calculate the percentage of foreground pixels."""
    return float(np.count_nonzero(mask) / mask.size * 100)


def absolute_count_error(predicted_count, actual_count):
    """Calculate absolute object count error."""
    return abs(predicted_count - actual_count)


def area_error(prediction, ground_truth):
    """Calculate absolute crack-area percentage-point error."""
    check_shapes(prediction, ground_truth)

    return abs(
        crack_percentage(prediction)
        - crack_percentage(ground_truth)
    )
