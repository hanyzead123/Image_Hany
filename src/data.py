
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd


EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
}


def load_config():
    """Load project configuration."""
    with open("configs/baseline.json", encoding="utf-8") as file:
        return json.load(file)


def load_image(path, grayscale=True):
    """Load an image consistently as uint8."""
    flag = (
        cv2.IMREAD_GRAYSCALE
        if grayscale
        else cv2.IMREAD_COLOR
    )

    image = cv2.imread(str(path), flag)

    if image is None:
        raise ValueError(f"Cannot load image: {path}")

    if not grayscale:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


def load_mask(path, foreground="white"):
    """Load a binary mask containing values 0 and 1."""
    mask = load_image(path)

    if foreground == "white":
        return (mask > 127).astype(np.uint8)

    if foreground == "black":
        return (mask <= 127).astype(np.uint8)

    raise ValueError("Invalid mask foreground convention")


def normalize_name(path):
    """Normalize common mask filename suffixes."""
    name = path.stem.lower()

    for suffix in (
        "_mask", "_gt", "_label", "_groundtruth",
        "_ground_truth", "-mask", "_segmentation"
    ):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break

    return name


def index_files(directory):
    """Index images by normalized filename."""
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(directory)

    indexed = {}

    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS:
            continue

        name = normalize_name(path)

        if name in indexed:
            raise ValueError(f"Duplicate filename key: {name}")

        indexed[name] = path

    return indexed


def create_manifest(image_directory, mask_directory):
    """Match image-mask pairs and report unmatched files."""

    images = index_files(image_directory)
    masks = index_files(mask_directory)

    matched_names = sorted(set(images) & set(masks))
    missing_masks = sorted(set(images) - set(masks))
    missing_images = sorted(set(masks) - set(images))

    print("=" * 50)
    print("DATASET PAIRING REPORT")
    print("=" * 50)
    print(f"Total RGB images: {len(images)}")
    print(f"Total BW masks: {len(masks)}")
    print(f"Matching pairs: {len(matched_names)}")
    print(f"Images without masks: {len(missing_masks)}")
    print(f"Masks without images: {len(missing_images)}")

    if not matched_names:
        raise ValueError("No matching image-mask pairs found")

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    unmatched_records = []

    for name in missing_masks:
        unmatched_records.append({
            "image_id": name,
            "file_path": images[name].as_posix(),
            "reason": "Missing corresponding mask"
        })

    for name in missing_images:
        unmatched_records.append({
            "image_id": name,
            "file_path": masks[name].as_posix(),
            "reason": "Missing corresponding RGB image"
        })

    if unmatched_records:
        pd.DataFrame(unmatched_records).to_csv(
            output / "unmatched_files.csv",
            index=False
        )

    if missing_images:
        print("Excluded mask IDs:", ", ".join(missing_images))

    if missing_masks:
        print("Excluded image IDs:", ", ".join(missing_masks))

    records = []

    for name in matched_names:
        records.append({
            "image_id": name,
            "image_path": images[name].as_posix(),
            "mask_path": masks[name].as_posix()
        })

    print("No original files were deleted.")
    print("=" * 50)

    return pd.DataFrame(records)


def split_dataset(manifest, ratio=0.7, seed=42):
    """Create reproducible development and test sets."""
    if len(manifest) < 2:
        raise ValueError("At least two image pairs are required")

    if not 0 < ratio < 1:
        raise ValueError("Split ratio must be between zero and one")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(manifest))

    development_size = int(len(manifest) * ratio)
    development_size = max(
        1, min(development_size, len(manifest) - 1)
    )

    development = manifest.iloc[
        indices[:development_size]
    ].copy()

    test = manifest.iloc[
        indices[development_size:]
    ].copy()

    development["split"] = "development"
    test["split"] = "test"

    return development, test


def gaussian_noise(image, std=15, seed=42):
    """Add reproducible Gaussian noise."""
    rng = np.random.default_rng(seed)

    noise = rng.normal(0, std, image.shape)

    noisy = image.astype(np.float64) + noise

    return np.clip(noisy, 0, 255).astype(np.uint8)


def salt_pepper_noise(image, amount=0.03, seed=42):
    """Add reproducible salt-and-pepper noise."""
    if not 0 <= amount <= 1:
        raise ValueError("Noise amount must be between zero and one")

    rng = np.random.default_rng(seed)
    noisy = image.copy()

    random_values = rng.random(image.shape)

    noisy[random_values < amount / 2] = 0
    noisy[random_values > 1 - amount / 2] = 255

    return noisy


def validate_dataset(manifest, foreground):
    """Check image-mask dimensions and valid mask values."""
    records = []

    for row in manifest.itertuples():
        image = load_image(row.image_path)
        mask = load_mask(row.mask_path, foreground)

        if image.shape != mask.shape:
            raise ValueError(
                f"Dimension mismatch: {row.image_id}: "
                f"{image.shape} != {mask.shape}"
            )

        records.append({
            "image_id": row.image_id,
            "height": image.shape[0],
            "width": image.shape[1],
            "dtype": str(image.dtype),
            "minimum": int(image.min()),
            "maximum": int(image.max()),
            "crack_percentage": float(mask.mean() * 100)
        })

    return pd.DataFrame(records)


def main():
    config = load_config()

    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    split_files = [
        output / "development.csv",
        output / "test.csv"
    ]

    if any(path.exists() for path in split_files):
        raise FileExistsError(
            "Dataset split already exists. Do not change it "
            "without documenting the reason."
        )

    manifest = create_manifest(
        config["image_directory"],
        config["mask_directory"]
    )

    metadata = validate_dataset(
        manifest,
        config["mask_foreground"]
    )

    development, test = split_dataset(
        manifest,
        config["development_ratio"],
        config["random_seed"]
    )

    manifest.to_csv(output / "manifest.csv", index=False)

    metadata.to_csv(
        output / "dataset_metadata.csv",
        index=False
    )

    development.to_csv(
        output / "development.csv",
        index=False
    )

    test.to_csv(output / "test.csv", index=False)

    print("=" * 50)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 50)
    print(f"Total image-mask pairs: {len(manifest)}")
    print(f"Development images: {len(development)}")
    print(f"Test images: {len(test)}")
    print("Dataset split saved successfully.")


if __name__ == "__main__":
    main()
