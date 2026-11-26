"""
scripts/split_dataset.py

Splits the 20 labeled plate images into train/val at the SOURCE-IMAGE
level, before any augmentation touches them. This has to happen first:
augmenting then splitting risks near-duplicate variants of the same
source image landing in both train and val, which would make the val
score meaningless (it'd partly be measuring memorization, not
generalization).

The val set is a fixed, hand-picked list rather than a random sample —
with only 20 images, a index-based sample is easier to reason about
and reproduce than to check a random split is representative. Images
1-20 fall into four natural groups (§ used when picking this list):
  1-5:   clean top-down scale shots, blue plate
  6-11:  hand-held blue plate/lid, cluttered background
  12-17: hand-held black plate/lid, cluttered background
  18-20: clean top-down scale shots, blue plate (synthetic/AI-generated)
VAL_IMAGE_NUMBERS below takes one image from each group (5, 10, 15, 20)
so the 4-image val set isn't skewed to a single shooting condition.

Usage:
    python scripts/split_dataset.py --images images --labels labels --out data/station2_plates
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import structlog

log = structlog.get_logger(__name__)

VAL_IMAGE_NUMBERS = {5, 10, 15, 20}


def split_dataset(images_dir: Path, labels_dir: Path, out_dir: Path) -> None:
    image_paths = sorted(images_dir.glob("image*.jpg"), key=lambda p: int(p.stem.replace("image", "")))
    if not image_paths:
        raise FileNotFoundError(f"No image*.jpg files found in {images_dir}")

    counts = {"train": 0, "val": 0}
    for image_path in image_paths:
        number = int(image_path.stem.replace("image", ""))
        split = "val" if number in VAL_IMAGE_NUMBERS else "train"

        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"No label file for {image_path.name}: expected {label_path}")

        shutil.copy2(image_path, out_dir / "images" / split / image_path.name)
        shutil.copy2(label_path, out_dir / "labels" / split / label_path.name)
        counts[split] += 1

    log.info("split_dataset.complete", train=counts["train"], val=counts["val"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Split labeled plate images into train/val.")
    parser.add_argument("--images", type=str, required=True, help="Directory of source images (image1.jpg, ...).")
    parser.add_argument("--labels", type=str, required=True, help="Directory of matching YOLO .txt labels.")
    parser.add_argument("--out", type=str, required=True, help="Dataset root to write images/{train,val} and labels/{train,val} into.")
    args = parser.parse_args()

    split_dataset(Path(args.images), Path(args.labels), Path(args.out))


if __name__ == "__main__":
    main()
