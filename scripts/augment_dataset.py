"""
scripts/augment_dataset.py

Generates augmented training images for the plate detector.
Only ever touches images/labels/train — val is left exactly as
split_dataset.py produced it, unaugmented, so it measures performance
on real (if scarce) data rather than synthetic variants of images the
model may have already seen a near-duplicate of during training.

Geometric transforms (rotation, shear, perspective, flips) are used
liberally: the plate is round, so there's no "wrong orientation" to
worry about. Color transforms are deliberately mild on hue/saturation
specifically, since plate color IS the class signal here — aggressive
hue jitter risks teaching the model the wrong thing (or blurring
blue_plate/bare_plate apart). Blur/noise/compression transforms
approximate real camera conditions already visible in a couple of the
source images (motion blur during a pour, phone camera compression).

Class balancing: real source images are frequently imbalanced across
classes (e.g. one plate color appears in far fewer frames than the
other in the source footage) -- generating the SAME number of
augmented variants per image regardless of class would just preserve
that imbalance at 25x scale. Instead, `--minority-per-image` (default:
auto-computed from the actual per-class image counts in this dataset,
see `_auto_minority_per_image`) is applied to any image containing a
minority class, so the augmented training set ends up roughly balanced
in box count rather than in source-image count.

Usage:
    python scripts/augment_dataset.py --dataset data/station2_plates --per-image 25
    python scripts/augment_dataset.py --dataset data/station2_plates --per-image 25 --minority-per-image 80
"""
from __future__ import annotations

import argparse
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import structlog

log = structlog.get_logger(__name__)

_MIN_VISIBILITY = 0.3  # a box surviving a transform must keep at least this fraction of its original area


def build_transform() -> A.Compose:
    return A.Compose(
        [
            # --- Geometric: liberal, since the plate is round -----------
            A.Affine(
                scale=(0.85, 1.15),
                translate_percent=(-0.1, 0.1),
                shear=(-15, 15),
                rotate=(-180, 180),
                p=0.9,
            ),
            A.Perspective(scale=(0.02, 0.08), p=0.4),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            # --- Photometric: mild on hue, since color is the class signal ---
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.7),
            A.RandomGamma(gamma_limit=(70, 130), p=0.4),
            A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=20, val_shift_limit=15, p=0.5),
            A.CLAHE(clip_limit=2.0, p=0.2),
            A.RandomShadow(p=0.15),
            # --- Real-world degradation ----------------------------------
            A.OneOf([A.MotionBlur(blur_limit=7), A.GaussianBlur(blur_limit=5)], p=0.3),
            A.GaussNoise(var_limit=(10.0, 60.0), p=0.25),
            A.ImageCompression(quality_range=(60, 95), p=0.3),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=_MIN_VISIBILITY),
    )


def _read_yolo_labels(path: Path) -> tuple[list[list[float]], list[int]]:
    bboxes, class_labels = [], []
    for line in path.read_text().strip().splitlines():
        if not line.strip():
            continue
        class_id, cx, cy, w, h = line.split()
        bboxes.append([float(cx), float(cy), float(w), float(h)])
        class_labels.append(int(class_id))
    return bboxes, class_labels


def _write_yolo_labels(path: Path, bboxes: list, class_labels: list[int]) -> None:
    # Albumentations round-trips class_labels through its own pipeline
    # and hands them back as floats (e.g. 0.0) even though we passed
    # ints in -- cast back explicitly, or the label file ends up with
    # "0.0" instead of "0", which nothing downstream can parse.
    lines = [f"{int(cls)} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for cls, b in zip(class_labels, bboxes)]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def _images_per_class(source_images: list[Path], labels_dir: Path) -> dict[int, int]:
    """How many distinct source images contain at least one box of each
    class -- the relevant imbalance measure for deciding augmentation
    multipliers (not raw box count, since one image can hold several
    boxes of the same class)."""
    counts: dict[int, int] = {}
    for image_path in source_images:
        _, class_labels = _read_yolo_labels(labels_dir / f"{image_path.stem}.txt")
        for cls in set(class_labels):
            counts[cls] = counts.get(cls, 0) + 1
    return counts


def _auto_minority_per_image(images_per_class: dict[int, int], base_per_image: int) -> int:
    """Scales the base augmentation count by how under-represented the
    rarest class is (by image count), so the AUGMENTED set ends up
    roughly balanced in box count rather than preserving the source
    imbalance at `base_per_image`x scale."""
    if len(images_per_class) < 2:
        return base_per_image
    majority = max(images_per_class.values())
    minority = min(images_per_class.values())
    ratio = majority / minority
    return round(base_per_image * ratio)


def augment_dataset(
    dataset_dir: Path, per_image: int, minority_per_image: int | None = None, seed: int = 0
) -> None:
    images_dir = dataset_dir / "images" / "train"
    labels_dir = dataset_dir / "labels" / "train"
    transform = build_transform()

    source_images = sorted(images_dir.glob("image*.jpg"), key=lambda p: int(p.stem.replace("image", "")))
    rng = np.random.default_rng(seed)

    images_per_class = _images_per_class(source_images, labels_dir)
    if minority_per_image is None:
        minority_per_image = _auto_minority_per_image(images_per_class, per_image)
    minority_classes = {cls for cls, count in images_per_class.items() if count < max(images_per_class.values())}
    log.info(
        "augment_dataset.class_balance",
        images_per_class=images_per_class,
        minority_classes=sorted(minority_classes),
        base_per_image=per_image,
        minority_per_image=minority_per_image,
    )

    written, skipped_empty = 0, 0
    for image_path in source_images:
        frame = cv2.imread(str(image_path))
        bboxes, class_labels = _read_yolo_labels(labels_dir / f"{image_path.stem}.txt")

        this_per_image = minority_per_image if minority_classes & set(class_labels) else per_image

        for k in range(this_per_image):
            # Albumentations pulls randomness from the global `random`/numpy
            # state; seed per-call for reproducibility across runs.
            np.random.seed(int(rng.integers(0, 2**31 - 1)))
            result = transform(image=frame, bboxes=bboxes, class_labels=class_labels)

            if not result["bboxes"]:
                # The transform pushed every box below min_visibility --
                # discard rather than train on an image with no labeled
                # object that still shows one.
                skipped_empty += 1
                continue

            out_stem = f"{image_path.stem}_aug{k}"
            cv2.imwrite(str(images_dir / f"{out_stem}.jpg"), result["image"])
            _write_yolo_labels(labels_dir / f"{out_stem}.txt", result["bboxes"], result["class_labels"])
            written += 1

    log.info("augment_dataset.complete", source_images=len(source_images), augmented_written=written, skipped_empty=skipped_empty)


def main() -> None:
    parser = argparse.ArgumentParser(description="Augment the Station 2 plate detector's training split.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset root (containing images/train, labels/train).")
    parser.add_argument("--per-image", type=int, default=25, help="Augmented variants to generate per source train image.")
    parser.add_argument(
        "--minority-per-image",
        type=int,
        default=None,
        help="Augmented variants for images containing an under-represented class. "
        "Defaults to auto-scaling --per-image by the actual class imbalance in this dataset.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed, for reproducible augmentation runs.")
    args = parser.parse_args()

    augment_dataset(Path(args.dataset), args.per_image, args.minority_per_image, args.seed)


if __name__ == "__main__":
    main()
