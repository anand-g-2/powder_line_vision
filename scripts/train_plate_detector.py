"""
scripts/train_plate_detector.py

Fine-tunes YOLOv8n (COCO-pretrained) into a 2-class blue_plate/
bare_plate detector for Station 2 (design proposal §05). Transfer
learning from COCO weights, not training from scratch, is essential at
this dataset size (16 real source images before augmentation) — the
base weights already know "round object with an edge", augmentation +
fine-tuning teaches it what to route that toward.

Colour IS the class (blue_plate vs red_plate), so hue augmentation is
off by default -- a hue shift could turn a red plate blue. Brightness
(hsv_v) is raised instead, since blue plates in shadow go near-black.

Usage:
    python scripts/train_plate_detector.py --data data/station2_plates_v3/dataset.yaml --model yolo11n.pt --imgsz 416
    python scripts/train_plate_detector.py --epochs 100
    python scripts/train_plate_detector.py --epochs 5 --imgsz 320   # quick smoke test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import structlog
from ultralytics import YOLO

log = structlog.get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_YAML = REPO_ROOT / "data" / "station2_plates" / "dataset.yaml"
BASE_WEIGHTS = REPO_ROOT / "models" / "detection" / "yolov8n.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n for Station 2 plate color detection.")
    parser.add_argument("--data", type=str, default=str(DATASET_YAML))
    parser.add_argument("--model", type=str, default=None, help="Base weights (default: COCO yolov8n).")
    parser.add_argument("--hsv-h", type=float, default=0.0, help="Hue augmentation; keep ~0, colour is the class.")
    parser.add_argument("--hsv-v", type=float, default=0.6, help="Brightness augmentation.")
    parser.add_argument("--workers", type=int, default=0, help="Dataloader workers. Keep 0 on Windows: each worker re-loads torch's DLLs and can exhaust the paging file (WinError 1455).")
    parser.add_argument("--cache", type=str, default="ram", help="Image cache: ram, disk, or none.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20, help="Early-stop if val loss doesn't improve for this many epochs.")
    parser.add_argument("--project", type=str, default=str(REPO_ROOT / "models" / "detection" / "runs"))
    parser.add_argument("--name", type=str, default="plate_detector")
    args = parser.parse_args()

    # ultralytics downloads the base weights to models/detection/ itself
    # if not already present there.
    model = YOLO(args.model or (str(BASE_WEIGHTS) if BASE_WEIGHTS.exists() else "yolov8n.pt"))

    log.info("train_plate_detector.starting", dataset=args.data, epochs=args.epochs, imgsz=args.imgsz)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=args.project,
        name=args.name,
        hsv_h=args.hsv_h,
        hsv_v=args.hsv_v,
        workers=args.workers,
        cache=False if args.cache == "none" else args.cache,
    )


if __name__ == "__main__":
    main()
