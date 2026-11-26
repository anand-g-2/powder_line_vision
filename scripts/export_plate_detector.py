"""
scripts/export_plate_detector.py

Exports Station 2's trained plate detector (.pt) to NCNN (default) or
ONNX, for faster CPU inference on the Raspberry Pi. The exported model
is written next to the .pt (best_ncnn_model/ or best.onnx) and is used
by pointing station2_config.yaml's plate_detector_weights at it --
PlateColorDetector loads any of the three formats unchanged.

Measured on a Raspberry Pi 5 over the first 60 s of
20261012151005.avi (900 frames, pour-zone crop, imgsz 416), mean
detector time per frame:
    PyTorch .pt   223 ms  (4.5 fps)
    ONNX           80 ms  (12 fps)
    NCNN           40 ms  (24 fps)
NCNN and ONNX gave the same detections and PASS/FAIL decisions as the
.pt on every frame. Re-run this after every retrain -- an export is a
snapshot of the .pt, not a link to it.

--imgsz must match station2_config.yaml's plate_detector_imgsz (and
should match the size the model was trained at).

Usage:
    python scripts/export_plate_detector.py
    python scripts/export_plate_detector.py --format onnx
    python scripts/export_plate_detector.py --weights models/detection/runs/<run>/weights/best.pt --imgsz 416
"""
from __future__ import annotations

import argparse

import structlog
from ultralytics import YOLO

from src.pour_sequence_config import DEFAULT_CONFIG_PATH, PourSequenceConfig

log = structlog.get_logger(__name__)

DEFAULT_WEIGHTS = "models/detection/runs/plate_v4_yolo11n/weights/best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the Station 2 plate detector to NCNN or ONNX.")
    parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS, help="Trained .pt weights to export.")
    parser.add_argument("--format", choices=["ncnn", "onnx"], default="ncnn")
    parser.add_argument(
        "--imgsz", type=int, default=None, help="Export input size (default: station2_config.yaml's plate_detector_imgsz)."
    )
    args = parser.parse_args()

    imgsz = args.imgsz or PourSequenceConfig.load(DEFAULT_CONFIG_PATH).plate_detector_imgsz
    kwargs = {"simplify": True, "opset": 17} if args.format == "onnx" else {}
    output = YOLO(args.weights).export(format=args.format, imgsz=imgsz, **kwargs)
    log.info("export_plate_detector.done", format=args.format, imgsz=imgsz, output=output)


if __name__ == "__main__":
    main()
