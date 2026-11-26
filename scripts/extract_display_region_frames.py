"""
scripts/extract_display_region_frames.py

Dumps the calibrated display-region crop for every Nth frame of a video
to disk, in two flavors: the raw crop as-is, and the crop run through
DisplayReader's real _preprocess step. Useful for eyeballing what OCR
actually receives across a whole video without running OCR itself.

Usage:
    python -m scripts.extract_display_region_frames \
        --video "C:/path/to/video.mp4" \
        --calibration calibration_rotated.json \
        --every 10 \
        --raw-dir display_region_raw \
        --preprocessed-dir display_region_preprocessed
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from src.calibration.station_calibration import StationCalibration, rotate_frame
from src.reading.display_reader import DisplayReader


def _preprocess_only(upscale_factor: int):
    """Builds a DisplayReader that can run ._preprocess without loading
    the (slow, unrelated) PaddleOCR model -- __init__ is skipped
    entirely since preprocessing only touches self.upscale_factor."""
    reader = object.__new__(DisplayReader)
    reader.upscale_factor = upscale_factor
    return reader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to the source video.")
    parser.add_argument("--calibration", required=True, help="Path to a calibration JSON file.")
    parser.add_argument("--every", type=int, default=10, help="Save every Nth frame (default: 10).")
    parser.add_argument("--raw-dir", default="display_region_raw", help="Output folder for raw crops.")
    parser.add_argument(
        "--preprocessed-dir", default="display_region_preprocessed", help="Output folder for preprocessed crops."
    )
    parser.add_argument(
        "--upscale-factor", type=int, default=4, help="Must match DisplayReader's upscale_factor (default: 4)."
    )
    args = parser.parse_args()

    calibration = StationCalibration.from_dict(__import__("json").loads(Path(args.calibration).read_text()))
    x, y, w, h = calibration.display_region

    raw_dir = Path(args.raw_dir)
    preprocessed_dir = Path(args.preprocessed_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    preprocessed_dir.mkdir(parents=True, exist_ok=True)

    reader = _preprocess_only(args.upscale_factor)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    saved = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.every == 0:
            if calibration.rotation_degrees != 0.0:
                frame = rotate_frame(frame, calibration.rotation_degrees)
            crop = frame[y:y + h, x:x + w]
            preprocessed = reader._preprocess(crop)

            name = f"frame_{idx:05d}.png"
            cv2.imwrite(str(raw_dir / name), crop)
            cv2.imwrite(str(preprocessed_dir / name), preprocessed)
            saved += 1
        idx += 1

    cap.release()
    print(f"Read {idx}/{total} frames, saved {saved} crops to '{raw_dir}' and '{preprocessed_dir}'.")


if __name__ == "__main__":
    main()
