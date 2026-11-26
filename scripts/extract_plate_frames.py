"""
scripts/extract_plate_frames.py

Extracts candidate frames for Station 2 plate-detector labeling from one
or more real recordings. Saves FULL, uncropped frames -- deliberately
NOT cropped to the pour zone, since PlateColorDetector.detect_all() runs
on the full frame in production (src/detection/plate_detector.py's own
docstring) and the tracker needs a plate's whole trajectory, not just
the moment it's inside the calibrated zone. See the project plan for
the full reasoning.

Usage:
    python -m scripts.extract_plate_frames --video "path/to/video1.mp4" --tag angle1 --every 60 --out plate_labeling/candidates
    python -m scripts.extract_plate_frames --video "path/to/video2.mp4" --tag angle2 --every 60 --out plate_labeling/candidates
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract_frames(video_path: str, tag: str, every: int, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    saved = 0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % every == 0:
            cv2.imwrite(str(out_dir / f"{tag}_{idx:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        idx += 1

    cap.release()
    print(f"{video_path}: read {idx} frames, saved {saved} candidates to {out_dir}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to the source video.")
    parser.add_argument("--tag", required=True, help="Short tag identifying this video (used as a filename prefix).")
    parser.add_argument("--every", type=int, default=60, help="Save every Nth frame (default: 60, ~2s at 30fps).")
    parser.add_argument("--out", default="plate_labeling/candidates", help="Output directory for candidate frames.")
    args = parser.parse_args()

    extract_frames(args.video, args.tag, args.every, Path(args.out))


if __name__ == "__main__":
    main()
