"""
scripts/extract_roi_frames.py

Extracts candidate labeling images for the Station 2 plate model from a
recording, CROPPED to that recording's calibrated pour zone -- the only
region the model sees in production (pour_sequence_station.py's
`_detect_in_pour_zone`). Unlike extract_plate_frames.py's fixed stride,
frames are kept only when the crop has changed visibly since the last
kept one, so the long idle stretches (press closed, empty mould) don't
flood the dataset; a `--max-gap` still keeps the odd idle frame as a
negative.

Each crop's ROI is randomly jittered (shift and scale) so the model
tolerates a pour zone drawn slightly differently at install time. The
exact crop box used is written to a manifest CSV so labels can be mapped
back to full-frame coordinates if ever needed.

Usage:
    python -m scripts.extract_roi_frames --video "path/to/video.mp4" --roi pour_zone_v1.json --tag v1 --out plate_labeling/v3/candidates
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np


def jitter_roi(roi: tuple[int, int, int, int], frame_w: int, frame_h: int, amount: float, rng: random.Random) -> tuple[int, int, int, int]:
    """Shifts and scales an (x, y, w, h) ROI by up to `amount` of its
    size, clamped to the frame."""
    x, y, w, h = roi
    scale = 1.0 + rng.uniform(-amount, amount)
    nw, nh = int(w * scale), int(h * scale)
    cx = x + w / 2 + rng.uniform(-amount, amount) * w
    cy = y + h / 2 + rng.uniform(-amount, amount) * h
    x0 = int(np.clip(cx - nw / 2, 0, frame_w - 1))
    y0 = int(np.clip(cy - nh / 2, 0, frame_h - 1))
    x1 = int(np.clip(x0 + nw, x0 + 1, frame_w))
    y1 = int(np.clip(y0 + nh, y0 + 1, frame_h))
    return x0, y0, x1 - x0, y1 - y0


def _thumb(crop: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(cv2.resize(crop, (64, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)


def extract(video: str, roi: tuple[int, int, int, int], tag: str, out_dir: Path, stride: int, diff_threshold: float,
            min_gap: int, max_gap: int, jitter: float, seed: int, dry_run: bool, full_frame: bool = False) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video}")
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x, y, w, h = roi

    manifest_path = out_dir / "manifest.csv"
    new_manifest = not manifest_path.exists()
    manifest = None if dry_run else manifest_path.open("a", newline="")
    writer = None if dry_run else csv.writer(manifest)
    if writer is not None and new_manifest:
        writer.writerow(["file", "video", "frame", "crop_x", "crop_y", "crop_w", "crop_h"])

    last_thumb, last_idx, saved, idx = None, -max_gap, 0, 0
    while cap.grab():
        if idx % stride == 0:
            _, frame = cap.retrieve()
            thumb = _thumb(frame[y:y + h, x:x + w])
            gap = idx - last_idx
            changed = last_thumb is None or float(np.abs(thumb - last_thumb).mean()) > diff_threshold
            if gap >= max_gap or (changed and gap >= min_gap):
                if not dry_run:
                    jx, jy, jw, jh = (0, 0, fw, fh) if full_frame else jitter_roi(roi, fw, fh, jitter, rng)
                    name = f"{tag}_{idx:06d}.jpg"
                    cv2.imwrite(str(out_dir / name), frame[jy:jy + jh, jx:jx + jw], [cv2.IMWRITE_JPEG_QUALITY, 95])
                    writer.writerow([name, Path(video).name, idx, jx, jy, jw, jh])
                last_thumb, last_idx = thumb, idx
                saved += 1
        idx += 1

    cap.release()
    if manifest is not None:
        manifest.close()
    print(f"{video}: read {idx} frames, {'would save' if dry_run else 'saved'} {saved} crops to {out_dir}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True)
    parser.add_argument("--roi", required=True, help="Pour-zone JSON from calibrate_pour_zone ({'pour_zone': [x, y, w, h]}).")
    parser.add_argument("--tag", required=True, help="Filename prefix identifying this video.")
    parser.add_argument("--out", default="plate_labeling/v3/candidates")
    parser.add_argument("--stride", type=int, default=2, help="Only consider every Nth frame (default 2).")
    parser.add_argument("--diff-threshold", type=float, default=6.0, help="Mean abs grey-level change (0-255) on a 64x48 thumbnail that counts as 'changed'.")
    parser.add_argument("--min-gap", type=int, default=10, help="Minimum frames between kept crops.")
    parser.add_argument("--max-gap", type=int, default=300, help="Keep a crop at least this often even if nothing changed (idle negatives).")
    parser.add_argument("--jitter", type=float, default=0.07, help="Max ROI shift/scale as a fraction of its size.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Only report how many crops would be saved.")
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Save the whole frame instead of a jittered ROI crop (frames are still picked by change inside "
        "the ROI). For labeling once on full frames, then cutting ROI crops with scripts/build_mixed_plate_dataset.py.",
    )
    args = parser.parse_args()

    roi = tuple(json.loads(Path(args.roi).read_text())["pour_zone"])
    extract(args.video, roi, args.tag, Path(args.out), args.stride, args.diff_threshold,
            args.min_gap, args.max_gap, args.jitter, args.seed, args.dry_run, args.full_frame)


if __name__ == "__main__":
    main()
