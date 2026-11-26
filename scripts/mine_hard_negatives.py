"""
scripts/mine_hard_negatives.py

Finds likely false positives of a trained plate detector, for adding back
as background (empty-label) training images -- the standard fix for a
fixed scene object the model keeps mistaking for a plate (e.g. the
orange-red pillar inside the Station 2 pour zone).

Runs the detector over unlabeled ROI crops (extract_roi_frames.py output)
and keeps every crop with a detection that is more than `--pour-margin`
frames away from any labeled crop of the same video, i.e. outside every
known pour event. Those are written to numbered contact sheets for a
human to check -- the labeling pass missed some real plates, so a
detection away from a labeled pour is only *probably* false.

Usage:
    python -m scripts.mine_hard_negatives --weights best.pt --images plate_labeling/v3/mining --labels plate_labeling/v3/labels --out plate_labeling/v3/hard_negatives
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

COLOURS = {0: (255, 200, 0), 1: (0, 0, 255)}
SHORT = {0: "B", 1: "R"}


def _parse(stem: str) -> tuple[str, int]:
    tag, frame = stem.rsplit("_", 1)
    return tag[:2], int(frame)  # "v1m" mining crops share video "v1" with "v1" candidates


def mine(weights: str, image_dirs: list[Path], labels_dir: Path, out: Path, imgsz: int, conf: float,
         pour_margin: int, tiles_per_sheet: int) -> None:
    labeled_frames: dict[str, list[int]] = defaultdict(list)
    for p in labels_dir.glob("*.txt"):
        if p.stem != "classes" and p.read_text().strip():
            video, frame = _parse(p.stem)
            labeled_frames[video].append(frame)

    model = YOLO(weights)
    hits = []
    for d in image_dirs:
        for r in model.predict(str(d), imgsz=imgsz, conf=conf, verbose=False, stream=True):
            stem = Path(r.path).stem
            if (labels_dir / f"{stem}.txt").exists() or len(r.boxes) == 0:
                continue
            video, frame = _parse(stem)
            if any(abs(frame - f) <= pour_margin for f in labeled_frames[video]):
                continue
            boxes = [(int(c), b.int().tolist(), float(s)) for c, b, s in zip(r.boxes.cls, r.boxes.xyxy, r.boxes.conf)]
            hits.append((Path(r.path), boxes))

    out.mkdir(parents=True, exist_ok=True)
    with (out / "hits.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "file", "detections"])
        for i, (path, boxes) in enumerate(hits):
            w.writerow([i, path.as_posix(), " ".join(f"{SHORT[c]}:{s:.2f}" for c, _, s in boxes)])

    tiles = []
    for i, (path, boxes) in enumerate(hits):
        im = cv2.imread(str(path))
        for c, b, s in boxes:
            cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), COLOURS[c], 5)
            cv2.putText(im, f"{SHORT[c]} {s:.2f}", (b[0] + 5, b[1] + 45), 0, 1.5, COLOURS[c], 4)
        im = cv2.resize(im, (320, 240))
        cv2.rectangle(im, (0, 0), (70, 34), (0, 0, 0), -1)
        cv2.putText(im, f"#{i}", (4, 26), 0, 0.9, (0, 255, 255), 2)
        tiles.append(im)
    cols = 6
    for k in range(0, len(tiles), tiles_per_sheet):
        page = tiles[k:k + tiles_per_sheet]
        page += [np.zeros_like(tiles[0])] * (-len(page) % cols)
        sheet = np.vstack([np.hstack(page[r:r + cols]) for r in range(0, len(page), cols)])
        cv2.imwrite(str(out / f"sheet_{k // tiles_per_sheet}.jpg"), sheet)

    by_class = defaultdict(int)
    for _, boxes in hits:
        for c, _, _ in boxes:
            by_class[SHORT[c]] += 1
    print(f"{len(hits)} crops with detections outside known pours ({dict(by_class)}); sheets + hits.csv in {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", nargs="+", required=True, help="Directories of unlabeled ROI crops.")
    parser.add_argument("--labels", default="plate_labeling/v3/labels")
    parser.add_argument("--out", default="plate_labeling/v3/hard_negatives")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--conf", type=float, default=0.25, help="Lower than deployment, to catch near-misses too.")
    parser.add_argument("--pour-margin", type=int, default=150, help="Ignore crops within this many frames of a labeled crop.")
    parser.add_argument("--tiles-per-sheet", type=int, default=36)
    args = parser.parse_args()
    mine(args.weights, [Path(d) for d in args.images], Path(args.labels), Path(args.out),
         args.imgsz, args.conf, args.pour_margin, args.tiles_per_sheet)


if __name__ == "__main__":
    main()
