"""
scripts/build_mixed_plate_dataset.py

Builds a YOLO dataset for the Station 2 plate detector from two sources:

  - NEW: full frames labeled once in labelImg (extracted with
    `extract_roi_frames.py --full-frame`), cut here into pour-zone crops
    -- the only region the model sees in production -- with each box
    clipped to its crop. Labeling full frames means a pour zone redrawn
    later needs only a re-run of this script, not relabeling.
  - OLD: an earlier crop-labeled set (plate_labeling/v3 layout), reused
    as extra training data so the model sees more lighting conditions.

The split is made on the NEW video's FULL frames, by pour event (as in
build_plate_dataset.py), BEFORE cropping -- so jittered crops of one
frame can never land on both sides of it. Validation measures the
current camera setup only:

  val/      NEW val frames, one crop each at exactly the pour zone (what
            the station sees live).
  train/    NEW train frames x --crops-per-frame jittered crops (which
            also oversamples the new setup against the larger old set),
            plus every usable OLD crop.
  val_old/  OLD's own val crops -- a separate check that the old setups
            weren't forgotten (dataset_old.yaml).

Unlabeled frames next to a labeled one are dropped as ambiguous (the
labeling pass may have skipped a plate entering/leaving), for both
sources, exactly like build_plate_dataset.py.

Usage:
    python -m scripts.build_mixed_plate_dataset --frames plate_labeling/v4/frames --labels plate_labeling/v4/labels \
        --roi pour_zone.json --old plate_labeling/v3 --out data/station2_plates_v4
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

from scripts.build_plate_dataset import CLASS_NAMES, build as build_old
from scripts.extract_roi_frames import jitter_roi


def _frame_number(stem: str) -> int:
    return int(stem.rsplit("_", 1)[1])


def _read_boxes(label_path: Path, frame_w: int, frame_h: int) -> list[tuple[int, float, float, float, float]]:
    """YOLO-normalised labels -> (class, x0, y0, x1, y1) in pixels."""
    boxes = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        cls, cx, cy, w, h = line.split()
        cx, cy, w, h = float(cx) * frame_w, float(cy) * frame_h, float(w) * frame_w, float(h) * frame_h
        boxes.append((int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return boxes


def crop_labels(boxes, crop: tuple[int, int, int, int], min_visible: float) -> list[str]:
    """Clips full-frame boxes to `crop` (x, y, w, h); returns YOLO lines
    relative to the crop. A box is kept if at least `min_visible` of its
    area lies inside the crop -- a sliver of a plate at the crop edge is
    dropped rather than taught as a whole plate."""
    x, y, w, h = crop
    lines = []
    for cls, x0, y0, x1, y1 in boxes:
        area = (x1 - x0) * (y1 - y0)
        cx0, cy0, cx1, cy1 = max(x0, x), max(y0, y), min(x1, x + w), min(y1, y + h)
        if cx1 <= cx0 or cy1 <= cy0 or area <= 0 or (cx1 - cx0) * (cy1 - cy0) / area < min_visible:
            continue
        lines.append(
            f"{cls} {((cx0 + cx1) / 2 - x) / w:.6f} {((cy0 + cy1) / 2 - y) / h:.6f} {(cx1 - cx0) / w:.6f} {(cy1 - cy0) / h:.6f}"
        )
    return lines


def split_frames(stems: list[str], labeled: dict[str, list], event_gap: int, val_every: int, neighbour: int,
                 background_val_block: int) -> tuple[dict[str, str], set[str], dict[str, int]]:
    """Same rules as build_plate_dataset.build, for one video's frames:
    labeled frames grouped into pour events, every `val_every`th event
    per colour (starting from the second) goes to val; unlabeled frames
    within `neighbour` of a labeled one are excluded; the remaining
    background frames split by time block."""
    stems = sorted(stems, key=_frame_number)
    split, excluded, n_events = {}, set(), {"train": 0, "val": 0}
    events, last = [], None
    for s in stems:
        if s not in labeled:
            continue
        if last is None or _frame_number(s) - last > event_gap:
            events.append([])
        events[-1].append(s)
        last = _frame_number(s)
    seen = defaultdict(int)
    for event in events:
        classes = [b[0] for s in event for b in labeled[s]]
        colour = max(set(classes), key=classes.count) if classes else -1
        part = "val" if seen[colour] % val_every == 1 else "train"
        seen[colour] += 1
        n_events[part] += 1
        for s in event:
            split[s] = part
    for i, s in enumerate(stems):
        if s in labeled:
            for j in range(max(0, i - neighbour), min(len(stems), i + neighbour + 1)):
                if stems[j] not in labeled:
                    excluded.add(stems[j])
    for s in stems:
        if s not in labeled and s not in excluded:
            split[s] = "val" if (_frame_number(s) // background_val_block) % val_every == val_every - 1 else "train"
    return split, excluded, n_events


def build(frames_dir: Path, labels_dir: Path, roi: tuple[int, int, int, int], old_src: Path | None, out: Path,
          crops_per_frame: int, jitter: float, min_visible: float, event_gap: int, val_every: int, neighbour: int,
          background_val_block: int, seed: int) -> None:
    rng = random.Random(seed)
    frames = sorted(frames_dir.glob("*.jpg"))
    if not frames:
        raise SystemExit(f"no frames in {frames_dir}")
    probe = cv2.imread(str(frames[0]))
    fh, fw = probe.shape[:2]
    labeled = {
        p.stem: _read_boxes(p, fw, fh)
        for p in labels_dir.glob("*.txt")
        if p.stem != "classes" and (frames_dir / f"{p.stem}.jpg").exists()
    }
    # An empty label file (saved with no boxes) is an explicit "no plate",
    # not a pour -- treat it as background, not as a labeled event.
    labeled = {s: b for s, b in labeled.items() if b}
    # labelImg writes classes.txt next to its YOLO labels; the class
    # indices in them only mean something against that list (blue_plate
    # became yellow_plate at index 0 in v5).
    classes_txt = labels_dir / "classes.txt"
    class_names = [n.strip() for n in classes_txt.read_text().splitlines() if n.strip()] if classes_txt.exists() else CLASS_NAMES
    if old_src is not None and class_names != CLASS_NAMES:
        raise SystemExit(f"--old set uses classes {CLASS_NAMES}, but {classes_txt} has {class_names}")
    split, excluded, n_events = split_frames([p.stem for p in frames], labeled, event_gap, val_every, neighbour,
                                             background_val_block)

    if out.exists():
        shutil.rmtree(out)
    for part in ("train", "val", "val_old"):
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)

    counts = defaultdict(lambda: [0, 0])  # part -> [crops with plates, background crops]
    for p in frames:
        part = split.get(p.stem)
        if part is None:
            continue
        frame = cv2.imread(str(p))
        boxes = labeled.get(p.stem, [])
        # Only frames with plates are oversampled -- multiplying background
        # frames too would swamp the plate crops (~7 background : 1).
        n_crops = crops_per_frame if boxes else 1
        crops = [roi] if part == "val" else [jitter_roi(roi, fw, fh, jitter, rng) for _ in range(n_crops)]
        for k, (x, y, w, h) in enumerate(crops):
            name = f"{p.stem}_c{k}"
            lines = crop_labels(boxes, (x, y, w, h), min_visible)
            cv2.imwrite(str(out / "images" / part / f"{name}.jpg"), frame[y:y + h, x:x + w], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (out / "labels" / part / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            counts[part][0 if lines else 1] += 1

    if old_src is not None:
        # Reuse build_plate_dataset's own split/exclusion rules for the old
        # set, then fold its train into ours and keep its val separate.
        old_out = out / "_old_tmp"
        build_old(old_src, old_out, event_gap=90, val_every=4, neighbour=2, background_val_block=1500)
        for old_part, part in (("train", "train"), ("val", "val_old")):
            for img in (old_out / "images" / old_part).glob("*.jpg"):
                label = old_out / "labels" / old_part / f"{img.stem}.txt"
                shutil.copy2(img, out / "images" / part / img.name)
                shutil.copy2(label, out / "labels" / part / label.name)
                counts[part][0 if label.read_text().strip() else 1] += 1
        shutil.rmtree(old_out)

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(class_names))
    root = out.resolve().as_posix()
    (out / "dataset.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    (out / "dataset_old.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val_old\nnames:\n{names}\n")
    print(f"new video: {len(labeled)} labeled frames ({n_events['train']} train / {n_events['val']} val pour events), "
          f"{len(excluded)} ambiguous unlabeled frames excluded")
    for part in ("train", "val", "val_old"):
        print(f"{part}: {counts[part][0]} crops with plates + {counts[part][1]} background")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", required=True, help="Full frames from extract_roi_frames.py --full-frame.")
    parser.add_argument("--labels", required=True, help="labelImg YOLO .txt labels for those frames.")
    parser.add_argument("--roi", required=True, help="Pour-zone JSON the crops are cut from.")
    parser.add_argument("--old", default=None, help="Earlier crop-labeled set to add to training (e.g. plate_labeling/v3).")
    parser.add_argument("--out", required=True)
    parser.add_argument("--crops-per-frame", type=int, default=4, help="Jittered crops per NEW train frame with plates (background frames get 1).")
    parser.add_argument("--jitter", type=float, default=0.07, help="Max ROI shift/scale as a fraction of its size.")
    parser.add_argument("--min-visible", type=float, default=0.4, help="Min fraction of a box inside a crop to keep it.")
    parser.add_argument("--event-gap", type=int, default=45, help="Max frame gap within one pour event (45 = 3 s at 15 fps).")
    parser.add_argument("--val-every", type=int, default=4)
    parser.add_argument("--neighbour", type=int, default=2)
    parser.add_argument("--background-val-block", type=int, default=750, help="Background frames split in blocks of this many frames.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    roi = tuple(json.loads(Path(args.roi).read_text())["pour_zone"])
    build(Path(args.frames), Path(args.labels), roi, Path(args.old) if args.old else None, Path(args.out),
          args.crops_per_frame, args.jitter, args.min_visible, args.event_gap, args.val_every, args.neighbour,
          args.background_val_block, args.seed)


if __name__ == "__main__":
    main()
