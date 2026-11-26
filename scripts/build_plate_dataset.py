"""
scripts/build_plate_dataset.py

Builds the YOLO train/val dataset for the Station 2 plate detector from
ROI crops extracted by extract_roi_frames.py and labeled in labelImg.

Split is by POUR EVENT, not by image: kept crops from one pour are
near-duplicates, so a per-image split would leak them into val and
inflate the score. Labeled crops from the same video whose frame
numbers are within `--event-gap` of each other form one event. Val
events are chosen per video AND per plate colour (every `--val-every`th
event of each colour, starting from the second) -- each pour is a single
colour and blue/red pours alternate, so picking every Nth event overall
can land on one colour only and leave the other out of val entirely.

Images with no label file are treated as background (empty label),
EXCEPT those within `--neighbour` kept crops of a labeled one -- the
labeling pass skipped some plates entering/leaving the pour, and
training on those as "no plate" would teach the model to miss them.

Usage:
    python -m scripts.build_plate_dataset --src plate_labeling/v3 --out data/station2_plates_v3
"""
from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

CLASS_NAMES = ["blue_plate", "red_plate"]


def _parse(stem: str) -> tuple[str, int]:
    tag, frame = stem.rsplit("_", 1)
    return tag, int(frame)


def build(src: Path, out: Path, event_gap: int, val_every: int, neighbour: int, background_val_block: int) -> None:
    images = sorted((src / "candidates").glob("*.jpg"))
    labeled = {p.stem for p in (src / "labels").glob("*.txt") if p.stem != "classes"}

    by_video: dict[str, list[str]] = defaultdict(list)
    for p in images:
        by_video[_parse(p.stem)[0]].append(p.stem)

    split: dict[str, str] = {}
    excluded: set[str] = set()
    n_events = {"train": 0, "val": 0}
    for tag, stems in by_video.items():
        stems.sort(key=lambda s: _parse(s)[1])
        # Group labeled crops into pour events.
        events: list[list[str]] = []
        last_frame = None
        for s in stems:
            if s not in labeled:
                continue
            frame = _parse(s)[1]
            if last_frame is None or frame - last_frame > event_gap:
                events.append([])
            events[-1].append(s)
            last_frame = frame
        # Pick val events per colour (an event's colour = its majority class).
        seen_per_class: dict[int, int] = defaultdict(int)
        for event in events:
            classes = [int(line.split()[0]) for s in event
                       for line in (src / "labels" / f"{s}.txt").read_text().splitlines() if line.strip()]
            colour = max(set(classes), key=classes.count) if classes else -1
            part = "val" if seen_per_class[colour] % val_every == 1 else "train"
            seen_per_class[colour] += 1
            n_events[part] += 1
            for s in event:
                split[s] = part
        # Unlabeled crops next to a labeled one are ambiguous -- drop them.
        for i, s in enumerate(stems):
            if s in labeled:
                for j in range(max(0, i - neighbour), min(len(stems), i + neighbour + 1)):
                    if stems[j] not in labeled:
                        excluded.add(stems[j])
        for s in stems:
            if s not in labeled and s not in excluded:
                split[s] = "val" if (_parse(s)[1] // background_val_block) % val_every == val_every - 1 else "train"

    if out.exists():
        shutil.rmtree(out)
    counts = defaultdict(lambda: [0, 0])
    for stem, part in split.items():
        (out / "images" / part).mkdir(parents=True, exist_ok=True)
        (out / "labels" / part).mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "candidates" / f"{stem}.jpg", out / "images" / part / f"{stem}.jpg")
        label_src = src / "labels" / f"{stem}.txt"
        text = label_src.read_text() if stem in labeled else ""
        (out / "labels" / part / f"{stem}.txt").write_text(text)
        counts[part][0 if stem in labeled else 1] += 1

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    (out / "dataset.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")
    for part in ("train", "val"):
        print(f"{part}: {counts[part][0]} labeled ({n_events[part]} pour events) + {counts[part][1]} background")
    print(f"excluded {len(excluded)} ambiguous unlabeled crops next to pours")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="plate_labeling/v3")
    parser.add_argument("--out", default="data/station2_plates_v3")
    parser.add_argument("--event-gap", type=int, default=90, help="Max frame gap between labeled crops of one pour event.")
    parser.add_argument("--val-every", type=int, default=4, help="Every Nth event (per video) goes to val.")
    parser.add_argument("--neighbour", type=int, default=2, help="Drop unlabeled crops within this many kept crops of a labeled one.")
    parser.add_argument("--background-val-block", type=int, default=1500, help="Background crops are split in blocks of this many frames.")
    args = parser.parse_args()
    build(Path(args.src), Path(args.out), args.event_gap, args.val_every, args.neighbour, args.background_val_block)


if __name__ == "__main__":
    main()
