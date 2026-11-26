"""
scripts/evaluate_pour_logic.py

Offline test of Station 2's pour-order logic (ColourEventDetector ->
MouldCycleGate, reset by PressStrokeDetector) against recorded videos.

Step 1 runs the detector once per video on the pour-zone crop and caches
a timeline (detections + ROI brightness per processed frame) as JSON.
Step 2 replays the logic over a SPLICE of timeline segments, re-timed to
be continuous -- so failure cases can be manufactured from correct
footage, e.g. starting a video at its first red pour (reversed order) or
cutting out a red pour (blue twice).

Usage:
    python -m scripts.evaluate_pour_logic timeline --video v3.mp4 --roi pour_zone_v3.json --weights best.pt --out runs/timelines/v3.json
    python -m scripts.evaluate_pour_logic replay --timeline v3=runs/timelines/v3.json --segments v3:11.5-
    python -m scripts.evaluate_pour_logic replay --timeline v3=runs/timelines/v3.json --segments v3:0-11.5 v3:57.5-
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from src.detection.plate_detector import PlateDetection
from src.pipeline.colour_event_detector import ColourEventDetector
from src.pipeline.mould_cycle_gate import MouldCycleGate
from src.presence.press_stroke_detector import PressStrokeDetector, roi_brightness

POUR_SEQUENCE = ("yellow_plate", "red_plate")


def build_timeline(video: str, roi_path: str, weights: str, out: Path, stride: int, imgsz: int, min_conf: float) -> None:
    from ultralytics import YOLO

    model = YOLO(weights, task="detect")
    x, y, w, h = json.loads(Path(roi_path).read_text())["pour_zone"]
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    samples, idx = [], 0
    while cap.grab():
        if idx % stride == 0:
            _, frame = cap.retrieve()
            crop = frame[y:y + h, x:x + w]
            r = model.predict(crop, imgsz=imgsz, conf=min_conf, verbose=False)[0]
            dets = [[model.names[int(c)], round(float(s), 3)] for c, s in zip(r.boxes.cls, r.boxes.conf)]
            samples.append({"t": round(idx / fps, 3), "dets": dets, "brightness": round(roi_brightness(crop), 1)})
        idx += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"video": video, "fps": fps, "stride": stride, "samples": samples}))
    print(f"{video}: {len(samples)} samples -> {out}")


def _splice(timelines: dict[str, list[dict]], segments: list[str]) -> list[dict]:
    """'v3:11.5-' / 'v3:0-11.5' / 'v3' -> one continuous, re-timed sample list."""
    out, offset = [], 0.0
    for seg in segments:
        name, _, span = seg.partition(":")
        lo, _, hi = (span or "-").partition("-")
        lo, hi = float(lo or 0), float(hi or "inf")
        part = [s for s in timelines[name] if lo <= s["t"] < hi]
        if not part:
            continue
        base = part[0]["t"]
        out += [{**s, "t": round(offset + s["t"] - base, 3), "src": f"{name}@{s['t']:.1f}s"} for s in part]
        offset = out[-1]["t"] + (part[1]["t"] - part[0]["t"] if len(part) > 1 else 0.1)
    return out


def replay(samples: list[dict], confidence: float, verbose: bool, sequence: tuple[str, str] = POUR_SEQUENCE) -> list[str]:
    events = ColourEventDetector(sequence)
    press = PressStrokeDetector()
    gate = MouldCycleGate(sequence)
    log = []
    for s in samples:
        dets = [PlateDetection(class_name=c, confidence=p) for c, p in s["dets"] if p >= confidence]
        for e in events.update(dets, s["t"]):
            line = f"{s['t']:7.1f}s  pour {e.class_name:<10} ({e.max_plates} plate(s), conf {e.mean_confidence:.2f}, src {s['src']})"
            result = gate.submit(e.class_name, s["t"])
            if result is not None:
                line += f"  ->  {result.decision.value}: {result.reason}"
            log.append(line)
        if press.update(s["brightness"], s["t"]):
            summary = gate.end_cycle()
            events.reset()
            decision = summary.decision.value if summary.decision else "INCOMPLETE"
            log.append(f"{s['t']:7.1f}s  PRESS STROKE (src {s['src']})  ->  cycle closed: {decision} {summary.pours}")
    log.append(f"   end of footage -- open cycle state: {gate.state.value} {gate.pours}")
    if verbose:
        print("\n".join(log))
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("timeline")
    t.add_argument("--video", required=True)
    t.add_argument("--roi", required=True)
    t.add_argument("--weights", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--stride", type=int, default=2, help="Process every Nth frame (2 = 15 fps for a 30 fps video).")
    t.add_argument("--imgsz", type=int, default=416)
    t.add_argument("--min-conf", type=float, default=0.05,
                   help="Lowest confidence cached; replay --confidence filters above it, so keep this below any threshold you want to try.")
    r = sub.add_parser("replay")
    r.add_argument("--timeline", nargs="+", required=True, help="name=path pairs, e.g. v3=runs/timelines/v3.json")
    r.add_argument("--segments", nargs="+", required=True, help="name[:start-end] in seconds, spliced in order")
    r.add_argument("--confidence", type=float, default=0.5)
    r.add_argument("--sequence", nargs=2, default=list(POUR_SEQUENCE), metavar=("FIRST", "SECOND"),
                   help="Pour order as detector class names (default: yellow_plate red_plate).")
    args = parser.parse_args()

    if args.cmd == "timeline":
        build_timeline(args.video, args.roi, args.weights, Path(args.out), args.stride, args.imgsz, args.min_conf)
    else:
        timelines = {}
        for pair in args.timeline:
            name, _, path = pair.partition("=")
            timelines[name] = json.loads(Path(path).read_text())["samples"]
        replay(_splice(timelines, args.segments), args.confidence, verbose=True, sequence=tuple(args.sequence))


if __name__ == "__main__":
    main()
