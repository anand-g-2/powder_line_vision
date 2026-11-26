"""
src/calibration/calibrate_pour_zone.py

One-time interactive calibration for Station 2: an operator drags a
single rectangle over a reference frame marking the pour zone near the
machine's inlet (§5.3) -- the only region Station 2 anchors to a fixed
location; plate detection itself still runs on the full frame.

Reuses `select_region` and the frame-capture helper from
calibrate_station.py (Station 1's calibration tool) rather than
duplicating that ROI-selection/frame-loading logic -- both stations'
calibration flows are otherwise identical, they just save a different
number of regions.

    python -m src.calibration.calibrate_pour_zone --image station2_reference.jpg --out pour_zone.json
    python -m src.calibration.calibrate_pour_zone --camera 0 --out pour_zone.json
    python -m src.calibration.calibrate_pour_zone --video sample.mp4 --frame-index 0 --out pour_zone.json
"""
from __future__ import annotations

import argparse

import numpy as np
import structlog

from src.calibration.calibrate_station import _capture_reference_frame, select_region
from src.calibration.pour_zone_calibration import PourZoneCalibration

log = structlog.get_logger(__name__)


def calibrate_pour_zone(frame: np.ndarray) -> PourZoneCalibration:
    """Runs the single-region interactive calibration flow against a
    reference frame and returns the resulting PourZoneCalibration."""
    log.info("calibration.select_pour_zone")
    pour_zone = select_region(frame, "Select POUR ZONE - Enter to confirm, Esc to cancel")

    calibration = PourZoneCalibration(pour_zone=pour_zone)
    log.info("calibration.complete", pour_zone=pour_zone)
    return calibration


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Station 2's pour zone region.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int, help="Camera index to grab a reference frame from.")
    source.add_argument("--image", type=str, help="Path to a reference image instead of a live camera.")
    source.add_argument("--video", type=str, help="Path to a recorded video to grab a reference frame from.")
    parser.add_argument("--frame-index", type=int, default=0, help="Frame number to grab when using --video.")
    parser.add_argument("--out", type=str, required=True, help="Path to write the calibration JSON to.")
    args = parser.parse_args()

    frame = _capture_reference_frame(args.camera, args.image, args.video, args.frame_index)
    calibration = calibrate_pour_zone(frame)
    calibration.save(args.out)
    log.info("calibration.saved", path=args.out)


if __name__ == "__main__":
    main()
