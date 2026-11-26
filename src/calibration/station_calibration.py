"""
src/calibration/station_calibration.py

Defines the two calibrated regions Station 1 needs, per the "camera and
scale are rigidly fixed to each other" premise in §04 of the design
proposal: the weighing region (where a plate lands, used to gate on
presence) and the display region (the scale's digital readout, cropped
before OCR). Calibrated once per install and persisted to disk.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

Region = tuple[int, int, int, int]  # (x, y, w, h) in frame pixels

# Where the CLI tool (calibrate_station.py, via --out) and the webapp's
# Calibration tab both read/write by default -- repo root, alongside
# pour_zone.json. Purely a shared convenience constant; the CLI's --out
# flag can still point anywhere.
DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parent.parent.parent / "calibration.json"


def rotate_frame(frame: np.ndarray, degrees: float) -> np.ndarray:
    """Rotates `frame` around its center by `degrees` (cv2 convention:
    positive = counter-clockwise), keeping the same canvas size -- a
    small-angle straightening tool, not a general rotation (a large
    angle will clip corners, since the canvas doesn't expand to fit).
    A no-op passthrough at degrees == 0.0 (the common case).

    TEMPORARY: this exists to compensate for the camera's current
    physical tilt (see StationCalibration.rotation_degrees). Once the
    camera is re-mounted level, delete this function, the
    rotation_degrees field below, and its two call sites
    (calibrate_station.py, run_weighing_station.py)."""
    if degrees == 0.0:
        return frame
    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(frame, matrix, (w, h))


@dataclass(frozen=True)
class StationCalibration:
    weighing_region: Region
    display_region: Region
    # TEMPORARY, see rotate_frame() above -- 0.0 means "no rotation",
    # which is every calibration.json that predates this field.
    rotation_degrees: float = 0.0

    def __post_init__(self) -> None:
        for name, region in (
            ("weighing_region", self.weighing_region),
            ("display_region", self.display_region),
        ):
            if len(region) != 4:
                raise ValueError(f"{name} must be an (x, y, w, h) tuple, got {region!r}")
            _, _, w, h = region
            if w <= 0 or h <= 0:
                raise ValueError(f"{name} must have positive width/height, got {region!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> StationCalibration:
        return cls(
            weighing_region=tuple(data["weighing_region"]),
            display_region=tuple(data["display_region"]),
            rotation_degrees=data.get("rotation_degrees", 0.0),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> StationCalibration:
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)
