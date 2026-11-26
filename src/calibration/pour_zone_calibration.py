"""
src/calibration/pour_zone_calibration.py

Defines the one calibrated region Station 2 needs, per §5.3 of the
design proposal: the pour-zone region anchors both detection AND the
*sequence* logic to the physical location that actually matters --
near the machine's inlet -- so a plate just passing through on its way
to a bench never counts as a pour, and the detector never has to
search the full field of view for one (see
src/pipeline/pour_sequence_station.py._detect_in_pour_zone).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from src.calibration.station_calibration import Region

# Where the CLI tool (calibrate_pour_zone.py, via --out) and the webapp's
# Calibration tab both read/write by default -- repo root, alongside
# calibration.json. Purely a shared convenience constant; the CLI's --out
# flag can still point anywhere.
DEFAULT_POUR_ZONE_PATH = Path(__file__).resolve().parent.parent.parent / "pour_zone.json"


@dataclass(frozen=True)
class PourZoneCalibration:
    pour_zone: Region
    # Same meaning as StationCalibration.rotation_degrees (see
    # rotate_frame): the pour zone is marked on, and the pipeline runs
    # on, frames already rotated by this much. 0.0 = no rotation.
    rotation_degrees: float = 0.0

    def __post_init__(self) -> None:
        if len(self.pour_zone) != 4:
            raise ValueError(f"pour_zone must be an (x, y, w, h) tuple, got {self.pour_zone!r}")
        _, _, w, h = self.pour_zone
        if w <= 0 or h <= 0:
            raise ValueError(f"pour_zone must have positive width/height, got {self.pour_zone!r}")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> PourZoneCalibration:
        return cls(pour_zone=tuple(data["pour_zone"]), rotation_degrees=data.get("rotation_degrees", 0.0))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> PourZoneCalibration:
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)
