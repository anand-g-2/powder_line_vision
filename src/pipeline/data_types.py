"""
Canonical data types for Station 1 — Weighing Verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path


class Decision(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


@dataclass
class WeightReading:
    """One OCR read of the scale's display. `value` is None if OCR
    couldn't extract a usable number from the display crop."""
    value: float | None
    raw_text: str | None
    confidence: float
    timestamp: datetime


@dataclass
class WeighingEvent:
    """A logged PASS/FAIL decision for one weighing episode (one
    plate's placement-to-removal lifecycle). PASS fires the moment a
    stable reading lands within `tolerance` of `target`; FAIL fires
    only once the plate is confirmed removed without ever landing in
    tolerance (`reading` is then the last stable numeric reading seen
    during that episode). `snapshot_path` is set only for PASS
    decisions with a snapshot writer configured — the full frame saved
    as audit evidence. `batch_complete` is True on the PASS event that
    fills the last remaining slot across all configured targets (see
    `StationConfig.targets`) — the "two ~10.0 and two ~69.0 readings in
    sequence" success signal."""
    decision: Decision
    reading: WeightReading
    target: float
    tolerance: float
    timestamp: datetime
    reason: str | None = None
    snapshot_path: Path | None = None
    batch_complete: bool = False
