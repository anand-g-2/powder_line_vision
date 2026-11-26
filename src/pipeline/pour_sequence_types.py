"""
Canonical data types for Station 2 -- Pour Sequence Verification.
Decision is shared with Station 1 (src/pipeline/data_types.py) -- the
same PASS/FAIL vocabulary applies, only what produced it differs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.pipeline.data_types import Decision


@dataclass
class PourEvent:
    """One debounced pour seen in the pour zone (src/pipeline/
    colour_event_detector.py) -- normally a pair of same-colour plates
    poured together. `max_plates` is the most plates of that colour seen
    in a single frame at onset, kept for audit only: the decision does
    not depend on it."""
    class_name: str
    confidence: float
    max_plates: int
    timestamp: datetime


@dataclass
class SequenceEvent:
    """A PASS/FAIL decision for the current mould cycle (src/pipeline/
    mould_cycle_gate.py). Emitted when the decision is made, and again
    if it changes (a PASS turned into a FAIL by an extra pour before the
    press). `pours` is every pour of the cycle so far, in order."""
    decision: Decision
    pours: list[PourEvent]
    reason: str
    timestamp: datetime
    snapshot_path: Path | None = None


@dataclass
class CycleRecord:
    """Summary of a mould cycle, closed by the press stroke. `decision`
    is None for an incomplete cycle (the press came down before the
    sequence finished)."""
    decision: Decision | None
    pours: list[PourEvent] = field(default_factory=list)
    reason: str = ""
    timestamp: datetime | None = None
