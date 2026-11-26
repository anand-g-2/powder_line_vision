"""
src/pipeline/sequence_gate.py

Implements the pour-sequence state machine from design proposal §5.3 /
Fig. 03: WaitFirst -> WaitSecond -> Pass/Fail -> WaitFirst. The only
PASS path is `pour_sequence[0]` followed by `pour_sequence[1]`; any
other order (reversed, or the same colour twice) resolves to FAIL --
and per Fig. 03, a wrong colour observed in WaitFirst fails
IMMEDIATELY, it never waits around for a second observation to
"complete" a bad pair. A WaitSecond that never sees a second pour
within `timeout_seconds` silently resets to WaitFirst -- no incident is
logged for a timeout, per the design table ("Reset, no incident
logged"): nothing wrong has been observed, just nothing observed a
second time.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import structlog

from src.pipeline.data_types import Decision

log = structlog.get_logger(__name__)


class SequenceState(str, Enum):
    WAIT_FIRST = "WAIT_FIRST"
    WAIT_SECOND = "WAIT_SECOND"


@dataclass
class SequenceResult:
    decision: Decision
    reason: str


class PourSequenceGate:
    def __init__(self, pour_sequence: tuple[str, str], timeout_seconds: float = 30.0) -> None:
        """
        Args:
            pour_sequence: (first_color, second_color) -- the only
                order that PASSes. Must be two distinct class names
                matching the plate detector's classes.
            timeout_seconds: How long WAIT_SECOND waits for a second
                pour before silently resetting to WAIT_FIRST.
        """
        if len(pour_sequence) != 2 or pour_sequence[0] == pour_sequence[1]:
            raise ValueError(f"pour_sequence must be two distinct colors, got {pour_sequence!r}")
        self.first_color, self.second_color = pour_sequence
        self.timeout_seconds = timeout_seconds
        self.state = SequenceState.WAIT_FIRST
        self._first_pour_timestamp: float | None = None

    def tick(self, timestamp: float) -> None:
        """Call once per frame regardless of whether a pour event fired
        this frame, so a WAIT_SECOND that never sees a second pour
        still times out -- `submit()` alone can't catch this, since
        nothing calls it while nothing is being detected."""
        if self.state == SequenceState.WAIT_SECOND and self._first_pour_timestamp is not None:
            if timestamp - self._first_pour_timestamp > self.timeout_seconds:
                log.info("sequence_gate.timeout_reset")
                self._reset()

    def submit(self, class_name: str, timestamp: float) -> SequenceResult | None:
        """
        Feeds one confirmed pour's plate colour. Returns a
        SequenceResult once the cycle resolves (PASS or FAIL); None
        while still waiting on the first or second pour, or if
        `class_name` isn't one of the two configured colors (logged and
        ignored, rather than treated as a sequence violation).
        """
        self.tick(timestamp)

        if class_name not in (self.first_color, self.second_color):
            log.warning("sequence_gate.unrecognized_class", class_name=class_name)
            return None

        if self.state == SequenceState.WAIT_FIRST:
            if class_name == self.first_color:
                self.state = SequenceState.WAIT_SECOND
                self._first_pour_timestamp = timestamp
                return None
            result = SequenceResult(
                Decision.FAIL, f"expected {self.first_color} first, got {class_name} instead -- reversed order"
            )
            self._reset()
            return result

        # WAIT_SECOND
        if class_name == self.second_color:
            result = SequenceResult(Decision.PASS, f"{self.first_color} then {self.second_color} -- correct order")
        else:
            result = SequenceResult(
                Decision.FAIL, f"{self.first_color} poured twice -- {self.second_color} was never poured"
            )
        self._reset()
        return result

    def reset(self) -> None:
        """Abandons the current cycle and returns to WAIT_FIRST without
        producing a SequenceResult -- for a caller that has already
        decided on its own FAIL (e.g. a mismatched pair of plates,
        src/pipeline/pour_sequence_station.py) and just needs the state
        machine to be ready for the next cycle, same as it would be
        after any other FAIL."""
        self._reset()

    def _reset(self) -> None:
        self.state = SequenceState.WAIT_FIRST
        self._first_pour_timestamp = None
