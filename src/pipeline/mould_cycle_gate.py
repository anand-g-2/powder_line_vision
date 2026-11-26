"""
src/pipeline/mould_cycle_gate.py

Pour-order decision for ONE mould cycle at Station 2: blue plates, then
red plates. The decision is about what went into THIS mould:

  WAIT_FIRST  --first colour-->   WAIT_SECOND
  WAIT_FIRST  --second colour-->  FAILED   (reversed order)
  WAIT_SECOND --second colour-->  PASSED   (correct order -> OK)
  WAIT_SECOND --first colour-->   FAILED   (first colour poured twice)
  WAIT_SECOND --tick() past
                second_pour_timeout_seconds--> FAILED (second colour never came)
  PASSED      --any pour-->       FAILED   (extra pour after a PASS)
  FAILED      --any pour-->       FAILED   (stays failed)
  any state   --end_cycle()-->    WAIT_FIRST

The decision stays in force until end_cycle() (when that happens is up
to the caller -- see pour_sequence_station.py), so a FAIL can't be
cleared by pouring the right colours afterwards. With no
second_pour_timeout_seconds, WAIT_SECOND waits for as long as the
operator takes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import structlog

from src.pipeline.data_types import Decision

log = structlog.get_logger(__name__)


class CycleState(str, Enum):
    WAIT_FIRST = "WAIT_FIRST"
    WAIT_SECOND = "WAIT_SECOND"
    PASSED = "PASSED"
    FAILED = "FAILED"


@dataclass
class CycleDecision:
    """Emitted when a cycle's decision is made or changes (PASS, FAIL, or
    a PASS revoked to FAIL)."""
    decision: Decision
    reason: str
    pours: list[str]
    timestamp: float


@dataclass
class CycleSummary:
    """Emitted by end_cycle(). `decision` is None for an incomplete cycle."""
    decision: Decision | None
    reason: str
    pours: list[str] = field(default_factory=list)


class MouldCycleGate:
    def __init__(self, pour_sequence: tuple[str, str], second_pour_timeout_seconds: float | None = None) -> None:
        """
        Args:
            pour_sequence: (first_color, second_color) -- the only order
                that PASSes.
            second_pour_timeout_seconds: FAIL if the second colour hasn't
                been poured this long after the first pour FINISHED (see
                tick()). None waits forever.
        """
        if len(pour_sequence) != 2 or pour_sequence[0] == pour_sequence[1]:
            raise ValueError(f"pour_sequence must be two distinct colors, got {pour_sequence!r}")
        if second_pour_timeout_seconds is not None and second_pour_timeout_seconds <= 0:
            raise ValueError(f"second_pour_timeout_seconds must be > 0, got {second_pour_timeout_seconds}")
        self.first_color, self.second_color = pour_sequence
        self.second_pour_timeout_seconds = second_pour_timeout_seconds
        self.state = CycleState.WAIT_FIRST
        self.pours: list[str] = []
        self._reason = ""
        self._first_pour_timestamp: float | None = None

    @property
    def decision(self) -> Decision | None:
        """Current decision for this mould, if one has been made -- what
        the OK/NC output should reflect."""
        if self.state == CycleState.PASSED:
            return Decision.PASS
        if self.state == CycleState.FAILED:
            return Decision.FAIL
        return None

    @property
    def reason(self) -> str:
        """Why the current decision was made; empty while undecided."""
        return self._reason

    def submit(self, class_name: str, timestamp: float) -> CycleDecision | None:
        if class_name not in (self.first_color, self.second_color):
            log.warning("mould_cycle_gate.unrecognized_class", class_name=class_name)
            return None
        self.pours.append(class_name)

        if self.state == CycleState.WAIT_FIRST:
            if class_name == self.first_color:
                self.state = CycleState.WAIT_SECOND
                self._first_pour_timestamp = timestamp
                return None
            return self._fail(f"{class_name} poured before {self.first_color} -- reversed order", timestamp)

        if self.state == CycleState.WAIT_SECOND:
            if class_name == self.second_color:
                self.state = CycleState.PASSED
                self._reason = f"{self.first_color} then {self.second_color} -- correct order"
                return CycleDecision(Decision.PASS, self._reason, list(self.pours), timestamp)
            return self._fail(f"{self.first_color} poured twice before {self.second_color}", timestamp)

        if self.state == CycleState.PASSED:
            return self._fail(f"extra {class_name} pour after a completed sequence", timestamp)

        log.info("mould_cycle_gate.pour_after_fail", class_name=class_name)
        return None

    def tick(self, timestamp: float, first_color_last_seen: float | None = None) -> CycleDecision | None:
        """Call on every frame: FAILs a WAIT_SECOND that has waited longer
        than second_pour_timeout_seconds. submit() alone can't catch
        this, since nothing is submitted while nothing is being poured.

        The wait is timed from when the first colour was last seen
        (`first_color_last_seen`), not from when its pour was confirmed:
        pouring a pair of blue plates itself takes a few seconds, and on
        real footage a normal blue -> red took 10.3 s onset-to-onset but
        only ~8 s from the blue plates leaving to the red arriving."""
        if (
            self.state != CycleState.WAIT_SECOND
            or self.second_pour_timeout_seconds is None
            or self._first_pour_timestamp is None
        ):
            return None
        started = max(self._first_pour_timestamp, first_color_last_seen or self._first_pour_timestamp)
        if timestamp - started <= self.second_pour_timeout_seconds:
            return None
        return self._fail(
            f"no {self.second_color} detected for more than {self.second_pour_timeout_seconds:g} s "
            f"after {self.first_color}",
            timestamp,
        )

    def end_cycle(self) -> CycleSummary:
        """Call when the cycle ends (see pour_sequence_station.py for when).
        Returns this cycle's summary and
        starts a fresh one."""
        decision = self.decision
        if decision is None:
            reason = "incomplete -- press stroke before the sequence finished" if self.pours else "no pours seen"
        else:
            reason = self._reason
        summary = CycleSummary(decision, reason, list(self.pours))
        self.state = CycleState.WAIT_FIRST
        self.pours = []
        self._reason = ""
        self._first_pour_timestamp = None
        return summary

    def _fail(self, reason: str, timestamp: float) -> CycleDecision:
        self.state = CycleState.FAILED
        self._reason = reason
        return CycleDecision(Decision.FAIL, reason, list(self.pours), timestamp)
