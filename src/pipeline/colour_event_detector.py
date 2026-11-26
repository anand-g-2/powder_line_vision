"""
src/pipeline/colour_event_detector.py

Turns per-frame plate detections (already cropped to the pour zone)
into debounced POUR EVENTS, one per pour, with no multi-object tracker.

Real footage (WIN_20261005_11_37_12_Pro.mp4) showed why a tracker isn't
needed for the sequence decision: inside the pour-zone ROI a pour shows
up as one solid 1.5-2 s block of same-colour detections (usually both
plates of the pair), with no stray detections anywhere else in the
cycle. So each colour is debounced independently over a short time
window:

  - ONSET: a colour is present (any detection of that class) in at
    least `min_fraction` of the samples seen in the last
    `window_seconds`, with at least `min_samples` samples -- a one-off
    false detection never qualifies. The event is emitted at onset, so
    the sequence decision doesn't wait for the pour to finish.
  - END: the colour has been absent for `end_gap_seconds`. This bridges
    a brief dropout mid-pour (dark blue plates filling the ROI, a hand
    covering a plate) so one pour never counts twice -- a second event
    of the same colour needs a genuine gap first.

Windows are time-based, not frame-count-based, so the same settings
hold whether the detector runs on every frame or on every Nth.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from src.detection.plate_detector import PlateDetection


@dataclass
class ColourEvent:
    """One debounced pour of `class_name`, emitted at onset."""
    class_name: str
    start_timestamp: float
    confirmed_timestamp: float
    # Most plates of this colour seen in a single frame within the onset
    # window -- normally 2 (one per hand); kept for logging/audit only.
    max_plates: int
    mean_confidence: float


@dataclass
class _ClassState:
    samples: deque = field(default_factory=deque)  # (timestamp, count, max_confidence)
    active: bool = False
    last_seen: float | None = None


class ColourEventDetector:
    def __init__(
        self,
        class_names: Iterable[str],
        window_seconds: float = 0.5,
        min_fraction: float = 0.6,
        min_samples: int = 3,
        end_gap_seconds: float = 1.5,
    ) -> None:
        if window_seconds <= 0 or end_gap_seconds <= 0:
            raise ValueError("window_seconds and end_gap_seconds must be > 0")
        if not 0 < min_fraction <= 1:
            raise ValueError(f"min_fraction must be in (0, 1], got {min_fraction}")
        self.window_seconds = window_seconds
        self.min_fraction = min_fraction
        self.min_samples = min_samples
        self.end_gap_seconds = end_gap_seconds
        self._states = {name: _ClassState() for name in class_names}

    def active_classes(self) -> list[str]:
        """Colours currently mid-pour -- for visualization only."""
        return [name for name, s in self._states.items() if s.active]

    def last_seen(self, class_name: str) -> float | None:
        """When `class_name` was last detected, None if never (or since
        reset())."""
        state = self._states.get(class_name)
        return state.last_seen if state else None

    def update(self, detections: Iterable[PlateDetection], timestamp: float) -> list[ColourEvent]:
        """Feeds one processed frame's detections. Returns the events
        whose onset was confirmed on THIS frame (usually none)."""
        per_class: dict[str, list[float]] = {}
        for d in detections:
            per_class.setdefault(d.class_name, []).append(d.confidence)

        events = []
        for name, state in self._states.items():
            confidences = per_class.get(name, [])
            state.samples.append((timestamp, len(confidences), max(confidences, default=0.0)))
            while state.samples and timestamp - state.samples[0][0] > self.window_seconds:
                state.samples.popleft()
            if confidences:
                state.last_seen = timestamp

            if state.active:
                if state.last_seen is None or timestamp - state.last_seen > self.end_gap_seconds:
                    state.active = False
                continue

            present = [s for s in state.samples if s[1] > 0]
            if len(state.samples) >= self.min_samples and len(present) / len(state.samples) >= self.min_fraction:
                state.active = True
                events.append(
                    ColourEvent(
                        class_name=name,
                        start_timestamp=present[0][0],
                        confirmed_timestamp=timestamp,
                        max_plates=max(s[1] for s in present),
                        mean_confidence=sum(s[2] for s in present) / len(present),
                    )
                )
        return events

    def reset(self) -> None:
        for state in self._states.values():
            state.samples.clear()
            state.active = False
            state.last_seen = None
