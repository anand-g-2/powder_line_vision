"""
src/reading/stability_gate.py

Accepts an OCR WeightReading once enough RECENT samples agree closely
enough with each other, per §4.3 of the design proposal — digital
scales flicker while settling, so a single reading is never trusted.

Originally this required K *consecutive* samples to match *exactly*.
On real footage, OCR output flickers frame-to-frame even during a
genuinely steady reading (690/699/689/... for what's really one stable
69.0) -- verified: with strict consecutive-exact-match semantics, a
real target reading essentially never accumulated a long enough streak
(0 numeric stable events across a full test video), because the exact
same misread almost never repeats identically that many times running.

Instead: keep a sliding window of the last `window_size` samples, and
call a value stable once at least `required_matches` of THOSE samples
are within `match_tolerance` of the newest one -- e.g. "5 of the last
10 frames agree within tolerance" rather than "30 in a row identical".
This tolerates exactly the kind of noise above (a handful of stray
misreads within the window don't prevent the majority from confirming)
while still requiring real, repeated agreement, not a single fluke read.

`value is None` (OCR found no number — e.g. the display shows a
non-numeric status like "UndFlo") only matches other `None`s, never a
number, regardless of `match_tolerance` -- so this also still confirms
a STABLE empty/removed state (enough recent unparseable reads) the
same way it confirms a stable number, without conflating the two.
"""
from __future__ import annotations

from collections import deque

import structlog

from src.pipeline.data_types import WeightReading

log = structlog.get_logger(__name__)


class StabilityGate:
    def __init__(self, required_matches: int = 5, window_size: int = 10, match_tolerance: float = 0.0) -> None:
        """
        Args:
            required_matches: How many of the last `window_size`
                samples must be within `match_tolerance` of the newest
                sample before it's accepted as stable (the "5" in "5
                of the last 10").
            window_size: How many of the most recent samples are
                considered (the "10" in "5 of the last 10"). Must be
                >= required_matches.
            match_tolerance: Two numeric values agree if their absolute
                difference is <= this. Typically the same as the
                weighing station's target tolerance (StationConfig.
                tolerance) -- "agrees closely enough to trust" and
                "close enough to count as a target match" are the same
                notion of closeness here. 0.0 (the default) means exact
                match only, e.g. for a caller with cleanly-quantized
                readings that doesn't need any slack.
        """
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if not 1 <= required_matches <= window_size:
            raise ValueError(f"required_matches must be between 1 and window_size ({window_size}), got {required_matches}")
        if match_tolerance < 0:
            raise ValueError(f"match_tolerance must be >= 0, got {match_tolerance}")
        self.required_matches = required_matches
        self.window_size = window_size
        self.match_tolerance = match_tolerance
        self._window: deque[WeightReading] = deque(maxlen=window_size)
        self._last_match_count = 0

    @property
    def streak(self) -> int:
        """How many of the current window's samples agreed with the
        most recent one, as of the last `submit()` call — not yet
        necessarily `>= required_matches`, and 0 before the window is
        full. Named `streak` (not `agreement_count`) to keep
        src/utils/annotator.py's existing "STABILITY: x/y" overlay
        working unchanged."""
        return self._last_match_count

    def submit(self, reading: WeightReading) -> WeightReading | None:
        """
        Feeds one sample. Once `window_size` samples have been seen,
        returns `reading` itself whenever at least `required_matches`
        of the last `window_size` samples (including this one) are
        within `match_tolerance` of it — otherwise None. Returns None
        unconditionally before the window has filled up once (not
        enough data yet to judge agreement).
        """
        self._window.append(reading)

        if len(self._window) < self.window_size:
            self._last_match_count = 0
            return None

        value = reading.value
        self._last_match_count = sum(1 for sample in self._window if self._matches(sample.value, value))

        if self._last_match_count >= self.required_matches:
            log.info("stability_gate.stable", value=value, matches=self._last_match_count, window=self.window_size)
            return reading

        return None

    def _matches(self, a: float | None, b: float | None) -> bool:
        if a is None or b is None:
            return a is None and b is None
        return abs(a - b) <= self.match_tolerance

    def reset(self) -> None:
        """Clears the accumulated window, e.g. when a caller wants to
        force "not enough data yet" again rather than let the window
        slide naturally."""
        self._window.clear()
        self._last_match_count = 0
