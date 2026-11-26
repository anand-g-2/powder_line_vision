"""
src/pipeline/processing_rate.py

Watches how many frames per second Station 2 actually processes, and
warns when it drops below what the pour logic needs.

Station 2 skips frames it can't keep up with (a live camera always hands
over its newest frame; a video streamed to the webapp is replayed in
real time), which keeps it current -- but if the machine is too slow, a
pour can slip by between processed frames. ColourEventDetector needs at
least `pour_min_samples` (3) frames inside `pour_window_seconds` (0.5 s)
to confirm a pour, i.e. >= 6 fps; below ~8 fps the margin is gone. This
was observed for real: a cold-started run on a GTX 1650 laptop dropped
to 6.8 fps, missed the blue pour entirely, and failed a correct cycle.

The rate is measured on the same timestamps the pour logic uses (video
time for a video, wall-clock for a camera), over a sliding window, and
the warning is rate-limited so a persistently slow machine logs once
every `warn_interval_seconds`, not on every frame.
"""
from __future__ import annotations

from collections import deque

import structlog

log = structlog.get_logger(__name__)


class ProcessingRateMonitor:
    def __init__(
        self, min_fps: float = 8.0, window_seconds: float = 5.0, warn_interval_seconds: float = 30.0
    ) -> None:
        if min_fps <= 0 or window_seconds <= 0:
            raise ValueError("min_fps and window_seconds must be > 0")
        self.min_fps = min_fps
        self.window_seconds = window_seconds
        self.warn_interval_seconds = warn_interval_seconds
        self._timestamps: deque[float] = deque()
        self._last_warning: float | None = None

    @property
    def fps(self) -> float | None:
        """Frames processed per second over the last `window_seconds`, or
        None until a full window has been seen."""
        if len(self._timestamps) < 2:
            return None
        span = self._timestamps[-1] - self._timestamps[0]
        if span < self.window_seconds * 0.9:
            return None
        return (len(self._timestamps) - 1) / span

    def update(self, timestamp: float) -> bool:
        """Records one processed frame. Returns True if this call logged a
        low-rate warning."""
        self._timestamps.append(timestamp)
        while self._timestamps and timestamp - self._timestamps[0] > self.window_seconds:
            self._timestamps.popleft()

        fps = self.fps
        if fps is None or fps >= self.min_fps:
            return False
        if self._last_warning is not None and timestamp - self._last_warning < self.warn_interval_seconds:
            return False
        self._last_warning = timestamp
        log.warning(
            "processing_rate.too_low",
            fps=round(fps, 1),
            min_fps=self.min_fps,
            detail="pours may be missed -- this machine is too slow for the pour logic",
        )
        return True
