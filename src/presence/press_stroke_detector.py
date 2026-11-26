"""
src/presence/press_stroke_detector.py

Detects the press stroke that ends a mould cycle at Station 2. When the
press ram comes down it fills the pour-zone ROI and blocks the light:
mean ROI brightness drops from ~60 to ~24 (0-255) and stays there for
~20 s (WIN_20261005_11_37_12_Pro.mp4). Nothing else in a cycle does
that for long -- dark blue plates filling the ROI mid-pour also darken
it, but only for ~0.5 s -- so a stroke is "ROI darker than
`dark_threshold` continuously for at least `min_dark_seconds`".

With the press down, brightness sits around 23-36 depending on the
camera's zoom, and in one recording it hovered right at 35 and flickered
above it for under a second, splitting one stroke into two. So the
detector uses hysteresis: the ROI turns "dark" below `dark_threshold`
but only turns back to "bright" above `release_threshold`.

This is the camera-only stand-in for a press-cycle signal. Once the
OK/NC interlock is wired to the press controller, its own cycle signal
should replace this.
"""
from __future__ import annotations

import cv2
import numpy as np


def roi_brightness(crop: np.ndarray) -> float:
    """Mean grey level (0-255) of a BGR crop."""
    if crop.size == 0:
        return 0.0
    return float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).mean())


class PressStrokeDetector:
    def __init__(
        self, dark_threshold: float = 40.0, release_threshold: float = 45.0, min_dark_seconds: float = 5.0
    ) -> None:
        if min_dark_seconds <= 0:
            raise ValueError(f"min_dark_seconds must be > 0, got {min_dark_seconds}")
        if release_threshold < dark_threshold:
            raise ValueError("release_threshold must be >= dark_threshold")
        self.dark_threshold = dark_threshold
        self.release_threshold = release_threshold
        self.min_dark_seconds = min_dark_seconds
        self._dark_since: float | None = None
        self._fired = False

    @property
    def press_down(self) -> bool:
        """True while a confirmed stroke is still in progress."""
        return self._fired

    def update(self, brightness: float, timestamp: float) -> bool:
        """Returns True exactly once per stroke -- on the frame the ROI
        has been dark for `min_dark_seconds`."""
        if self._dark_since is None:
            if brightness >= self.dark_threshold:
                return False
            self._dark_since = timestamp
        elif brightness > self.release_threshold:
            self._dark_since = None
            self._fired = False
            return False
        if not self._fired and timestamp - self._dark_since >= self.min_dark_seconds:
            self._fired = True
            return True
        return False
