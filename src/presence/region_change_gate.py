"""
src/presence/region_change_gate.py

Gates when the display should be read: only once something has been
placed on the calibrated weighing region, detected via absolute frame
differencing against a single FIXED reference frame — the first frame
this gate ever sees — rather than an adaptive background model. The
gate opens or closes only once the region has read as, respectively,
"different" or "matching the reference" for `consistent_frames`
CONSECUTIVE frames — a strict streak on BOTH edges: any single frame
that doesn't clear the bar resets that streak to zero.

A fixed reference is a deliberate choice over an adaptive one (e.g.
MOG2): an adaptive background model gradually absorbs anything sitting
still for a while into "the background", which was closing this gate
even though a plate was never actually removed — confirmed against
real scale footage. Against a fixed reference, the region stays
"different" for as long as anything (plate, hand, or both) covers that
spot, no matter how long it sits there.

The closing side needs its own `consistent_frames` streak for the same
reason the opening side does: on real camera footage, a single frame's
diff ratio can transiently dip below threshold (compression artifact, a
flicker of lighting, a moment of glare) even while the plate hasn't
moved — confirmed empirically on real scale footage, where an
instant-close-on-one-frame policy reopened moments later and produced a
second, duplicate PASS event for the same physical weighing. Requiring
the same sustained streak to close as to open means neither direction
reacts to a single noisy frame, and a hand reaching in to actually
remove the plate still closes the gate correctly once the region
genuinely (and consistently) matches the empty reference again.

This does mean the first frame fed to this gate must show the region
genuinely empty — that frame becomes the permanent reference for the
whole run. Point the camera/video at an empty scale before starting.
"""
from __future__ import annotations

import cv2
import numpy as np
import structlog

from src.calibration.station_calibration import Region

log = structlog.get_logger(__name__)


class RegionChangeGate:
    def __init__(
        self,
        region: Region,
        change_ratio_threshold: float = 0.05,
        pixel_diff_threshold: int = 25,
        consistent_frames: int = 30,
    ) -> None:
        """
        Args:
            region: Calibrated weighing region (x, y, w, h) to watch.
            change_ratio_threshold: Fraction of the region's pixels
                (0.0-1.0) that must differ from the reference frame
                before a frame counts as "changed".
            pixel_diff_threshold: Per-pixel grayscale intensity
                difference (0-255) above which a pixel counts as
                differing from the reference. Lower = more sensitive to
                small changes (lighting flicker, camera noise); higher
                = less sensitive (may miss a low-contrast plate).
            consistent_frames: How many CONSECUTIVE frames must agree —
                "changed" to open, "matching the reference" to close —
                before the gate actually flips. A frame count, not a
                duration; the real time this takes depends on the
                source's frame rate. Same requirement both directions.
        """
        self.region = region
        self.change_ratio_threshold = change_ratio_threshold
        self.pixel_diff_threshold = pixel_diff_threshold
        self.consistent_frames = consistent_frames
        self._reference: np.ndarray | None = None
        self._consecutive_changed = 0
        self._consecutive_unchanged = 0
        self._is_open = False

    @property
    def is_open(self) -> bool:
        """Current gate state, as of the last `update()` call."""
        return self._is_open

    @property
    def has_reference(self) -> bool:
        """Whether the fixed reference frame has been captured yet
        (happens on this gate's first real `update()` call)."""
        return self._reference is not None

    def update(self, frame: np.ndarray | None, timestamp: float | None = None) -> bool:
        """
        Feeds one full frame to the gate (the region crop is taken
        internally) and returns whether the gate is currently open. The
        very first frame this gate ever receives is captured as the
        fixed reference and doesn't itself produce a diff.

        `timestamp` is accepted for interface compatibility with
        run_weighing_station.py's (frame, timestamp) frame sources, but
        isn't used — this gate flips on a consecutive FRAME count, not
        elapsed time.
        """
        if frame is None or frame.size == 0:
            log.warning("region_change_gate.empty_frame")
            return self._is_open

        x, y, w, h = self.region
        region_crop = frame[y:y + h, x:x + w]
        gray = cv2.cvtColor(region_crop, cv2.COLOR_BGR2GRAY) if region_crop.ndim == 3 else region_crop

        if self._reference is None:
            self._reference = gray.copy()
            log.info("region_change_gate.reference_captured")
            return self._is_open

        diff = cv2.absdiff(gray, self._reference)
        changed_pixels = int(np.count_nonzero(diff >= self.pixel_diff_threshold))
        change_ratio = changed_pixels / diff.size if diff.size else 0.0
        is_changed = change_ratio >= self.change_ratio_threshold

        if is_changed:
            self._consecutive_unchanged = 0
            self._consecutive_changed += 1
            if self._consecutive_changed >= self.consistent_frames:
                if not self._is_open:
                    log.info("region_change_gate.opened", change_ratio=change_ratio)
                self._is_open = True
        else:
            self._consecutive_changed = 0
            self._consecutive_unchanged += 1
            if self._is_open and self._consecutive_unchanged >= self.consistent_frames:
                log.info("region_change_gate.closed")
                self._is_open = False
                self._consecutive_unchanged = 0

        return self._is_open

    def reset(self) -> None:
        """Clears the open/streak state without discarding the fixed
        reference frame."""
        self._consecutive_changed = 0
        self._consecutive_unchanged = 0
        self._is_open = False
