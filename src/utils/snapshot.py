"""
src/utils/snapshot.py

Saves the full frame for a PASS decision as audit evidence, per §4.3 of
the design proposal ("every accepted reading is logged with its source
image").
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import structlog

log = structlog.get_logger(__name__)


class FrameSnapshotWriter:
    def __init__(self, output_dir: str | Path, prefix: str = "weighing_pass") -> None:
        """
        Args:
            output_dir: Directory snapshots are written into. Created if
                it doesn't already exist.
            prefix: Filename prefix; timestamp is appended down to the
                microsecond so consecutive snapshots never collide.
        """
        self.output_dir = Path(output_dir)
        self.prefix = prefix
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, frame: np.ndarray, timestamp: datetime) -> Path:
        """Writes `frame` to disk under a timestamped filename and
        returns the path written."""
        filename = f"{self.prefix}_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.jpg"
        path = self.output_dir / filename
        cv2.imwrite(str(path), frame)
        log.info("snapshot.saved", path=str(path))
        return path
