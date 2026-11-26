"""
src/utils/pour_sequence_annotated_output.py

Sends annotated frames (PourSequenceAnnotator) to a video file, a live
preview window, or both. Station 2's counterpart to
src/utils/annotated_output.py -- kept separate from the annotator
itself, which only draws, so run_pour_sequence_station.py can wire it
in as the run() `on_frame` hook.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import structlog

from src.calibration.pour_zone_calibration import PourZoneCalibration
from src.pipeline.pour_sequence_station import PourSequenceStationPipeline
from src.pipeline.pour_sequence_types import SequenceEvent
from src.utils.pour_sequence_annotator import PourSequenceAnnotator

log = structlog.get_logger(__name__)

_WINDOW_NAME = "powder_line_vision - Station 2"


class PourSequenceAnnotatedOutputSink:
    def __init__(
        self,
        pipeline: PourSequenceStationPipeline,
        calibration: PourZoneCalibration,
        output_path: str | Path | None = None,
        show: bool = False,
        fps: float = 20.0,
    ) -> None:
        """
        Args:
            pipeline: Read for its live detection/cycle/press state while
                annotating -- this class only observes it, never drives it.
            calibration: The pour zone to draw.
            output_path: If given, annotated frames are written to this
                video file. The writer opens on the first frame, once
                the real frame size is known.
            show: If True, annotated frames are also shown live in an
                OpenCV window.
            fps: Frame rate for the output video file (ignored if
                `output_path` is None). For a --video source, pass the
                source's own fps (frame_sources.probe_video_fps) so the
                output plays back at the same speed.
        """
        if output_path is None and not show:
            raise ValueError("PourSequenceAnnotatedOutputSink needs output_path, show=True, or both")

        self.pipeline = pipeline
        self.annotator = PourSequenceAnnotator(calibration)
        self.output_path = str(output_path) if output_path else None
        self.show = show
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._window_created = False

    def __call__(self, frame: np.ndarray, event: SequenceEvent | None) -> None:
        annotated = self.annotator.annotate(frame, self.pipeline, event)

        if self.output_path:
            if self._writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                self._writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))
                log.info(
                    "pour_sequence_annotated_output.writer_opened", path=self.output_path, fps=self.fps, size=(w, h)
                )
            self._writer.write(annotated)

        if self.show:
            cv2.imshow(_WINDOW_NAME, annotated)
            cv2.waitKey(1)
            self._window_created = True

    def close(self) -> None:
        """Releases the video writer (if any) and closes the preview
        window (if any). Safe to call even if __call__ was never
        invoked -- cv2.destroyWindow raises if the window was never
        actually created, so that's tracked explicitly rather than
        assumed from `self.show` alone."""
        if self._writer is not None:
            self._writer.release()
            log.info("pour_sequence_annotated_output.writer_closed", path=self.output_path)
        if self._window_created:
            cv2.destroyWindow(_WINDOW_NAME)
