"""
src/utils/annotated_output.py

Sends annotated frames (FrameAnnotator) to a video file, a live preview
window, or both. Kept separate from FrameAnnotator itself, which only
draws — this class just decides where the drawn frame goes, so
run_weighing_station.py can wire it in as the run() `on_frame` hook.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import structlog

from src.calibration.station_calibration import StationCalibration
from src.pipeline.data_types import WeighingEvent
from src.pipeline.weighing_station import WeighingStationPipeline
from src.utils.annotator import FrameAnnotator

log = structlog.get_logger(__name__)

_WINDOW_NAME = "powder_line_vision - Station 1"

# Keys that end the run cleanly from the --show window, in place of
# Ctrl+C: 'q' and Esc.
_STOP_KEYS = frozenset({ord("q"), 27})


class AnnotatedOutputSink:
    def __init__(
        self,
        pipeline: WeighingStationPipeline,
        calibration: StationCalibration,
        output_path: str | Path | None = None,
        show: bool = False,
        fps: float = 20.0,
    ) -> None:
        """
        Args:
            pipeline: Read for its live gate/OCR/stability state while
                annotating — this class only observes it, never drives it.
            calibration: Regions to draw.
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
            raise ValueError("AnnotatedOutputSink needs output_path, show=True, or both")

        self.pipeline = pipeline
        self.annotator = FrameAnnotator(calibration)
        self.output_path = str(output_path) if output_path else None
        self.show = show
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._window_created = False
        self._stop_requested = False

    @property
    def stop_requested(self) -> bool:
        """True once the operator has pressed 'q' or Esc in the --show
        window. run_weighing_station.run() checks this after every
        on_frame call and stops the run cleanly when it's set -- an
        alternative to Ctrl+C that still lets close() flush/release the
        video writer and window normally."""
        return self._stop_requested

    def __call__(self, frame: np.ndarray, event: WeighingEvent | None) -> None:
        annotated = self.annotator.annotate(frame, self.pipeline, event)

        if self.output_path:
            if self._writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                self._writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))
                log.info("annotated_output.writer_opened", path=self.output_path, fps=self.fps, size=(w, h))
            self._writer.write(annotated)

        if self.show:
            cv2.imshow(_WINDOW_NAME, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in _STOP_KEYS:
                log.info("annotated_output.stop_key_pressed", key=key)
                self._stop_requested = True
            self._window_created = True

    def close(self) -> None:
        """Releases the video writer (if any) and closes the preview
        window (if any). Safe to call even if __call__ was never
        invoked (e.g. an empty frame stream) — cv2.destroyWindow raises
        if the window was never actually created, so that's tracked
        explicitly rather than assumed from `self.show` alone."""
        if self._writer is not None:
            self._writer.release()
            log.info("annotated_output.writer_closed", path=self.output_path)
        if self._window_created:
            cv2.destroyWindow(_WINDOW_NAME)
