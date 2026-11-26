"""
src/utils/annotator.py

Draws a review overlay on top of each frame: the weighing region box,
live episode/OCR/stability/batch state, and the most recent PASS/FAIL
decision as a banner centered at the top of the frame -- green for
PASS, red for FAIL. For visually reviewing a recorded-video test run
or watching a live feed — the decision pipeline itself never touches
this module and behaves identically whether or not anything is
annotating it.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.calibration.station_calibration import StationCalibration
from src.pipeline.data_types import Decision, WeighingEvent
from src.pipeline.weighing_station import WeighingStationPipeline

_GREEN = (0, 200, 0)
_RED = (0, 0, 220)
_WHITE = (255, 255, 255)
_GRAY = (140, 140, 140)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


class FrameAnnotator:
    def __init__(self, calibration: StationCalibration, event_persist_frames: int = 30) -> None:
        """
        Args:
            calibration: Regions to draw. Only the weighing region is
                drawn — the display region isn't, since it's small,
                tucked into the display's readout, and its own crop is
                already visible in the OCR reading printed as status text.
            event_persist_frames: How many frames the last PASS/FAIL
                label stays showing after firing, so it's visible when
                scrubbing the output video rather than flashing for a
                single frame.
        """
        self.calibration = calibration
        self.event_persist_frames = event_persist_frames
        self._last_event: WeighingEvent | None = None
        self._event_frames_left = 0

    def annotate(
        self, frame: np.ndarray, pipeline: WeighingStationPipeline, event: WeighingEvent | None
    ) -> np.ndarray:
        """Returns an annotated COPY of `frame` — never mutates the
        original, since the pipeline may still hold a reference to it
        (e.g. a snapshot save happening this same frame)."""
        annotated = frame.copy()

        if event is not None:
            self._last_event = event
            self._event_frames_left = self.event_persist_frames
        elif self._event_frames_left > 0:
            self._event_frames_left -= 1

        active_event = self._last_event if self._event_frames_left > 0 else None

        self._draw_weighing_region_box(annotated, pipeline.plate_present)
        if active_event is not None:
            self._draw_pass_fail_banner(annotated, active_event)
        else:
            self._draw_idle_label(annotated, pipeline.plate_present)
        self._draw_status(annotated, pipeline)

        return annotated

    def _draw_weighing_region_box(self, frame: np.ndarray, plate_present: bool) -> None:
        x, y, w, h = self.calibration.weighing_region
        color = _GREEN if plate_present else _GRAY
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    def _draw_pass_fail_banner(self, frame: np.ndarray, active_event: WeighingEvent) -> None:
        """Draws the most recent PASS/FAIL decision as a filled banner
        centered at the top of the FRAME (not the weighing region) --
        PASS in green, FAIL in red -- so it's immediately visible
        regardless of where the region happens to sit in frame."""
        color = _GREEN if active_event.decision == Decision.PASS else _RED
        text = f"{active_event.decision.value} {active_event.reading.value}"

        font_scale, thickness = 1.1, 3
        (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
        frame_w = frame.shape[1]
        margin_top = 10
        pad_x, pad_y = 16, 10

        x0 = (frame_w - text_w) // 2
        box_top = margin_top
        box_bottom = margin_top + text_h + baseline + pad_y * 2

        cv2.rectangle(frame, (x0 - pad_x, box_top), (x0 + text_w + pad_x, box_bottom), color, -1)
        cv2.putText(frame, text, (x0, box_bottom - pad_y - baseline), _FONT, font_scale, _WHITE, thickness)

    def _draw_idle_label(self, frame: np.ndarray, plate_present: bool) -> None:
        """Draws a small label right above the weighing region box
        showing whether a plate is currently believed present
        (OCR-driven, see WeighingStationPipeline.plate_present) --
        shown only while no PASS/FAIL banner is active."""
        color = _GREEN if plate_present else _GRAY
        text = "WEIGHING"

        x, y, _, _ = self.calibration.weighing_region
        (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, 0.6, 2)
        label_bottom = max(y - 4, text_h + baseline + 4)

        cv2.rectangle(frame, (x, label_bottom - text_h - baseline - 6), (x + text_w + 10, label_bottom + 2), color, -1)
        cv2.putText(frame, text, (x + 5, label_bottom - baseline), _FONT, 0.6, _WHITE, 2)

    def _draw_status(self, frame: np.ndarray, pipeline: WeighingStationPipeline) -> None:
        episode_text = "PLATE: PRESENT" if pipeline.plate_present else "PLATE: --"

        reading = pipeline.last_reading
        value_text = f"READING: {reading.value}" if reading and reading.value is not None else "READING: --"

        streak_text = f"STABILITY: {pipeline.stability_gate.streak}/{pipeline.stability_gate.required_matches}"

        batch_text = "  ".join(f"{value}: {count} left" for value, count in sorted(pipeline.batch_remaining.items()))

        lines = [episode_text, value_text, streak_text, f"BATCH: {batch_text}"]

        frame_w = frame.shape[1]
        margin = 10
        for i, line in enumerate(lines):
            (text_w, _), _ = cv2.getTextSize(line, _FONT, 0.6, 2)
            origin = (frame_w - text_w - margin, 25 + i * 22)
            # Black outline behind the white text: without it, this
            # status block was invisible against any bright/white
            # region of the underlying frame (found via a test using a
            # plain white background — a real risk on real footage too,
            # not just a test artifact, e.g. overexposed countertop).
            # _draw_top_label avoids this with a solid fill behind its
            # text; a thin outline is the equivalent for a multi-line
            # block without covering the frame under it.
            cv2.putText(frame, line, origin, _FONT, 0.6, (0, 0, 0), 4)
            cv2.putText(frame, line, origin, _FONT, 0.6, _WHITE, 2)
