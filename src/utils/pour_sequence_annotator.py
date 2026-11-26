"""
src/utils/pour_sequence_annotator.py

Draws a review overlay for Station 2: the pour-zone box, every current
detection (coloured by plate class), the current mould's decision as an
OK/NC banner at the top of the pour zone -- held until the next pour
starts a new cycle, exactly like the decision itself -- and a status
block (cycle state, pours so far, zone brightness, last closed cycle). Station 2's counterpart
to src/utils/annotator.py -- purely observational, the decision pipeline
never touches this module and behaves identically whether or not
anything is annotating it.
"""
from __future__ import annotations

import cv2
import numpy as np

from src.calibration.pour_zone_calibration import PourZoneCalibration
from src.pipeline.data_types import Decision
from src.pipeline.pour_sequence_station import PourSequenceStationPipeline
from src.pipeline.pour_sequence_types import SequenceEvent

_GREEN = (0, 200, 0)
_RED = (0, 0, 220)
_YELLOW = (0, 210, 210)
_WHITE = (255, 255, 255)
_GRAY = (140, 140, 140)

_CLASS_COLOURS = {"yellow_plate": (0, 200, 255), "blue_plate": (255, 140, 0), "red_plate": (40, 40, 255)}

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _short(class_name: str) -> str:
    return class_name.removesuffix("_plate")


class PourSequenceAnnotator:
    def __init__(self, calibration: PourZoneCalibration) -> None:
        self.calibration = calibration

    def annotate(
        self, frame: np.ndarray, pipeline: PourSequenceStationPipeline, event: SequenceEvent | None = None
    ) -> np.ndarray:
        """Returns an annotated COPY of `frame` -- never mutates the
        original, since the pipeline may still hold a reference to it
        (e.g. a snapshot save happening this same frame). `event` is
        accepted for the output sink's interface but not needed: the
        banner follows `pipeline.decision`, which already reflects it."""
        annotated = frame.copy()
        colour, text = self._banner(pipeline)
        self._draw_pour_zone_box(annotated, colour)
        self._draw_detection_boxes(annotated, pipeline.last_detections)
        self._draw_top_label(annotated, colour, text)
        self._draw_status(annotated, pipeline)
        return annotated

    @staticmethod
    def _banner(pipeline: PourSequenceStationPipeline) -> tuple[tuple[int, int, int], str]:
        pours = " -> ".join(_short(p.class_name) for p in pipeline.pours)
        if pipeline.decision == Decision.PASS:
            return _GREEN, f"OK  {pours}"
        if pipeline.decision == Decision.FAIL:
            return _RED, f"NC  {pours}"
        return _GRAY, f"WAITING  {pours}" if pours else "WAITING"

    def _draw_pour_zone_box(self, frame: np.ndarray, colour: tuple[int, int, int]) -> None:
        x, y, w, h = self.calibration.pour_zone
        cv2.rectangle(frame, (x, y), (x + w, y + h), colour, 3)

    def _draw_detection_boxes(self, frame: np.ndarray, detections: list) -> None:
        for detection in detections:
            if detection.bbox is None:
                continue
            colour = _CLASS_COLOURS.get(detection.class_name, _YELLOW)
            x1, y1, x2, y2 = (int(round(v)) for v in detection.bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.putText(frame, label, (x1, max(y1 - 6, 12)), _FONT, 0.5, colour, 2)

    def _draw_top_label(self, frame: np.ndarray, colour: tuple[int, int, int], text: str) -> None:
        """A filled label right above the pour zone box, right-aligned to
        its right edge."""
        x, y, w, _ = self.calibration.pour_zone
        (text_w, text_h), baseline = cv2.getTextSize(text, _FONT, 0.8, 2)
        label_bottom = max(y - 4, text_h + baseline + 4)
        label_left = max(x + w - text_w - 10, 0)
        cv2.rectangle(
            frame, (label_left, label_bottom - text_h - baseline - 6), (label_left + text_w + 10, label_bottom + 2), colour, -1
        )
        cv2.putText(frame, text, (label_left + 5, label_bottom - baseline), _FONT, 0.8, _WHITE, 2)

    def _draw_status(self, frame: np.ndarray, pipeline: PourSequenceStationPipeline) -> None:
        pours = ", ".join(_short(p.class_name) for p in pipeline.pours) or "--"
        brightness = f"{pipeline.last_brightness:.0f}" if pipeline.last_brightness is not None else "--"
        last = pipeline.last_cycle
        if last is None:
            last_text = "LAST CYCLE: --"
        else:
            outcome = last.decision.value if last.decision else "INCOMPLETE"
            last_text = f"LAST CYCLE: {outcome} ({', '.join(_short(p.class_name) for p in last.pours) or 'no pours'})"
        lines = [
            f"CYCLE: {pipeline.cycle_state.value}",
            f"POURS: {pours}",
            f"ZONE BRIGHTNESS: {brightness}",
            last_text,
        ]
        for i, line in enumerate(lines):
            origin = (10, 25 + i * 22)
            # Black outline behind the white text, same rationale as
            # Station 1's annotator: without it this block can vanish
            # against a bright/overexposed region of the frame.
            cv2.putText(frame, line, origin, _FONT, 0.6, (0, 0, 0), 4)
            cv2.putText(frame, line, origin, _FONT, 0.6, _WHITE, 2)
