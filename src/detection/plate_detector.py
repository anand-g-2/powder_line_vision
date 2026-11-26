"""
src/detection/plate_detector.py

Detects which plate color (blue_plate or red_plate) is present in a
frame, using the YOLOv8n detector fine-tuned in
scripts/train_plate_detector.py (design proposal §05). Station 1 uses
`detect()` to pick a plate-specific target_weight (station1_config.yaml's
plate_target_weights) -- exactly one plate is ever on the scale, so the
single best box is all it needs. Station 2 always has TWO plates poured
together per event, so it uses `detect_all()` instead, to see both at
once (src/pipeline/pour_sequence_station.py).

Takes whatever frame array it's given -- it never crops internally, so
each caller decides what region to hand it. Station 1 always passes
the full frame. Station 2 (src/pipeline/pour_sequence_station.py) now
crops to the calibrated pour zone before calling `detect_all()`, since
that's the only place a pour is ever confirmed -- see that module's
docstring for why.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import structlog
from ultralytics import YOLO

log = structlog.get_logger(__name__)


@dataclass
class PlateDetection:
    class_name: str
    confidence: float
    # (x1, y1, x2, y2) in frame pixels. None for callers that never
    # request it (Station 1's target-weight lookup only needs
    # class_name) -- Station 2 sets it, offset back into full-frame
    # coordinates, for its annotator overlay.
    bbox: tuple[float, float, float, float] | None = None


class PlateColorDetector:
    def __init__(self, weights_path: str, confidence_threshold: float = 0.5, imgsz: int = 640) -> None:
        """
        Args:
            weights_path: Path to the trained detector's .pt weights.
            confidence_threshold: Minimum detection confidence (0-1)
                before a plate-color call is trusted. Below this,
                `detect()` returns None — callers should fall back to a
                default rather than trust a low-confidence guess.
            imgsz: Inference image size. Should match the size the
                detector was trained at (small plates in a 1080p frame
                are lost at ultralytics' default 640).
        """
        self.imgsz = imgsz
        self.confidence_threshold = confidence_threshold
        # Explicit task: an exported NCNN model is a directory, which
        # ultralytics can't guess the task from (it warns, then assumes detect).
        self._model = YOLO(weights_path, task="detect")
        self._warm_up()

    def _warm_up(self) -> None:
        """Runs one throwaway inference so the one-off start-up cost
        (model fusing, GPU/CUDA initialisation) is paid here, at
        construction, rather than on the first real frame. That first
        call measured 4.2 s on a GTX 1650 -- long enough for a
        real-time frame source (a live camera, or a video replayed with
        realtime=True) to skip straight past a whole pour."""
        started = time.perf_counter()
        self._model.predict(np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8), imgsz=self.imgsz, verbose=False)
        log.info("plate_detector.warmed_up", seconds=round(time.perf_counter() - started, 2))

    def detect(self, frame: np.ndarray) -> PlateDetection | None:
        """
        Runs the detector on `frame` and returns the single
        highest-confidence detection, or None if nothing was detected
        at all, or the best detection's confidence is below
        `confidence_threshold`.
        """
        result = self._model.predict(frame, imgsz=self.imgsz, verbose=False)[0]
        if len(result.boxes) == 0:
            return None

        best_idx = int(result.boxes.conf.argmax())
        confidence = float(result.boxes.conf[best_idx])
        if confidence < self.confidence_threshold:
            log.info("plate_detector.low_confidence", confidence=confidence, threshold=self.confidence_threshold)
            return None

        class_id = int(result.boxes.cls[best_idx])
        bbox = tuple(float(v) for v in result.boxes.xyxy[best_idx])
        return PlateDetection(class_name=result.names[class_id], confidence=confidence, bbox=bbox)

    def detect_all(self, frame: np.ndarray) -> list[PlateDetection]:
        """
        Runs the detector on `frame` and returns EVERY detection at or
        above `confidence_threshold`, each with its own bbox -- unlike
        `detect()`, which keeps only the single best box (Station 1's
        use case: exactly one plate is ever on the scale). Station 2
        always has two plates in frame per pour event, so it needs to
        see both at once.
        """
        result = self._model.predict(frame, imgsz=self.imgsz, verbose=False)[0]
        detections = []
        for i in range(len(result.boxes)):
            confidence = float(result.boxes.conf[i])
            if confidence < self.confidence_threshold:
                continue
            class_id = int(result.boxes.cls[i])
            bbox = tuple(float(v) for v in result.boxes.xyxy[i])
            detections.append(PlateDetection(class_name=result.names[class_id], confidence=confidence, bbox=bbox))
        return detections
