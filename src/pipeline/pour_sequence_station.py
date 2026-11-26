"""
src/pipeline/pour_sequence_station.py

Orchestrates Station 2 end-to-end: is the operator pouring the plates
into the mould in the right order (blue first, then red)?

Every frame:
  1. The plate detector runs `detect_all()` on a crop of the calibrated
     pour zone only -- the region around the mould, which is all the
     model was trained on. Bboxes are offset back into full-frame
     coordinates for the annotator and snapshots.
  2. ColourEventDetector (src/pipeline/colour_event_detector.py) turns
     those per-frame detections into debounced pour events -- one per
     pour, emitted at onset.
  3. Each pour colour goes to MouldCycleGate (src/pipeline/
     mould_cycle_gate.py), which decides PASS (blue then red) or FAIL
     (red first, blue twice, or -- checked every frame -- no red within
     second_pour_timeout_seconds of the blue plates leaving the zone).
  4. Ending a cycle:
     - After a PASS, the next pour closes it and starts the next cycle.
     - After a FAIL (NC), the cycle stays open and the NC stays latched
       -- the blue poured after a red-first still belongs to this
       (failed) mould -- until the operator resets it from the webapp
       (request_reset(), relayed by src/utils/pour_sequence_publisher.py).
       Pouring again can never clear an NC by itself.

The press stroke is NOT used: detection used to be switched off while
the pour zone was dark from the press ram, and stayed off until the
zone brightened again -- but the operator pours blue while it's still
dim after the press lifts, so blue was missed every cycle. Detection
now runs on every frame; `last_brightness` is still measured, for the
overlay only.

There is no multi-object tracker, dwell check or tilt check any more:
on real footage, a pour inside the pour-zone crop is one solid 1-2 s
block of same-colour detections with no stray detections in between, so
debouncing per colour over time is enough (see colour_event_detector.py).
With second_pour_timeout_seconds unset, the station waits for the second
pour for as long as the operator takes.

`decision` is the current mould's PASS/FAIL (None while undecided) --
what a future OK/NC interlock output should follow. Every PASS/FAIL is
also saved as a snapshot (design proposal §6.4) and written to the
configured event log (MongoDB or SQL, config's event_log_backend). A
cycle that ends without a decision is logged as a warning.

`timestamp` throughout this module is a plain float in SECONDS
(frame_sources.py's frame_index/fps for a video, wall-clock for a live
camera). Event timestamps are real wall-clock datetimes captured when
the event happens.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone

import numpy as np
import structlog

from src.calibration.pour_zone_calibration import PourZoneCalibration
from src.calibration.station_calibration import Region
from src.detection.plate_detector import PlateColorDetector, PlateDetection
from src.pipeline.colour_event_detector import ColourEventDetector
from src.pipeline.data_types import Decision
from src.pipeline.mould_cycle_gate import CycleState, MouldCycleGate
from src.pipeline.pour_sequence_types import CycleRecord, PourEvent, SequenceEvent
from src.pipeline.processing_rate import ProcessingRateMonitor
from src.pour_sequence_config import PourSequenceConfig
from src.presence.press_stroke_detector import roi_brightness
from src.utils.mongo_client import MongoRepository
from src.utils.snapshot import FrameSnapshotWriter
from src.utils.sql_client import SQLRepository, sequence_event_columns

log = structlog.get_logger(__name__)


class PourSequenceStationPipeline:
    def __init__(
        self,
        detector: PlateColorDetector,
        pour_zone: Region,
        event_detector: ColourEventDetector,
        cycle_gate: MouldCycleGate,
        snapshot_writer: FrameSnapshotWriter | None = None,
        event_repository: MongoRepository | SQLRepository | None = None,
        rate_monitor: ProcessingRateMonitor | None = None,
    ) -> None:
        """
        Args:
            detector: `detect_all()` runs on the pour-zone crop of every
                frame.
            pour_zone: Calibrated (x, y, w, h) region around the mould.
            event_detector: Debounces per-frame detections into pours.
            cycle_gate: Pour-order decision for the current mould.
            snapshot_writer: If given, saves the full frame for every
                PASS and FAIL decision. None disables snapshots.
            event_repository: If given, every PASS and FAIL decision is
                written as a document/row (MongoDB or SQL). A write failure is logged
                and never affects the returned SequenceEvent.
            rate_monitor: Warns when fewer frames per second are being
                processed than the pour logic needs. Defaults to an
                8 fps threshold.
        """
        self.detector = detector
        self.rate_monitor = rate_monitor or ProcessingRateMonitor()
        self.pour_zone = pour_zone
        self.event_detector = event_detector
        self.cycle_gate = cycle_gate
        self.snapshot_writer = snapshot_writer
        self.event_repository = event_repository

        # Every detection from the most recent frame -- for
        # visualization/debugging, not used in any decision logic here.
        self.last_detections: list[PlateDetection] = []
        self.last_brightness: float | None = None
        # Pours of the current mould cycle, in order.
        self._pours: list[PourEvent] = []
        # The most recently closed cycle -- for visualization.
        self.last_cycle: CycleRecord | None = None
        # Increments every time a cycle closes. A reset request names the
        # cycle it was made for, so a click that lands late can never
        # reset a NEWER cycle the operator hasn't seen yet.
        self.cycle_number = 1
        # Set from the publisher's send thread, applied on the next frame.
        self._reset_lock = threading.Lock()
        self._reset_request: int | None = None

    @property
    def pours(self) -> list[PourEvent]:
        return list(self._pours)

    @property
    def decision(self) -> Decision | None:
        """The current mould's decision: PASS -> OK, FAIL -> NC, None
        while the sequence is still in progress."""
        return self.cycle_gate.decision

    @property
    def cycle_state(self) -> CycleState:
        return self.cycle_gate.state

    @property
    def decision_reason(self) -> str:
        return self.cycle_gate.reason

    @property
    def awaiting_reset(self) -> bool:
        """An NC is latched and only the operator can clear it."""
        return self.cycle_gate.decision == Decision.FAIL

    def request_reset(self, cycle_number: int) -> None:
        """Asks to close cycle `cycle_number` (an NC) and start a fresh
        one. Safe to call from any thread; applied at the start of the
        next process_frame(). Ignored if that cycle isn't the current
        one any more, or isn't an NC."""
        with self._reset_lock:
            self._reset_request = cycle_number

    @classmethod
    def from_config(cls, calibration: PourZoneCalibration, config: PourSequenceConfig) -> PourSequenceStationPipeline:
        """Builds a pipeline from a saved PourZoneCalibration and a
        PourSequenceConfig -- every decision/control parameter comes
        from `config` (see config/station2_config.yaml)."""
        event_repository: MongoRepository | SQLRepository | None = None
        if config.event_log_backend == "mongo":
            event_repository = MongoRepository(config.mongo_uri, config.mongo_database, config.mongo_collection)
        elif config.event_log_backend == "sql":
            event_repository = SQLRepository(config.sql_uri, config.sql_table, columns=sequence_event_columns)
        return cls(
            detector=PlateColorDetector(
                config.plate_detector_weights,
                confidence_threshold=config.plate_detector_confidence,
                imgsz=config.plate_detector_imgsz,
            ),
            pour_zone=calibration.pour_zone,
            event_detector=ColourEventDetector(
                config.pour_sequence,
                window_seconds=config.pour_window_seconds,
                min_fraction=config.pour_min_fraction,
                min_samples=config.pour_min_samples,
                end_gap_seconds=config.pour_end_gap_seconds,
            ),
            cycle_gate=MouldCycleGate(config.pour_sequence, config.second_pour_timeout_seconds),
            snapshot_writer=(
                FrameSnapshotWriter(config.snapshot_dir, prefix=config.snapshot_prefix)
                if config.snapshot_dir
                else None
            ),
            event_repository=event_repository,
            rate_monitor=ProcessingRateMonitor(min_fps=config.min_processing_fps),
        )

    def process_frame(self, frame: np.ndarray, timestamp: float) -> SequenceEvent | None:
        """
        Feeds one frame through the full Station 2 flow. Returns a
        SequenceEvent on the frame a PASS/FAIL decision is made or
        changes; None on every other frame.
        """
        self.rate_monitor.update(timestamp)
        self._apply_reset_request()
        crop, (x0, y0) = self._pour_zone_crop(frame)
        if crop is None:
            self.last_detections = []
            return None

        self.last_brightness = roi_brightness(crop)

        detections = [
            PlateDetection(
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=(d.bbox[0] + x0, d.bbox[1] + y0, d.bbox[2] + x0, d.bbox[3] + y0),
            )
            for d in self.detector.detect_all(crop)
        ]
        self.last_detections = detections

        event = None
        for colour_event in self.event_detector.update(detections, timestamp):
            if self.cycle_gate.decision == Decision.PASS:
                # A completed mould -- this pour starts the next one. An NC
                # is NOT closed here: see module docstring.
                self._close_cycle()
            pour = PourEvent(
                class_name=colour_event.class_name,
                confidence=colour_event.mean_confidence,
                max_plates=colour_event.max_plates,
                timestamp=self._now(),
            )
            self._pours.append(pour)
            log.info("pour_sequence_station.pour", colour=pour.class_name, plates=pour.max_plates)
            result = self.cycle_gate.submit(pour.class_name, timestamp)
            if result is not None:
                event = self._decide(frame, result, pour.timestamp)

        result = self.cycle_gate.tick(timestamp, self.event_detector.last_seen(self.cycle_gate.first_color))
        if result is not None:
            event = self._decide(frame, result, self._now())
        return event

    def _decide(self, frame: np.ndarray, result, when: datetime) -> SequenceEvent:
        event = SequenceEvent(decision=result.decision, pours=list(self._pours), reason=result.reason, timestamp=when)
        log.info(
            "pour_sequence_station.decision",
            decision=event.decision.value,
            pours=[p.class_name for p in event.pours],
            reason=event.reason,
        )
        self._finalize_event(frame, event)
        return event

    def _pour_zone_crop(self, frame: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int]]:
        """The calibrated pour zone clipped to the frame's own bounds, in
        case a calibration is replayed against a different frame size
        than it was captured against."""
        x, y, w, h = self.pour_zone
        frame_h, frame_w = frame.shape[:2]
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(frame_w, int(x + w)), min(frame_h, int(y + h))
        if x1 <= x0 or y1 <= y0:
            return None, (x0, y0)
        return frame[y0:y1, x0:x1], (x0, y0)

    def _apply_reset_request(self) -> None:
        with self._reset_lock:
            requested, self._reset_request = self._reset_request, None
        if requested is None:
            return
        if requested != self.cycle_number or not self.awaiting_reset:
            log.info("pour_sequence_station.reset_ignored", requested=requested, current=self.cycle_number)
            return
        log.info("pour_sequence_station.reset_by_operator", cycle=self.cycle_number)
        self._close_cycle()

    def _close_cycle(self) -> None:
        summary = self.cycle_gate.end_cycle()
        self.last_cycle = CycleRecord(
            decision=summary.decision, pours=list(self._pours), reason=summary.reason, timestamp=self._now()
        )
        self._pours = []
        self.cycle_number += 1
        log.info("pour_sequence_station.cycle_closed", decision=summary.decision.value, pours=summary.pours)

    @staticmethod
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _finalize_event(self, frame: np.ndarray, event: SequenceEvent) -> None:
        if self.snapshot_writer is not None:
            event.snapshot_path = self.snapshot_writer.save(frame, event.timestamp)
        if self.event_repository is not None:
            self._log_event(event)

    def _log_event(self, event: SequenceEvent) -> None:
        """Writes `event` to whichever event_repository is configured
        (Mongo or SQL) -- the same flat document for both, matching
        src/utils/sql_client.py's sequence_event_columns. Never raises:
        a database outage must not be able to take down the
        sequence-decision loop."""
        classes = [p.class_name for p in event.pours]
        document = {
            "decision": event.decision.value,
            "timestamp": event.timestamp,
            "pours": ",".join(classes),
            "pour_count": len(classes),
            "first_pour_class": classes[0] if classes else None,
            "second_pour_class": classes[1] if len(classes) > 1 else None,
            "reason": event.reason,
            "snapshot_path": str(event.snapshot_path) if event.snapshot_path else None,
        }
        try:
            self.event_repository.insert_one(document)
        except Exception:
            log.warning("pour_sequence_station.event_log_write_failed", decision=event.decision.value, exc_info=True)
