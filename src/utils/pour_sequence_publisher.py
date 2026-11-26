"""
src/utils/pour_sequence_publisher.py

Station 2's (pour sequence) link to the webapp: streams its annotated
frames and PASS/FAIL events to the "station2" Live Monitoring card, and
hands off to Station 1 once the pour order is confirmed. Each frame
also reports whether an NC is latched (`awaiting_reset`), which makes
the webapp pop up "Reset cycle?"; the operator's answer comes back as a
"reset_cycle" command and is passed to the pipeline's request_reset(). All the shared
mechanics (background sending, end of run, the handoff itself) live in
src/utils/webapp_publisher.py -- see that module's docstring.

Imported only by src/pipeline/run_pour_sequence_station.py. Must never
import anything from Station 1's PaddleOCR reader: Station 2 runs
PyTorch on the GPU, which can't share a process with Paddle -- see
webapp_publisher.py's "WHY THREE MODULES" note.
"""
from __future__ import annotations

import uuid

from src.calibration.pour_zone_calibration import PourZoneCalibration
from src.pipeline.data_types import Decision
from src.pipeline.pour_sequence_station import PourSequenceStationPipeline
from src.pipeline.pour_sequence_types import SequenceEvent
from src.utils.pour_sequence_annotator import PourSequenceAnnotator
from src.utils.webapp_publisher import BaseWebappPublisher


class PourSequenceWebappPublisher(BaseWebappPublisher):
    """Station 2 (pour sequence) -> the "station2" Live Monitoring card."""

    def __init__(
        self,
        pipeline: PourSequenceStationPipeline,
        calibration: PourZoneCalibration,
        webapp_url: str,
        station: str = "station2",
        background: bool = True,
        continuous: bool = False,
    ) -> None:
        super().__init__(pipeline, PourSequenceAnnotator(calibration), webapp_url, station, background, continuous)
        # Cycle numbers restart at 1 every run; this tells the browser's
        # NC popup that "cycle 2" of this run isn't "cycle 2" of the last.
        self.run_id = uuid.uuid4().hex

    def _event_document(self, event: SequenceEvent) -> dict:
        # webapp/app.py's station2 ingest records first/second pour
        # class; a FAIL on the very first pour (reversed order) has no
        # second, and an extra pour after a PASS is a third -- still
        # visible in full in `reason`.
        classes = [p.class_name for p in event.pours]
        return {
            "decision": event.decision.value,
            "first_pour_class": classes[0] if classes else None,
            "second_pour_class": classes[1] if len(classes) > 1 else None,
            "reason": event.reason,
            "timestamp": event.timestamp.isoformat(),
        }

    def _frame_status(self) -> dict:
        pipeline = self.pipeline
        # Processing rate for the webapp's System Health panel
        # (webapp/system_metrics.py). None until a full window is seen.
        fps = pipeline.rate_monitor.fps
        return {
            "run": self.run_id,
            "cycle": pipeline.cycle_number,
            "awaiting_reset": pipeline.awaiting_reset,
            "decision": pipeline.decision.value if pipeline.decision else None,
            "reason": pipeline.decision_reason,
            "pours": [p.class_name for p in pipeline.pours],
            "fps": round(fps, 2) if fps is not None else None,
            "min_fps": pipeline.rate_monitor.min_fps,
        }

    def _handle_command(self, command: dict) -> None:
        if command.get("type") == "reset_cycle" and isinstance(command.get("cycle"), int):
            self.pipeline.request_reset(command["cycle"])
        else:
            super()._handle_command(command)

    def _should_trigger_next(self, event: SequenceEvent) -> bool:
        """The pour order is confirmed correct -- see webapp_publisher.py's
        "Station handoff" section for why this is checked here (the PASS
        moment) rather than waiting for the later press stroke."""
        return event.decision == Decision.PASS
