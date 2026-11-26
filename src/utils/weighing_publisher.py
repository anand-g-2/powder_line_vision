"""
src/utils/weighing_publisher.py

Station 1's (weighing) link to the webapp: streams its annotated frames
and PASS/FAIL events to the "station1" Live Monitoring card, and hands
off to Station 2 once the batch is complete. All the shared mechanics
(background sending, end of run, the handoff itself) live in
src/utils/webapp_publisher.py -- see that module's docstring.

Imported only by src/pipeline/run_weighing_station.py. Must never import
anything from Station 2 (plate detector, ultralytics, torch): Station 1
runs PaddleOCR on the GPU, which can't share a process with PyTorch --
see webapp_publisher.py's "WHY THREE MODULES" note.
"""
from __future__ import annotations

from src.calibration.station_calibration import StationCalibration
from src.pipeline.data_types import Decision, WeighingEvent
from src.pipeline.weighing_station import WeighingStationPipeline
from src.utils.annotator import FrameAnnotator
from src.utils.webapp_publisher import BaseWebappPublisher


class WeighingWebappPublisher(BaseWebappPublisher):
    """Station 1 (weighing) -> the "station1" Live Monitoring card."""

    def __init__(
        self,
        pipeline: WeighingStationPipeline,
        calibration: StationCalibration,
        webapp_url: str,
        station: str = "station1",
        background: bool = True,
        continuous: bool = False,
    ) -> None:
        super().__init__(pipeline, FrameAnnotator(calibration), webapp_url, station, background, continuous)

    def _event_document(self, event: WeighingEvent) -> dict:
        return {
            "decision": event.decision.value,
            "detected_weight": event.reading.value,
            "target_weight": event.target,
            "tolerance": event.tolerance,
            "reason": event.reason,
            "batch_complete": event.batch_complete,
            "timestamp": event.timestamp.isoformat(),
        }

    def _should_trigger_next(self, event: WeighingEvent) -> bool:
        """The batch's last required reading just PASSed -- see
        webapp_publisher.py's "Station handoff" section."""
        return event.decision == Decision.PASS and event.batch_complete
