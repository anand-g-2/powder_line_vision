"""
src/pipeline/run_pour_sequence_station.py

Drives a PourSequenceStationPipeline off either a live camera or a
recorded video file -- the same pipeline either way, per §05 of the
design proposal; only the frame source (src/pipeline/frame_sources.py,
shared with Station 1) differs. Recorded video is the intended path for
repeatable testing and development, since a video replays identically
on every run, whereas a live camera doesn't.

Decision/control parameters (pour_sequence, pour-event and press-stroke
thresholds, snapshot settings) come from config/station2_config.yaml -- see that
file for what each one means.

    python -m src.pipeline.run_pour_sequence_station --video sample.mp4 --calibration pour_zone.json
    python -m src.pipeline.run_pour_sequence_station --camera 0 --calibration pour_zone.json

Add --annotated-output and/or --show to visualize the run: the pour
zone, live detections, cycle/press state, and the current mould's OK/NC
banner drawn over each frame (src/utils/pour_sequence_annotator.py).
This never affects the decision pipeline itself -- it only observes the
same pipeline object `run()` is already driving.

    python -m src.pipeline.run_pour_sequence_station --video sample.mp4 --calibration pour_zone.json --annotated-output annotated.avi
    python -m src.pipeline.run_pour_sequence_station --camera 0 --calibration pour_zone.json --show

Or add --webapp-url to push the same annotated frames (and every
PASS/FAIL event) to a running `python -m webapp.app` instance instead
(src/utils/pour_sequence_publisher.py) -- the browser's Live Monitoring page
then shows this run in the Station 2 card, alongside Station 1 if
run_weighing_station.py is publishing too. Replaces
--annotated-output/--show for this run rather than combining with them.
With --webapp-url a --video plays at real speed, skipping the frames
processing can't keep up with (like a live camera would) -- see
frame_sources.iter_video_frames(realtime=True).

    python -m src.pipeline.run_pour_sequence_station --video sample.mp4 --calibration pour_zone.json --webapp-url http://127.0.0.1:5000
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterable

import numpy as np
import structlog

from src.calibration.pour_zone_calibration import PourZoneCalibration
from src.calibration.station_calibration import rotate_frame
from src.pipeline.frame_sources import iter_camera_frames, iter_video_frames, probe_video_fps
from src.pipeline.graceful_stop import install_stop_handlers
from src.pipeline.pour_sequence_station import PourSequenceStationPipeline
from src.pipeline.pour_sequence_types import SequenceEvent
from src.pour_sequence_config import DEFAULT_CONFIG_PATH, PourSequenceConfig
from src.utils.pour_sequence_annotated_output import PourSequenceAnnotatedOutputSink
from src.utils.plc_modbus_output import PlcModbusOutput
from src.utils.pour_sequence_publisher import PourSequenceWebappPublisher

log = structlog.get_logger(__name__)


def run(
    pipeline: PourSequenceStationPipeline,
    frames: Iterable[tuple[np.ndarray, float]],
    on_event: Callable[[SequenceEvent], None] | None = None,
    on_frame: Callable[[np.ndarray, SequenceEvent | None], None] | None = None,
    plc_output: PlcModbusOutput | None = None,
) -> None:
    """Feeds a (frame, timestamp) stream through `pipeline`, invoking
    `on_event` for every SequenceEvent produced and `on_frame` for
    EVERY frame (event or not). If given, `plc_output` gets the
    current OK/NC decision after every frame (config's
    plc_output_enabled). Consumes `frames` fully -- for a video
    that means until end of file; for a live camera that means
    indefinitely, until the camera stops, `on_frame` requests a stop
    (PourSequenceWebappPublisher, once it's handed off to the other
    station -- see that module's docstring), or the source is otherwise
    interrupted."""
    for frame, timestamp in frames:
        event = pipeline.process_frame(frame, timestamp)
        if plc_output is not None:
            plc_output.update(pipeline.decision, pipeline.cycle_number)
        if event is not None and on_event is not None:
            on_event(event)
        if on_frame is not None:
            on_frame(frame, event)
            if getattr(on_frame, "stop_requested", False):
                log.info("run_pour_sequence_station.stopped_by_user")
                break


def _log_event(event: SequenceEvent) -> None:
    log.info(
        "pour_sequence_station.event",
        decision=event.decision.value,
        pours=[p.class_name for p in event.pours],
        reason=event.reason,
        snapshot_path=str(event.snapshot_path) if event.snapshot_path else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Station 2 against a camera feed or a recorded video.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=str, help="Path to a recorded video file.")
    source.add_argument("--camera", type=int, help="Camera index for a live feed.")
    parser.add_argument("--calibration", type=str, required=True, help="Path to a pour-zone calibration JSON file.")
    parser.add_argument(
        "--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to the station config YAML."
    )
    parser.add_argument(
        "--annotated-output", type=str, default=None, help="Write an annotated copy of the frames to this video file."
    )
    parser.add_argument("--show", action="store_true", help="Show a live annotated preview window.")
    parser.add_argument(
        "--webapp-url",
        type=str,
        default=None,
        help=(
            "Base URL of a running `python -m webapp.app` (e.g. http://127.0.0.1:5000) to stream "
            "annotated frames and PASS/FAIL events to its Station 2 card. Replaces --annotated-output/--show."
        ),
    )
    parser.add_argument(
        "--annotated-fps",
        type=float,
        default=20.0,
        help="Frame rate for --annotated-output with --camera (ignored for --video, which uses the source's own fps).",
    )
    parser.add_argument(
        "--ignore-saved-camera-settings",
        action="store_true",
        help=(
            "Skip applying exposure/gain/white-balance values previously saved via the webapp's "
            "Calibration tab for --camera's index -- troubleshooting escape hatch if a bad saved "
            "value is causing problems (ignored for --video)."
        ),
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help=(
            "With --webapp-url: never hand off to Station 1 or stop after the pour order is "
            "confirmed -- keep processing frames regardless. For testing this station alone, on "
            "one camera, without Station 1 also running (see src/utils/webapp_publisher.py's "
            "'Station handoff')."
        ),
    )
    args = parser.parse_args()

    config = PourSequenceConfig.load(args.config)
    calibration = PourZoneCalibration.load(args.calibration)
    pipeline = PourSequenceStationPipeline.from_config(calibration, config)

    # Station 2's logic is time-based, so it can safely skip frames it
    # can't keep up with: a live camera always hands over its NEWEST
    # frame (no growing backlog/latency), and a video streamed to the
    # webapp plays at real speed instead of in slow motion. A video run
    # without --webapp-url (offline review, --annotated-output) still
    # processes every frame, reproducibly.
    frames = (
        iter_video_frames(args.video, realtime=bool(args.webapp_url))
        if args.video
        else iter_camera_frames(
            args.camera, apply_saved_settings=not args.ignore_saved_camera_settings, latest_only=True
        )
    )
    # Same as run_weighing_station.py: rotate once, before anything
    # downstream sees a frame, so the pour zone (marked on a rotated
    # frame) lines up for detection, the annotator, and snapshots alike.
    if calibration.rotation_degrees != 0.0:
        frames = ((rotate_frame(frame, calibration.rotation_degrees), ts) for frame, ts in frames)

    sink = None
    if args.webapp_url:
        if args.annotated_output or args.show:
            log.warning("run_pour_sequence_station.webapp_url_replaces_local_output")
        sink = PourSequenceWebappPublisher(pipeline, calibration, webapp_url=args.webapp_url, continuous=args.continuous)
    elif args.annotated_output or args.show:
        fps = probe_video_fps(args.video) if args.video else args.annotated_fps
        sink = PourSequenceAnnotatedOutputSink(
            pipeline, calibration, output_path=args.annotated_output, show=args.show, fps=fps
        )

    plc_output = PlcModbusOutput.from_config(config) if config.plc_output_enabled else None

    try:
        run(pipeline, frames, on_event=_log_event, on_frame=sink, plc_output=plc_output)
    except KeyboardInterrupt:
        # Ctrl+C, or the webapp's Stop button (see graceful_stop.py).
        log.info("run_pour_sequence_station.stopped")
    finally:
        if sink is not None:
            sink.close()
        if plc_output is not None:
            plc_output.close()


if __name__ == "__main__":
    install_stop_handlers()
    main()
