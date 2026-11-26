"""
src/pipeline/run_weighing_station.py

Drives a WeighingStationPipeline off either a live camera or a recorded
video file — the same pipeline either way, per §04 of the design
proposal; only the frame source (src/pipeline/frame_sources.py)
differs. Recorded video is the intended path for repeatable testing and
development against real footage, since a video replays identically on
every run, whereas a live camera doesn't.

Decision/control parameters (targets, tolerance, stability, snapshot
settings) come from config/station1_config.yaml — see that file for
what each one means. `tolerance`, `required_matches`, `window_size`,
and `snapshot_dir` can still be overridden for a single run via a
matching flag below, without editing the file; `targets` (the list of
target values/counts) is config-only, since there's no single-value
flag that maps onto a list.

    python -m src.pipeline.run_weighing_station --video sample.mp4 --calibration calibration.json
    python -m src.pipeline.run_weighing_station --camera 0 --calibration calibration.json
    python -m src.pipeline.run_weighing_station --video sample.mp4 --calibration calibration.json --tolerance 1.0

Add --annotated-output and/or --show to visualize the run: the
calibrated regions, live episode/OCR/stability/batch state, and a
persistent PASS/FAIL banner drawn over each frame (src/utils/annotator.py).

    python -m src.pipeline.run_weighing_station --video sample.mp4 --calibration calibration.json --annotated-output annotated.avi
    python -m src.pipeline.run_weighing_station --camera 0 --calibration calibration.json --show

Or add --webapp-url to push the same annotated frames (and every
PASS/FAIL event) to a running `python -m webapp.app` instance instead
(src/utils/weighing_publisher.py) -- the browser's Live Monitoring page
then shows this run automatically, no file upload involved. Replaces
--annotated-output/--show for this run rather than combining with them.

    python -m src.pipeline.run_weighing_station --video sample.mp4 --calibration calibration.json --webapp-url http://127.0.0.1:5000
    python -m src.pipeline.run_weighing_station --camera 0 --calibration calibration.json --webapp-url http://127.0.0.1:5000
"""
from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Callable, Iterable

import numpy as np
import structlog

from src.calibration.station_calibration import StationCalibration, rotate_frame
from src.config import DEFAULT_CONFIG_PATH, StationConfig
from src.pipeline.data_types import WeighingEvent
from src.pipeline.frame_sources import iter_camera_frames, iter_video_frames, probe_video_fps
from src.pipeline.graceful_stop import install_stop_handlers
from src.pipeline.weighing_station import WeighingStationPipeline
from src.utils.annotated_output import AnnotatedOutputSink
from src.utils.weighing_publisher import WeighingWebappPublisher

log = structlog.get_logger(__name__)


def run(
    pipeline: WeighingStationPipeline,
    frames: Iterable[tuple[np.ndarray, float]],
    on_event: Callable[[WeighingEvent], None] | None = None,
    on_frame: Callable[[np.ndarray, WeighingEvent | None], None] | None = None,
) -> None:
    """Feeds a (frame, timestamp) stream through `pipeline`, invoking
    `on_event` for every WeighingEvent produced and `on_frame` for
    EVERY frame (event or not — e.g. for visualization, which needs to
    draw continuous gate/stability state, not just moments an event
    fires). Consumes `frames` fully — for a video that means until end
    of file; for a live camera that means indefinitely, until the
    camera stops or the source is otherwise interrupted."""
    try:
        for frame, timestamp in frames:
            event = pipeline.process_frame(frame, timestamp=timestamp)
            if event is not None and on_event is not None:
                on_event(event)
            if on_frame is not None:
                on_frame(frame, event)
                if getattr(on_frame, "stop_requested", False):
                    # Set by AnnotatedOutputSink when the operator presses
                    # 'q'/Esc in the --show window -- a clean way to end the
                    # run without Ctrl+C. Any other on_frame callable simply
                    # doesn't have this attribute, so getattr's default
                    # keeps this a no-op for them.
                    log.info("run_weighing_station.stopped_by_user")
                    break
    finally:
        # A run that ends mid-plate (video EOF, 'q', Ctrl+C) still owes
        # the last PASS its publication (snapshot, log, on_event).
        final_event = pipeline.flush_pending_log()
        if final_event is not None and on_event is not None:
            on_event(final_event)


def _log_event(event: WeighingEvent) -> None:
    log.info(
        "weighing_station.event",
        decision=event.decision.value,
        value=event.reading.value,
        target=event.target,
        tolerance=event.tolerance,
        reason=event.reason,
        snapshot_path=str(event.snapshot_path) if event.snapshot_path else None,
    )


def _apply_overrides(config: StationConfig, args: argparse.Namespace) -> StationConfig:
    """Layers any CLI flags the operator actually passed on top of the
    loaded config, leaving every other value as configured. Re-runs
    StationConfig's validation on the result."""
    overrides = {
        "tolerance": args.tolerance,
        "required_matches": args.required_matches,
        "window_size": args.window_size,
        "removal_frames_required": args.removal_frames,
        "snapshot_dir": args.snapshot_dir,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    return dataclasses.replace(config, **overrides) if overrides else config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Station 1 against a camera feed or a recorded video.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=str, help="Path to a recorded video file.")
    source.add_argument("--camera", type=int, help="Camera index for a live feed.")
    parser.add_argument("--calibration", type=str, required=True, help="Path to a calibration JSON file.")
    parser.add_argument(
        "--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to the station config YAML."
    )
    parser.add_argument("--tolerance", type=float, default=None, help="Override tolerance from the config.")
    parser.add_argument("--required-matches", type=int, default=None, help="Override required_matches from the config.")
    parser.add_argument("--window-size", type=int, default=None, help="Override window_size from the config.")
    parser.add_argument(
        "--removal-frames", type=int, default=None, help="Override removal_frames_required from the config."
    )
    parser.add_argument("--snapshot-dir", type=str, default=None, help="Override snapshot_dir from the config.")
    parser.add_argument(
        "--annotated-output", type=str, default=None, help="Write an annotated copy of the frames to this video file."
    )
    parser.add_argument("--show", action="store_true", help="Show a live annotated preview window.")
    parser.add_argument(
        "--webapp-url",
        type=str,
        default=None,
        help=(
            "Push annotated frames and PASS/FAIL events to a running 'python -m webapp.app' instance "
            "at this base URL (e.g. http://127.0.0.1:5000), for its Live Monitoring page -- replaces "
            "--annotated-output/--show for this run rather than combining with them."
        ),
    )
    parser.add_argument(
        "--annotated-fps",
        type=float,
        default=20.0,
        help="Frame rate for --annotated-output with --camera (ignored for --video, which uses the source's own fps).",
    )
    parser.add_argument(
        "--camera-warmup-frames",
        type=int,
        default=30,
        help=(
            "Frames to read and discard right after opening --camera, before the gate's fixed "
            "reference frame is captured -- lets auto-exposure/white-balance settle first, so the "
            "weighing gate doesn't fire on its own before anything is placed (ignored for --video)."
        ),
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
            "With --webapp-url: never hand off to Station 2 or stop after the batch completes -- "
            "keep processing frames regardless. For testing this station alone, on one camera, "
            "without Station 2 also running (see src/utils/webapp_publisher.py's 'Station handoff')."
        ),
    )
    args = parser.parse_args()

    config = _apply_overrides(StationConfig.load(args.config), args)
    calibration = StationCalibration.load(args.calibration)
    pipeline = WeighingStationPipeline.from_config(calibration, config)

    frames = (
        iter_video_frames(args.video)
        if args.video
        else iter_camera_frames(
            args.camera,
            warmup_frames=args.camera_warmup_frames,
            apply_saved_settings=not args.ignore_saved_camera_settings,
        )
    )
    # TEMPORARY: compensates for the camera's current physical tilt --
    # see StationCalibration.rotation_degrees / rotate_frame. Applied
    # once, here, before anything (process_frame, the annotator, the
    # snapshot writer, WeighingWebappPublisher) ever sees a frame, so every
    # consumer downstream of `frames` stays consistent with the regions
    # calibrate_station.py marked on an already-rotated reference frame.
    # Remove this wrap (and rotation_degrees itself) once the camera is
    # re-mounted level.
    if calibration.rotation_degrees != 0.0:
        frames = ((rotate_frame(frame, calibration.rotation_degrees), ts) for frame, ts in frames)

    sink = None
    if args.webapp_url:
        if args.annotated_output or args.show:
            log.warning("run_weighing_station.webapp_url_replaces_local_output")
        sink = WeighingWebappPublisher(
            pipeline, calibration, webapp_url=args.webapp_url, station="station1", continuous=args.continuous
        )
    elif args.annotated_output or args.show:
        fps = probe_video_fps(args.video) if args.video else args.annotated_fps
        sink = AnnotatedOutputSink(pipeline, calibration, output_path=args.annotated_output, show=args.show, fps=fps)

    try:
        run(pipeline, frames, on_event=_log_event, on_frame=sink)
    except KeyboardInterrupt:
        # Ctrl+C, or the webapp's Stop button (see graceful_stop.py).
        log.info("run_weighing_station.stopped")
    finally:
        if sink is not None:
            sink.close()


if __name__ == "__main__":
    install_stop_handlers()
    main()
    