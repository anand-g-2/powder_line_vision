"""
src/pipeline/frame_sources.py

Frame sources for WeighingStationPipeline.process_frame(): a live
camera for production, or a recorded video file for repeatable
testing/development — the pipeline itself is identical either way,
only the (frame, timestamp) stream differs.

Video timestamps are derived from frame_index / fps rather than
container metadata (cv2.CAP_PROP_POS_MSEC), which some codecs/
containers populate unreliably. frame_index/fps is deterministic and
reproduces identically on every run against the same file — important
since the presence gate's debounce and the stability gate are both
timing-sensitive.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import cv2
import numpy as np
import structlog

from src.calibration.camera_devices import open_camera
from src.calibration.camera_settings import load_for as load_camera_settings

log = structlog.get_logger(__name__)

_ASSUMED_FPS_IF_UNKNOWN = 30.0


def probe_video_fps(path: str) -> float:
    """Reads just the fps metadata from a video file, without consuming
    any frames. Used to size an annotated-output video writer to match
    the source's playback speed (src/utils/annotated_output.py)."""
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video at {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()

    if not fps or fps <= 0:
        log.warning("frame_sources.fps_unavailable", path=path, assumed_fps=_ASSUMED_FPS_IF_UNKNOWN)
        return _ASSUMED_FPS_IF_UNKNOWN
    return fps


def iter_video_frames(path: str, realtime: bool = False) -> Iterator[tuple[np.ndarray, float]]:
    """Yields (frame, timestamp_seconds) for every frame in the video at
    `path`, timestamps starting at 0 and advancing by 1/fps per frame.

    `realtime` (default False) replays the video the way a live camera
    delivers it with iter_camera_frames(latest_only=True): a background
    thread decodes the video paced to the wall clock, and the consumer
    always gets the NEWEST decoded frame, skipping any it was too slow
    for -- so a live preview plays at real speed, not in slow motion.
    Decoding on its own thread (like _LatestFrameReader) overlaps it
    with detection; decoding in the consumer's loop instead made a Pi 5
    pay ~26 ms decode + ~15 ms per skipped frame's grab on top of
    ~50 ms detection, drop far more frames than the live camera path
    does, and miss pours the camera path would catch. Timestamps stay
    each yielded frame's own frame_index/fps, so time-based logic
    downstream still sees correct video time. Which frames get skipped
    depends on processing speed, so a realtime replay is NOT
    frame-for-frame reproducible -- leave it off for offline evaluation
    and annotated-output runs."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise FileNotFoundError(f"Could not open video at {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = _ASSUMED_FPS_IF_UNKNOWN
        log.warning("frame_sources.fps_unavailable", path=path, assumed_fps=fps)

    reader: _PacedVideoReader | None = None
    try:
        if realtime:
            reader = _PacedVideoReader(cap, fps)
            yield from reader.frames()
            return

        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, frame_index / fps
            frame_index += 1
    finally:
        if reader is not None:
            reader.stop()
        cap.release()


class _PacedVideoReader:
    """The video-file counterpart of _LatestFrameReader: decodes `cap`
    on a background thread at the video's own frame rate (paced to the
    wall clock, never ahead of it) and keeps only the newest frame,
    timestamped frame_index/fps. Each frame is handed out at most once."""

    def __init__(self, cap: cv2.VideoCapture, fps: float) -> None:
        self._cap = cap
        self._fps = fps
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, float] | None = None
        self._seq = 0
        self._done = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="video-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        frame_index = 0
        start = time.monotonic()
        while not self._stop:
            ahead = frame_index / self._fps - (time.monotonic() - start)
            if ahead > 0:
                time.sleep(ahead)
            ok, frame = self._cap.read()
            with self._cond:
                if not ok:
                    self._done = True
                    self._cond.notify_all()
                    return
                self._latest = (frame, frame_index / self._fps)
                self._seq += 1
                self._cond.notify_all()
            frame_index += 1

    def frames(self) -> Iterator[tuple[np.ndarray, float]]:
        last_seq = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._seq != last_seq or self._done)
                if self._seq == last_seq:  # done, and nothing new since
                    return
                last_seq = self._seq
                latest = self._latest
            yield latest

    def stop(self) -> None:
        """Stops the reader thread. Must finish before cap.release() --
        releasing a capture mid-read() on another thread can crash."""
        self._stop = True
        self._thread.join(timeout=2.0)


class _LatestFrameReader:
    """Reads a camera continuously on a background thread and keeps only
    the newest frame, so a consumer slower than the camera always gets
    the most recent frame instead of an ever-older buffered one. Each
    frame is timestamped (time.monotonic()) the moment it's read, and
    each one is handed out at most once."""

    def __init__(self, cap: cv2.VideoCapture, camera_index: int) -> None:
        self._cap = cap
        self._camera_index = camera_index
        self._cond = threading.Condition()
        self._latest: tuple[np.ndarray, float] | None = None
        self._seq = 0
        self._done = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name=f"camera{camera_index}-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            ok, frame = self._cap.read()
            timestamp = time.monotonic()
            with self._cond:
                if not ok:
                    log.warning("frame_sources.camera_read_failed", camera_index=self._camera_index)
                    self._done = True
                    self._cond.notify_all()
                    return
                self._latest = (frame, timestamp)
                self._seq += 1
                self._cond.notify_all()

    def frames(self) -> Iterator[tuple[np.ndarray, float]]:
        last_seq = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._seq != last_seq or self._done)
                if self._seq == last_seq:  # done, and nothing new since
                    return
                last_seq = self._seq
                latest = self._latest
            yield latest

    def stop(self) -> None:
        """Stops the reader thread. Must finish before cap.release() --
        releasing a capture mid-read() on another thread can crash."""
        self._stop = True
        self._thread.join(timeout=2.0)


def iter_camera_frames(
    camera_index: int = 0, warmup_frames: int = 0, apply_saved_settings: bool = True, latest_only: bool = False
) -> Iterator[tuple[np.ndarray, float]]:
    """Yields (frame, timestamp_seconds) from a live camera, timestamped
    with wall-clock time. Runs until the camera stops producing frames
    or the caller stops iterating (e.g. breaks out of a for-loop).

    `apply_saved_settings` (default True): if the webapp's Calibration
    tab has saved exposure/gain/white-balance values for this camera
    index (src/calibration/camera_settings.py), they're applied here
    before the warmup loop -- so tuning done there actually takes effect
    on real runs, not just in the calibration preview. Pass False to
    skip this (e.g. --ignore-saved-camera-settings on the CLI runners)
    if a bad persisted value is causing problems and you want the
    camera's own power-on defaults instead.

    `warmup_frames` are read and discarded immediately after opening,
    before the first frame is yielded to the caller. Most webcams are
    still ramping auto-exposure/auto-white-balance for a moment right
    after opening (this can still apply even with manual values just
    set above -- some sensors take a moment to settle regardless);
    RegionChangeGate (src/presence/region_change_gate.py) captures its
    fixed reference from the very first frame it ever sees, so if that
    frame lands mid-ramp, later (settled) frames read as "changed"
    against it -- opening the weighing gate on its own before anything
    was actually placed. Defaults to 0 (no warm-up) --
    run_weighing_station.py's --camera-warmup-frames chooses the real
    default for live runs; this default keeps this function's own
    behavior unchanged for any other caller.

    `latest_only` (default False): read the camera on a background
    thread and always yield the NEWEST frame, skipping any that arrived
    while the caller was still busy with the previous one -- so a caller
    slower than the camera never falls further and further behind (see
    _LatestFrameReader). Only for time-based callers (Station 2); a
    caller that counts frames (Station 1's gates) keeps the default."""
    cap = open_camera(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open camera index {camera_index}")

    if apply_saved_settings:
        saved_settings = load_camera_settings(camera_index)
        if saved_settings is not None:
            for warning in saved_settings.apply_to(cap):
                log.warning("frame_sources.camera_setting_not_confirmed", camera_index=camera_index, detail=warning)

    reader: _LatestFrameReader | None = None
    try:
        for _ in range(warmup_frames):
            ok, _ = cap.read()
            if not ok:
                log.warning("frame_sources.camera_warmup_read_failed", camera_index=camera_index)
                break

        if latest_only:
            reader = _LatestFrameReader(cap, camera_index)
            yield from reader.frames()
            return

        while True:
            ok, frame = cap.read()
            if not ok:
                log.warning("frame_sources.camera_read_failed", camera_index=camera_index)
                break
            yield frame, time.monotonic()
    finally:
        if reader is not None:
            reader.stop()
        cap.release()
