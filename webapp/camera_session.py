"""
webapp/camera_session.py

The Calibration tab is the first thing in this codebase where the
webapp process itself opens and owns a live cv2.VideoCapture (everywhere
else, live capture is owned by a separately-run pipeline process -- see
webapp/app.py's module docstring). This module is the one place that
capture is created, locked, read, tuned, and released, so the rest of
the app never touches cv2.VideoCapture directly.

Thread-safety: cv2.VideoCapture is not documented thread-safe, and
Flask's threaded dev server can run the MJPEG preview generator and
other requests (open/close) on different threads at the same time. A
single global lock serializes every .read()/.set()/.get() call across
all sessions -- simple and correct; at most two sessions exist at once
in practice (one per station), so lock contention is not a real concern
here.

Whatever's in camera_settings.json is applied on open. Camera 2's image
sliders (brightness, contrast, ...) change controls live through
set_control() -- see webapp/calibration_routes.py's module docstring
for why that's Camera 2 only.
"""
from __future__ import annotations

import threading
import time

import cv2
import structlog

from src.calibration.camera_devices import open_camera
from src.calibration.camera_settings import cap_prop, load_for

log = structlog.get_logger(__name__)

_IDLE_TIMEOUT_SECONDS = 300.0


class CameraBusyError(Exception):
    """Raised when a station tries to open a camera index another
    station's session currently owns."""


_lock = threading.Lock()
_sessions: dict[int, dict] = {}  # camera_index -> {"cap", "owner_station", "last_used"}


def _sweep_idle_locked() -> None:
    """Releases any session untouched for _IDLE_TIMEOUT_SECONDS. A
    backstop, not the primary release path -- see calibration_routes.py's
    /preview generator (releases on client disconnect) and the explicit
    /session/close route (released on leaving the tab). Must be called
    with _lock already held."""
    now = time.monotonic()
    stale = [idx for idx, s in _sessions.items() if now - s["last_used"] > _IDLE_TIMEOUT_SECONDS]
    for idx in stale:
        log.warning("camera_session.idle_release", camera_index=idx, owner_station=_sessions[idx]["owner_station"])
        _sessions.pop(idx)["cap"].release()


def open_session(camera_index: int, station: str) -> dict:
    """Opens (or reuses) the capture at `camera_index` for `station`,
    applying any settings previously saved for this device (see
    src/calibration/camera_settings.py) before handing control back.
    Raises CameraBusyError if a *different* station currently owns this
    index -- reusing another station's live session silently would let
    one station's slider changes leak into the other's."""
    with _lock:
        _sweep_idle_locked()

        existing = _sessions.get(camera_index)
        if existing is not None:
            if existing["owner_station"] != station:
                raise CameraBusyError(
                    f"camera index {camera_index} is already open for {existing['owner_station']!r}"
                )
            existing["last_used"] = time.monotonic()
            cap = existing["cap"]
        else:
            cap = open_camera(camera_index)
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"could not open camera index {camera_index}")

            saved = load_for(camera_index)
            warnings = saved.apply_to(cap) if saved is not None else []
            for warning in warnings:
                log.warning("camera_session.saved_setting_not_confirmed", camera_index=camera_index, detail=warning)

            _sessions[camera_index] = {"cap": cap, "owner_station": station, "last_used": time.monotonic()}

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return {"width": width, "height": height}


def read_frame(camera_index: int):
    """Returns one BGR frame, or None if the read failed / no session is
    open for this index."""
    with _lock:
        session = _sessions.get(camera_index)
        if session is None:
            return None
        session["last_used"] = time.monotonic()
        ok, frame = session["cap"].read()
    return frame if ok else None


def get_controls(camera_index: int, names) -> dict[str, float] | None:
    """Current value of each control in `names` (CameraSettings field
    names) on the open session, or None if no session is open."""
    with _lock:
        session = _sessions.get(camera_index)
        if session is None:
            return None
        session["last_used"] = time.monotonic()
        return {name: session["cap"].get(cap_prop(name)) for name in names}


def set_control(camera_index: int, name: str, value: float) -> float | None:
    """Sets one control live on the open session (the preview shows the
    effect immediately; nothing is saved) and returns the camera's
    read-back value -- which may differ if the driver clamped it. None
    if no session is open."""
    with _lock:
        session = _sessions.get(camera_index)
        if session is None:
            return None
        session["last_used"] = time.monotonic()
        cap = session["cap"]
        cap.set(cap_prop(name), value)
        return cap.get(cap_prop(name))


def owner_of(camera_index: int) -> str | None:
    """Which station's calibration preview currently holds this camera
    index open, or None. webapp/station_runner.py checks this before
    starting a station, since a camera can only be opened once."""
    with _lock:
        session = _sessions.get(camera_index)
        return session["owner_station"] if session is not None else None


def close_session(camera_index: int, station: str) -> None:
    """Releases the capture if `station` is its current owner. A no-op
    (not an error) if nothing's open or another station owns it, since
    this is called from best-effort places (tab close, station switch)
    where raising would just be noise."""
    with _lock:
        session = _sessions.get(camera_index)
        if session is not None and session["owner_station"] == station:
            _sessions.pop(camera_index)["cap"].release()
