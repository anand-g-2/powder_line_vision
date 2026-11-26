"""
src/calibration/camera_settings.py

Persists and applies the "core set" of manual camera controls (auto
exposure, exposure, gain, auto white balance, white-balance temperature)
that the design proposal calls for locking down, and that this project's
own testing found necessary to stop a bright LED display from blooming
into an unreadable blob under auto-exposure -- plus the image controls
(brightness, contrast, gamma, sharpness, backlight compensation) set
from the Calibration tab's Camera 2 sliders. Saving them here, and
re-applying them on every open, means a station never depends on the
camera still remembering values set in another app (AMCap) before an
unplug/power cycle.

Deliberately dependency-light (only cv2/dataclasses/json) so both
webapp/calibration_routes.py and src/pipeline/frame_sources.py can import
it without either pulling in the other's dependencies (no Flask here, no
webapp import from the pipeline side).

IMPORTANT, verified empirically against real hardware in this project:
cv2's CAP_PROP_* control semantics are backend- and camera-specific, and
some cameras don't expose them through OpenCV's standard interface AT
ALL -- calling .set() returns False and .get() reads back -1 for every
control, even ones as basic as brightness/contrast. This is not a bug in
this module: some vendors' cameras only accept these adjustments through
their own proprietary desktop app (which may apply them as a software
pipeline rather than a true firmware/driver-level camera control).
apply_to() below is written defensively for exactly this: it never
raises just because a value didn't "stick", it reports which ones did.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parent.parent.parent / "camera_settings.json"

# Common Windows DSHOW-backend convention (0.75 = auto, 0.25 = manual)
# for CAP_PROP_AUTO_EXPOSURE -- NOT universal. Verified elsewhere in this
# project: some cameras report -1 (unsupported) for this control no
# matter what's written. Treat these as a starting point to try, not a
# guaranteed mapping -- always check the confirmed read-back rather than
# assuming a .set() call took effect.
AUTO_EXPOSURE_MANUAL = 0.25
AUTO_EXPOSURE_AUTO = 0.75

# CAP_PROP_AUTO_WB is more commonly a plain 0/1 flag across backends than
# CAP_PROP_AUTO_EXPOSURE is, but the same "verify, don't assume" caveat
# applies.
AUTO_WB_MANUAL = 0.0
AUTO_WB_AUTO = 1.0

_CAP_PROP_MAP = {
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "exposure": cv2.CAP_PROP_EXPOSURE,
    "gain": cv2.CAP_PROP_GAIN,
    "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "brightness": cv2.CAP_PROP_BRIGHTNESS,
    "contrast": cv2.CAP_PROP_CONTRAST,
    "gamma": cv2.CAP_PROP_GAMMA,
    "sharpness": cv2.CAP_PROP_SHARPNESS,
    "backlight": cv2.CAP_PROP_BACKLIGHT,
}

# Image controls the webapp's Calibration tab offers as sliders (Camera 2
# only, for now): name -> (label, min, max). OpenCV can't query a
# control's range, so these were measured on Station 2's camera by
# probing which values the DirectShow driver accepts. Unlike the
# exposure/gain/white-balance controls above, which the camera that
# prompted removing the old slider UI rejected outright, this camera
# accepts every one of these through OpenCV.
IMAGE_CONTROLS: dict[str, tuple[str, int, int]] = {
    "brightness": ("Brightness", -64, 64),
    "contrast": ("Contrast", 0, 95),
    "gain": ("Gain", 0, 1023),
    "gamma": ("Gamma", 64, 300),
    "sharpness": ("Sharpness", 0, 7),
    "backlight": ("Backlight comp.", 36, 160),
}


def cap_prop(name: str) -> int:
    """The cv2.CAP_PROP_* id for a CameraSettings field name."""
    return _CAP_PROP_MAP[name]

# How close a read-back value needs to be to what was requested to count
# as "confirmed" rather than "silently ignored". Not a tiny epsilon:
# camera drivers commonly round/quantize a requested value to the
# nearest supported step (e.g. integer exposure stops), so demanding
# exact equality would flag normal quantization as a false failure.
def _confirmed(requested: float, readback: float) -> bool:
    return abs(readback - requested) <= max(0.5, abs(requested) * 0.05)


@dataclass(frozen=True)
class CameraSettings:
    auto_exposure: float | None = None
    exposure: float | None = None
    gain: float | None = None
    auto_wb: float | None = None
    wb_temperature: float | None = None
    brightness: float | None = None
    contrast: float | None = None
    gamma: float | None = None
    sharpness: float | None = None
    backlight: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CameraSettings:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def apply_to(self, cap: cv2.VideoCapture) -> list[str]:
        """Applies every non-None field to `cap` via .set(), then reads
        it back via .get() to confirm. Returns a list of human-readable
        warnings for anything that didn't stick (wrong backend, camera
        doesn't support that control, driver clamped/quantized it) --
        never raises for this, since a camera silently ignoring a
        control is expected/common, not exceptional. Fields left as None
        are never touched, so a caller can apply a partial update (e.g.
        just `exposure`) without disturbing other live settings."""
        warnings: list[str] = []
        for name, prop in _CAP_PROP_MAP.items():
            value = getattr(self, name)
            if value is None:
                continue
            ok = cap.set(prop, value)
            readback = cap.get(prop)
            if not ok or not _confirmed(value, readback):
                warnings.append(f"{name}: requested {value!r}, camera reports {readback!r} (likely unsupported)")
        return warnings

    @classmethod
    def read_from(cls, cap: cv2.VideoCapture) -> CameraSettings:
        """Best-effort snapshot of every control's current value."""
        values: dict[str, float | None] = {}
        for name, prop in _CAP_PROP_MAP.items():
            try:
                values[name] = cap.get(prop)
            except cv2.error:
                values[name] = None
        return cls(**values)


_store_lock = threading.Lock()


def load_for(camera_index: int, path: str | Path = DEFAULT_SETTINGS_PATH) -> CameraSettings | None:
    """Returns the persisted settings for this camera index, or None if
    nothing has been saved for it yet (a brand-new/never-calibrated
    camera -- the caller should just leave the camera at its power-on
    defaults in that case, not invent values)."""
    p = Path(path)
    if not p.exists():
        return None
    with _store_lock:
        all_settings = json.loads(p.read_text())
    entry = all_settings.get(str(camera_index))
    return CameraSettings.from_dict(entry) if entry is not None else None


def save_for(camera_index: int, settings: CameraSettings, path: str | Path = DEFAULT_SETTINGS_PATH) -> None:
    """Read-modify-write of the whole {"<index>": {...}} file, so saving
    one camera's settings never clobbers another's. Guarded by a lock
    since the webapp can trigger rapid saves (e.g. one per slider
    release) from multiple request threads."""
    p = Path(path)
    with _store_lock:
        all_settings = json.loads(p.read_text()) if p.exists() else {}
        all_settings[str(camera_index)] = settings.to_dict()
        p.write_text(json.dumps(all_settings, indent=2))
