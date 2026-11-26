"""
src/calibration/camera_devices.py

Maps each station's logical camera ("Camera 1 / Weighing Station",
"Camera 2 / Pouring Station") to the OS device index OpenCV should open
for it. There's no reliable way to know in advance which physical camera
will enumerate to which index -- that depends on USB port, driver load
order, and what else is plugged in -- so the webapp's Calibration tab
probes what's actually available (probe_available_cameras) and lets the
operator assign indices to stations once; the result is persisted here
so it doesn't need to be redone on every run.
"""
from __future__ import annotations

import base64
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import structlog

log = structlog.get_logger(__name__)

DEFAULT_DEVICE_MAP_PATH = Path(__file__).resolve().parent.parent.parent / "camera_devices.json"

# OpenCV backend used for EVERY live-camera open in this project (probe,
# webapp calibration session, pipeline runs, calibrate_station.py).
# On Windows the default backend is Media Foundation, which was measured
# taking 3-25 s per index just to open (a full probe of 10 indices could
# take well over a minute); DirectShow opens the same cameras in
# 0.1-0.6 s. It must be the same backend everywhere because the two
# enumerate devices DIFFERENTLY -- the same physical camera can be index
# 2 under one and index 3 under the other -- so an index saved in
# camera_devices.json only means something for the backend that probed it.
CAMERA_BACKEND = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY

# Resolution requested on EVERY live-camera open. Without it DirectShow
# hands over the driver's default format -- 640x480 on Station 2's camera
# (measured) -- even though the same camera records 1920x1080 in AMCap /
# the Windows Camera app, which is what the plate detector's training
# crops were cut from. Calibration and inference both go through
# open_camera(), so a saved region always matches the frames it's applied
# to.
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30


def open_camera(index: int) -> cv2.VideoCapture:
    """Opens `index` with CAMERA_BACKEND at CAMERA_WIDTH x CAMERA_HEIGHT.

    MJPG is requested AFTER the size: at 1080p raw YUY2 only managed
    5 fps on Station 2's camera, and setting the fourcc first was
    ignored by DirectShow (still YUY2); size-then-MJPG gave a full-rate
    1080p stream. Logs a warning if the camera delivers a different size
    -- the caller still gets whatever the camera supports."""
    cap = cv2.VideoCapture(index, CAMERA_BACKEND)
    if not cap.isOpened():
        return cap
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # On Linux (V4L2) the switch to MJPG keeps the frame interval
    # negotiated for 1080p YUYV -- 5 fps on Station 2's camera (measured
    # 2026-10-17), which capped Station 2 at 4.9 fps. Ask for a real rate.
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (width, height) != (CAMERA_WIDTH, CAMERA_HEIGHT):
        log.warning(
            "camera_devices.resolution_not_applied",
            camera_index=index,
            requested=f"{CAMERA_WIDTH}x{CAMERA_HEIGHT}",
            actual=f"{width}x{height}",
        )
    return cap


@dataclass(frozen=True)
class CameraDeviceMap:
    station1: int | None = None
    station2: int | None = None

    def __post_init__(self) -> None:
        if self.station1 is not None and self.station1 == self.station2:
            raise ValueError(
                f"station1 and station2 can't both be camera index {self.station1} -- "
                "each station has its own physical camera"
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> CameraDeviceMap:
        return cls(station1=data.get("station1"), station2=data.get("station2"))

    def save(self, path: str | Path = DEFAULT_DEVICE_MAP_PATH) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path = DEFAULT_DEVICE_MAP_PATH) -> CameraDeviceMap:
        if not Path(path).exists():
            return cls()
        data = json.loads(Path(path).read_text())
        return cls.from_dict(data)


def probe_available_cameras(max_index: int = 10) -> list[dict]:
    """Tries opening camera indices 0..max_index-1 one at a time (never
    more than one held open at once) and reports which ones respond,
    with a small JPEG thumbnail so an operator can tell physical cameras
    apart without unplugging anything. Best-effort: a camera that's
    already open elsewhere (e.g. held by a running pipeline process, or
    by this same webapp's own calibration session) will report as
    unavailable here rather than raising, since opening it a second time
    is itself the thing that can fail on Windows."""
    results = []
    for index in range(max_index):
        entry = {"index": index, "available": False, "width": None, "height": None, "thumbnail_b64": None}
        cap = open_camera(index)
        try:
            if cap.isOpened():
                ok, frame = cap.read()
                if ok:
                    entry["available"] = True
                    entry["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    entry["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    thumb = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
                    ok_encode, buf = cv2.imencode(".jpg", thumb)
                    if ok_encode:
                        entry["thumbnail_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
        finally:
            cap.release()
        results.append(entry)
    return results
