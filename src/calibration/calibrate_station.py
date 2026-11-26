"""
src/calibration/calibrate_station.py

One-time interactive calibration: an operator drags two rectangles over
a reference frame — the weighing region, then the display region —
using OpenCV's ROI selector, and both get saved to a calibration file
that the pipeline loads on every subsequent run.

Run directly against a camera, a reference image, or a frame pulled
from a recorded video (handy for calibrating against the same footage
that will be used for testing, see src/pipeline/frame_sources.py):
    python -m src.calibration.calibrate_station --camera 0 --out calibration.json
    python -m src.calibration.calibrate_station --image frame.jpg --out calibration.json
    python -m src.calibration.calibrate_station --video sample.mp4 --frame-index 0 --out calibration.json

Add --rotation-degrees if the camera is currently mounted at a slight
tilt (TEMPORARY -- see station_calibration.rotate_frame): the reference
frame is straightened before either region is marked, so the saved
regions match what run_weighing_station.py will see at runtime.
    python -m src.calibration.calibrate_station --video sample.mp4 --rotation-degrees 2.5 --out calibration.json
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import structlog

from src.calibration.camera_devices import open_camera
from src.calibration.station_calibration import Region, StationCalibration, rotate_frame

log = structlog.get_logger(__name__)

_MAX_WINDOW_FRACTION = 0.85

def _fit_to_screen(frame: np.ndarray, max_fraction: float = _MAX_WINDOW_FRACTION) -> tuple[np.ndarray, float]:
    """Return (display_frame, scale) where display_frame fits on the screen.
    `scale` maps display coords back to original coords via: orig = disp / scale.
    If the frame already fits, returns it unchanged with scale == 1.0."""
    screen_w, screen_h = _screen_size()
    max_w = int(screen_w * max_fraction)
    max_h = int(screen_h * max_fraction)

    h, w = frame.shape[:2]
    if w <= max_w and h <= max_h:
        return frame, 1.0

    scale = min(max_w / w, max_h / h)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    # INTER_AREA is best for downscaling; keeps edges crisp for ROI picking.
    display = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
    return display, scale


def _screen_size() -> tuple[int, int]:
    """Best-effort screen size. Tries Qt/Tk via a tiny hidden window,
    falls back to a sane default if the GUI backend can't report it."""
    # Try Tk (usually available since OpenCV's highgui often uses Qt or GTK,
    # but tkinter is a reliable cross-platform fallback).
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return w, h
    except Exception:
        pass

    # Try Qt if OpenCV was built with it.
    try:
        from PyQt5.QtWidgets import QApplication  # type: ignore
        app = QApplication.instance() or QApplication([])
        screen = app.primaryScreen().availableGeometry()
        return screen.width(), screen.height()
    except Exception:
        pass

    # Last resort: assume a common laptop resolution so we at least fit *something*.
    return 1366, 768


def select_region(frame: np.ndarray, window_name: str) -> Region:
    """Interactive ROI selector that fits the frame to the screen.

    The operator drags on a scaled preview; the returned (x, y, w, h) are
    always in the ORIGINAL frame's coordinate space, so calibration files
    stay resolution-independent of the display."""
    display, scale = _fit_to_screen(frame)

    # Make the window resizable and non-fullscreen so the operator can move it.
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, display.shape[1], display.shape[0])

    x, y, w, h = cv2.selectROI(window_name, display, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_name)

    if scale != 1.0 and w > 0 and h > 0:
        # Map display coords -> original coords, then clamp to frame bounds.
        fx = x / scale
        fy = y / scale
        fw = w / scale
        fh = h / scale

        fh_img, fw_img = frame.shape[:2]
        x0 = int(round(max(0, min(fx, fw_img - 1))))
        y0 = int(round(max(0, min(fy, fh_img - 1))))
        x1 = int(round(max(0, min(fx + fw, fw_img))))
        y1 = int(round(max(0, min(fy + fh, fh_img))))
        return (x0, y0, x1 - x0, y1 - y0)

    return (int(x), int(y), int(w), int(h))


def calibrate_station(frame: np.ndarray, rotation_degrees: float = 0.0) -> StationCalibration:
    """Runs the two-region interactive calibration flow against a single
    reference frame and returns the resulting StationCalibration.

    TEMPORARY: if `rotation_degrees` is non-zero, the frame is rotated
    (see station_calibration.rotate_frame) BEFORE the operator marks
    either region, so the saved regions -- and the preview the operator
    is actually looking at -- already account for the camera's current
    physical tilt. Remove this parameter once the camera is re-mounted
    level (see rotate_frame's docstring for the other call sites)."""
    frame = rotate_frame(frame, rotation_degrees)

    log.info("calibration.select_weighing_region")
    weighing_region = select_region(frame, "Select WEIGHING region - Enter to confirm, Esc to cancel")

    log.info("calibration.select_display_region")
    display_region = select_region(frame, "Select DISPLAY region - Enter to confirm, Esc to cancel")

    calibration = StationCalibration(
        weighing_region=weighing_region, display_region=display_region, rotation_degrees=rotation_degrees
    )
    log.info(
        "calibration.complete",
        weighing_region=weighing_region,
        display_region=display_region,
        rotation_degrees=rotation_degrees,
    )
    return calibration


def _capture_reference_frame(
    camera_index: int | None,
    image_path: str | None,
    video_path: str | None,
    frame_index: int = 0,
) -> np.ndarray:
    if image_path is not None:
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Could not read image at {image_path}")
        return frame

    if video_path is not None:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise FileNotFoundError(f"Could not open video at {video_path}")
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            raise RuntimeError(f"Could not read frame {frame_index} from video at {video_path}")
        return frame

    cap = open_camera(camera_index)
    try:
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok:
        raise RuntimeError(f"Could not read a frame from camera index {camera_index}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Station 1's weighing and display regions.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--camera", type=int, help="Camera index to grab a reference frame from.")
    source.add_argument("--image", type=str, help="Path to a reference image instead of a live camera.")
    source.add_argument("--video", type=str, help="Path to a recorded video to grab a reference frame from.")
    parser.add_argument("--frame-index", type=int, default=0, help="Frame number to grab when using --video.")
    parser.add_argument("--out", type=str, required=True, help="Path to write the calibration JSON to.")
    parser.add_argument(
        "--rotation-degrees",
        type=float,
        default=0.0,
        help=(
            "TEMPORARY: rotate the reference frame this many degrees (cv2 convention: positive = "
            "counter-clockwise) before marking regions, to compensate for the camera's current physical "
            "tilt. Watch the region-selection preview -- if the display still looks tilted, Esc and "
            "re-run with an adjusted value. Remove once the camera is re-mounted level."
        ),
    )
    args = parser.parse_args()

    frame = _capture_reference_frame(args.camera, args.image, args.video, args.frame_index)
    calibration = calibrate_station(frame, rotation_degrees=args.rotation_degrees)
    calibration.save(args.out)
    log.info("calibration.saved", path=args.out)


if __name__ == "__main__":
    main()
