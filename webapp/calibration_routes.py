"""
webapp/calibration_routes.py

Backend for the webapp's Calibration tab: probing/assigning which OS
camera index belongs to which station, a live MJPEG preview (see
webapp/camera_session.py for how the underlying capture is owned/
locked), and saving the marked region(s) using the exact same
StationCalibration/PourZoneCalibration dataclasses the CLI tools
(src/calibration/calibrate_station.py, calibrate_pour_zone.py) already
use -- so calibration.json/pour_zone.json stay interchangeable with
whichever tool last wrote them.

Camera controls: Camera 2 (Station 2) gets image sliders -- brightness,
contrast, gain, gamma, sharpness, backlight compensation
(camera_settings.IMAGE_CONTROLS) -- applied live to the preview and
saved to camera_settings.json, which every later open of that camera
re-applies (webapp/camera_session.py's open_session,
src/pipeline/frame_sources.py). Camera 1 has none for now: an earlier
exposure/gain/white-balance slider UI was pulled back out after the
camera it was tested on rejected every CAP_PROP .set() through OpenCV,
whereas Station 2's camera was verified to accept all of these.
IMAGE_CONTROL_STATIONS is the switch if Camera 1 is ever revisited.

This blueprint is the only place in the webapp that touches cv2 directly
(aside from webapp/camera_session.py it delegates to) -- see the caveat
added to app.py's module docstring.
"""
from __future__ import annotations


from dataclasses import replace

import cv2
from flask import Blueprint, Response, jsonify, request

from src.calibration.camera_devices import CameraDeviceMap, DEFAULT_DEVICE_MAP_PATH, probe_available_cameras
from src.calibration.camera_settings import IMAGE_CONTROLS, CameraSettings
from src.calibration.camera_settings import load_for as load_camera_settings
from src.calibration.camera_settings import save_for as save_camera_settings
from src.calibration.pour_zone_calibration import DEFAULT_POUR_ZONE_PATH, PourZoneCalibration
from src.calibration.station_calibration import DEFAULT_CALIBRATION_PATH, StationCalibration
from webapp import camera_session, station_settings
from webapp.constants import STATIONS

calibration_bp = Blueprint("calibration", __name__)

# Stations whose camera gets the image-control sliders -- see module
# docstring.
IMAGE_CONTROL_STATIONS = ("station2",)

def _station_or_404(station: str):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404
    return None


def _resolve_camera_index(station: str) -> tuple[int | None, tuple | None]:
    """Returns (camera_index, None) or (None, error_response)."""
    device_map = CameraDeviceMap.load(DEFAULT_DEVICE_MAP_PATH)
    camera_index = getattr(device_map, station)
    if camera_index is None:
        return None, (jsonify(error=f"no camera assigned to {station} yet -- use /cameras + /device-map first"), 400)
    return camera_index, None


@calibration_bp.route("/cameras")
def list_cameras():
    return jsonify(cameras=probe_available_cameras())


@calibration_bp.route("/device-map", methods=["GET"])
def get_device_map():
    return jsonify(CameraDeviceMap.load(DEFAULT_DEVICE_MAP_PATH).to_dict())


@calibration_bp.route("/device-map", methods=["POST"])
def set_device_map():
    body = request.get_json(silent=True) or {}
    station = body.get("station")
    camera_index = body.get("camera_index")
    if station not in STATIONS:
        return jsonify(error="unknown station"), 400
    if not isinstance(camera_index, int):
        return jsonify(error="camera_index must be an integer"), 400

    current = CameraDeviceMap.load(DEFAULT_DEVICE_MAP_PATH)
    updated = {**current.to_dict(), station: camera_index}
    try:
        new_map = CameraDeviceMap.from_dict(updated)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    new_map.save(DEFAULT_DEVICE_MAP_PATH)
    return jsonify(new_map.to_dict())


@calibration_bp.route("/<station>/session/open", methods=["POST"])
def open_session(station):
    if (err := _station_or_404(station)) is not None:
        return err
    camera_index, err = _resolve_camera_index(station)
    if err is not None:
        return err

    try:
        info = camera_session.open_session(camera_index, station)
    except camera_session.CameraBusyError as exc:
        return jsonify(error=str(exc)), 409
    except RuntimeError as exc:
        return jsonify(error=str(exc)), 500

    return jsonify(camera_index=camera_index, **info)


@calibration_bp.route("/<station>/session/close", methods=["POST"])
def close_session(station):
    if (err := _station_or_404(station)) is not None:
        return err
    camera_index, err = _resolve_camera_index(station)
    if err is not None:
        return "", 204  # nothing was ever opened for an unmapped station
    camera_session.close_session(camera_index, station)
    return "", 204


@calibration_bp.route("/<station>/preview")
def preview(station):
    if (err := _station_or_404(station)) is not None:
        return err
    camera_index, err = _resolve_camera_index(station)
    if err is not None:
        return err

    def generate():
        try:
            while True:
                frame = camera_session.read_frame(camera_index)
                if frame is None:
                    break
                ok, buf = cv2.imencode(".jpg", frame)
                if not ok:
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
        except GeneratorExit:
            # Browser navigated away / closed the tab -- release so a
            # real pipeline run against this same index isn't blocked.
            camera_session.close_session(camera_index, station)
            raise

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@calibration_bp.route("/<station>/capture", methods=["POST"])
def capture(station):
    if (err := _station_or_404(station)) is not None:
        return err
    camera_index, err = _resolve_camera_index(station)
    if err is not None:
        return err

    frame = camera_session.read_frame(camera_index)
    if frame is None:
        return jsonify(error="no open session / camera read failed -- open a session first"), 409

    # Raw frame: rotation is applied in the browser (calibration.js
    # drawFrame), so the slider stays live after capture.
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        return jsonify(error="failed to encode frame"), 500
    return Response(buf.tobytes(), mimetype="image/jpeg")


@calibration_bp.route("/<station>/regions")
def get_regions(station):
    if (err := _station_or_404(station)) is not None:
        return err
    if station == "station1":
        if not DEFAULT_CALIBRATION_PATH.exists():
            return jsonify(exists=False)
        return jsonify(exists=True, **StationCalibration.load(DEFAULT_CALIBRATION_PATH).to_dict())
    else:
        if not DEFAULT_POUR_ZONE_PATH.exists():
            return jsonify(exists=False)
        return jsonify(exists=True, **PourZoneCalibration.load(DEFAULT_POUR_ZONE_PATH).to_dict())


@calibration_bp.route("/<station>/save-regions", methods=["POST"])
def save_regions(station):
    if (err := _station_or_404(station)) is not None:
        return err
    body = request.get_json(silent=True) or {}

    try:
        if station == "station1":
            calibration = StationCalibration(
                weighing_region=tuple(body["weighing_region"]),
                display_region=tuple(body["display_region"]),
                rotation_degrees=float(body.get("rotation_degrees", 0.0)),
            )
            calibration.save(DEFAULT_CALIBRATION_PATH)
        else:
            calibration = PourZoneCalibration(
                pour_zone=tuple(body["pour_zone"]),
                rotation_degrees=float(body.get("rotation_degrees", 0.0)),
            )
            calibration.save(DEFAULT_POUR_ZONE_PATH)
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify(error=str(exc)), 400

    return jsonify(calibration.to_dict())


def _camera_controls_station_or_error(station: str):
    """(camera_index, None) for a station with image sliders, else
    (None, error_response). Camera 2 only for now -- see module
    docstring."""
    if (err := _station_or_404(station)) is not None:
        return None, err
    if station not in IMAGE_CONTROL_STATIONS:
        return None, (jsonify(error=f"camera image controls aren't enabled for {station}"), 400)
    return _resolve_camera_index(station)


def _controls_payload(values: dict[str, float]) -> list[dict]:
    return [
        {"name": name, "label": label, "min": lo, "max": hi, "value": values[name]}
        for name, (label, lo, hi) in IMAGE_CONTROLS.items()
    ]


@calibration_bp.route("/<station>/camera-controls", methods=["GET"])
def get_camera_controls(station):
    camera_index, err = _camera_controls_station_or_error(station)
    if err is not None:
        return err
    values = camera_session.get_controls(camera_index, IMAGE_CONTROLS)
    if values is None:
        return jsonify(error="no open session -- open the camera preview first"), 409
    return jsonify(controls=_controls_payload(values), saved=load_camera_settings(camera_index) is not None)


@calibration_bp.route("/<station>/camera-controls", methods=["POST"])
def set_camera_control(station):
    """Applies one slider value live to the preview camera. Not saved --
    see /camera-controls/save."""
    camera_index, err = _camera_controls_station_or_error(station)
    if err is not None:
        return err
    body = request.get_json(silent=True) or {}
    name, value = body.get("name"), body.get("value")
    if name not in IMAGE_CONTROLS:
        return jsonify(error=f"unknown control {name!r}"), 400
    _, lo, hi = IMAGE_CONTROLS[name]
    if not isinstance(value, (int, float)) or not lo <= value <= hi:
        return jsonify(error=f"{name} must be a number in [{lo}, {hi}]"), 400
    readback = camera_session.set_control(camera_index, name, float(value))
    if readback is None:
        return jsonify(error="no open session -- open the camera preview first"), 409
    return jsonify(name=name, value=readback)


@calibration_bp.route("/<station>/camera-controls/save", methods=["POST"])
def save_camera_controls(station):
    """Saves the preview camera's CURRENT image-control values to
    camera_settings.json -- applied on every later open of this camera
    (calibration preview and station runs alike). Any other saved fields
    for this camera (exposure, white balance) are kept as they were."""
    camera_index, err = _camera_controls_station_or_error(station)
    if err is not None:
        return err
    values = camera_session.get_controls(camera_index, IMAGE_CONTROLS)
    if values is None:
        return jsonify(error="no open session -- open the camera preview first"), 409
    current = load_camera_settings(camera_index) or CameraSettings()
    save_camera_settings(camera_index, replace(current, **values))
    return jsonify(controls=_controls_payload(values), saved=True)


@calibration_bp.route("/<station>/camera-controls/revert", methods=["POST"])
def revert_camera_controls(station):
    """Re-applies the last SAVED image-control values to the preview,
    discarding unsaved slider changes."""
    camera_index, err = _camera_controls_station_or_error(station)
    if err is not None:
        return err
    saved = load_camera_settings(camera_index)
    if saved is None:
        return jsonify(error="nothing saved for this camera yet"), 409
    for name in IMAGE_CONTROLS:
        value = getattr(saved, name)
        if value is not None and camera_session.set_control(camera_index, name, value) is None:
            return jsonify(error="no open session -- open the camera preview first"), 409
    values = camera_session.get_controls(camera_index, IMAGE_CONTROLS)
    if values is None:
        return jsonify(error="no open session -- open the camera preview first"), 409
    return jsonify(controls=_controls_payload(values), saved=True)


@calibration_bp.route("/<station>/settings", methods=["GET"])
def get_settings(station):
    """Recipe parameters shown in the Calibration tab's sidebar -- see
    webapp/station_settings.py for what each station exposes."""
    if (err := _station_or_404(station)) is not None:
        return err
    try:
        if station == "station1":
            return jsonify(station_settings.get_station1())
        return jsonify(station_settings.get_station2())
    except (FileNotFoundError, ValueError) as exc:
        return jsonify(error=str(exc)), 500


@calibration_bp.route("/<station>/settings", methods=["POST"])
def save_settings(station):
    if (err := _station_or_404(station)) is not None:
        return err
    body = request.get_json(silent=True) or {}
    try:
        if station == "station1":
            result = station_settings.set_station1(body.get("weights"), body.get("tolerance"))
        else:
            result = station_settings.set_station2(
                body.get("pour_sequence"), body.get("second_pour_timeout_seconds")
            )
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(result)
