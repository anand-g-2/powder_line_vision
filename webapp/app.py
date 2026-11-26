"""
webapp/app.py

Minimal local demo UI for Station 1 (Weighing) and Station 2 (Pour
Sequence): a viewer + analytics dashboard. It never runs either
pipeline inside its own process -- `src/pipeline/run_weighing_station.py`
(and its Station 2 equivalent) own the frame source (--video or
--camera) and always run as their own process, either started by hand
from a terminal or by the Live Monitoring page's Start button, which
launches the same command on the station's assigned camera
(webapp/station_runner.py). When run
with --webapp-url pointing at this app, that process PUSHES its
already-annotated frames and decision events here over plain HTTP
(src/utils/webapp_publisher.py); this app just relays the latest frame
to any connected browser (MJPEG) and records events for the Overview/
Analytics pages. Multiple ways to run either station therefore all
look the same to this app -- a recorded video today, a live camera
later -- since it never has an opinion about the source.

Streaming to the browser is plain MJPEG (multipart/x-mixed-replace)
over a long-lived GET response, same as before: the browser's <img>
tag renders each JPEG chunk as it arrives natively, no video codec/
container involved.

A station is considered "live" while frames have arrived within
`LIVE_TIMEOUT_SECONDS`, or until the publishing process explicitly
signals it's done (POST .../ingest/end) -- whichever comes first. This
app never imports torch/paddleocr's heavier pipeline modules -- that's
entirely the publishing process's concern -- so it stays a thin,
fast-starting relay.

Talking back to a station: each frame POST carries the station's state
in an `X-Station-Status` JSON header (e.g. Station 2's latched NC),
kept here and returned by live-status for the browser. Operator
commands (Station 2's "Reset cycle" from the NC popup) are queued here
and handed to the station in the reply to its next frame POST -- see
src/utils/webapp_publisher.py.

CAVEAT: the Calibration tab (webapp/calibration_routes.py) is the one
exception to the "this app never touches a live camera" rule above -- it
opens and owns a cv2.VideoCapture directly (via webapp/camera_session.py)
so an operator can tune exposure/gain/white-balance live and draw
calibration regions on a canvas, instead of the old blocking cv2.selectROI
CLI tool. See that module's docstring for why this is a different
ownership model from the ingest/relay pattern above.

Run from the repo root:
    python -m webapp.app
Then open http://localhost:5000
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import date, datetime

from flask import Flask, Response, jsonify, render_template, request

from webapp import autostart, station_runner, store, system_metrics
from webapp.auth import init_auth
from webapp.calibration_routes import calibration_bp
from webapp.constants import DISABLED_STATIONS, STATIONS

LIVE_TIMEOUT_SECONDS = 3.0
WATCH_POLL_SECONDS = 0.05

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = (
    32 * 1024 * 1024
)  # 32 MB, generous for one annotated JPEG frame
app.config["TEMPLATES_AUTO_RELOAD"] = True
init_auth(app)
app.register_blueprint(calibration_bp, url_prefix="/api/calibration")

store.init_db()

_live_lock = threading.Lock()
_live: dict[str, dict] = {
    station: {
        "frame": None,
        "seq": 0,
        "updated": 0.0,
        "run_id": None,
        "status": {},
        "commands": [],
    }
    for station in STATIONS
}


def _touch_run(station: str) -> str:
    """Called on every ingested frame/event. Starts a fresh run_id if
    this station was idle (no frame in the last LIVE_TIMEOUT_SECONDS,
    or explicitly ended) -- otherwise keeps the current one, so events
    from one continuous run group together."""
    with _live_lock:
        live = _live[station]
        now = time.monotonic()
        if live["run_id"] is None or now - live["updated"] > LIVE_TIMEOUT_SECONDS:
            live["run_id"] = uuid.uuid4().hex
        live["updated"] = now
        return live["run_id"]


def _is_live(station: str) -> bool:
    with _live_lock:
        live = _live[station]
        return (
            live["run_id"] is not None
            and time.monotonic() - live["updated"] <= LIVE_TIMEOUT_SECONDS
        )


def _station2_fps() -> tuple[float | None, float | None] | None:
    """(fps, min_fps) from Station 2's latest X-Station-Status, or None
    while it isn't live -- see webapp/system_metrics.py."""
    if not _is_live("station2"):
        return None
    with _live_lock:
        status = _live["station2"]["status"]
        return status.get("fps"), status.get("min_fps")


_system_metrics = system_metrics.SystemMetrics(
    fps_source=_station2_fps,
    pid_source=lambda: station_runner.runner.status("station2").get("pid"),
)
_system_metrics.start()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/<station>/ingest/frame", methods=["POST"])
def ingest_frame(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404

    jpeg_bytes = request.get_data()
    if not jpeg_bytes:
        return jsonify(error="empty frame body"), 400

    try:
        status = json.loads(request.headers.get("X-Station-Status") or "{}")
    except ValueError:
        status = {}

    _touch_run(station)
    with _live_lock:
        live = _live[station]
        live["frame"] = jpeg_bytes
        live["seq"] += 1
        live["status"] = status if isinstance(status, dict) else {}
        commands, live["commands"] = live["commands"], []

    if commands:
        return jsonify(commands=commands)
    return "", 204


@app.route("/api/<station>/ingest/event", methods=["POST"])
def ingest_event(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404

    body = request.get_json(silent=True)
    if not body:
        return jsonify(error="expected a JSON body"), 400

    run_id = _touch_run(station)
    timestamp = (
        datetime.fromisoformat(body["timestamp"])
        if body.get("timestamp")
        else datetime.now()
    )

    if station == "station1":
        store.record_weighing_event(
            run_id=run_id,
            decision=body["decision"],
            detected_weight=body.get("detected_weight"),
            target_weight=body.get("target_weight"),
            batch_complete=bool(body.get("batch_complete", False)),
            timestamp=timestamp,
        )
    else:
        store.record_pour_event(
            run_id=run_id,
            decision=body["decision"],
            first_pour_class=body.get("first_pour_class"),
            second_pour_class=body.get("second_pour_class"),
            reason=body.get("reason"),
            timestamp=timestamp,
        )

    return "", 204


@app.route("/api/<station>/ingest/end", methods=["POST"])
def ingest_end(station):
    """The publishing process calls this when it exits (video finished,
    camera stopped, Ctrl+C) so the UI drops out of "live" immediately
    instead of waiting for LIVE_TIMEOUT_SECONDS to elapse. Best-effort:
    if this never arrives (process killed), the timeout covers it."""
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404

    with _live_lock:
        _live[station]["run_id"] = None
        _live[station]["updated"] = 0.0
        _live[station]["status"] = {}
        _live[station]["commands"] = []

    return "", 204


@app.route("/api/<station>/cycle/reset", methods=["POST"])
def reset_cycle(station):
    """The operator's "Reset cycle" answer to the NC popup. `cycle` is
    the cycle number the popup was shown for -- the station ignores the
    request if that cycle has already moved on."""
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404
    cycle = (request.get_json(silent=True) or {}).get("cycle")
    if not isinstance(cycle, int) or isinstance(cycle, bool):
        return jsonify(error="expected a JSON body with an integer 'cycle'"), 400
    if not _is_live(station):
        return jsonify(error="station is not running"), 409

    with _live_lock:
        _live[station]["commands"].append({"type": "reset_cycle", "cycle": cycle})

    return jsonify(queued=True), 202


def _own_url() -> str:
    """Where a station started from here should publish back to: this
    same server, over IPv4 loopback (see webapp_publisher's
    _prefer_ipv4_loopback for why not "localhost")."""
    return f"http://127.0.0.1:{request.environ.get('SERVER_PORT', '5000')}"


@app.route("/api/<station>/process/start", methods=["POST"])
def start_station(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404
    if station in DISABLED_STATIONS:
        return jsonify(error=f"{station_runner.SPECS[station].label} is disabled."), 400
    # {"continuous": true} -- the Live Monitoring page's "test this
    # station alone" checkbox; see station_runner.start's own docstring.
    # Not present (or not JSON) for a plain start, including the
    # station-handoff's own call to this same route.
    body = request.get_json(silent=True) or {}
    continuous = bool(body.get("continuous", False))
    # {"video": "<clip name>"} -- run on a clip from data/test_videos/
    # instead of the camera (station_runner.list_videos).
    video = body.get("video") or None
    if video is not None and not isinstance(video, str):
        return jsonify(error="'video' must be a clip name"), 400
    try:
        return jsonify(
            station_runner.runner.start(
                station, _own_url(), continuous=continuous, video=video
            )
        )
    except station_runner.StartError as exc:
        return jsonify(error=str(exc)), 400


@app.route("/api/<station>/videos")
def station_videos(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404
    return jsonify(videos=station_runner.runner.list_videos(station))


@app.route("/api/<station>/process/stop", methods=["POST"])
def stop_station(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404
    return jsonify(station_runner.runner.stop(station))


@app.route("/api/<station>/process/status")
def station_process_status(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404
    return jsonify(station_runner.runner.status(station))


@app.route("/api/<station>/live-status")
def live_status(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404

    live = _is_live(station)
    with _live_lock:
        status = dict(_live[station]["status"]) if live else {}
    return jsonify(live=live, status=status)


@app.route("/api/<station>/watch")
def watch(station):
    if station not in STATIONS:
        return jsonify(error="unknown station"), 404

    def generate():
        last_seq = -1
        while True:
            with _live_lock:
                live = _live[station]
                frame, seq = live["frame"], live["seq"]
            if frame is not None and seq != last_seq:
                last_seq = seq
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(WATCH_POLL_SECONDS)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/overview")
def overview():
    return jsonify(store.overview_stats(date.today()))


@app.route("/api/system/metrics")
def system_metrics_status():
    return jsonify(_system_metrics.snapshot())


def _parse_date(value: str | None, param: str) -> date:
    if not value:
        raise ValueError(f"missing required query param '{param}'")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"'{param}' must be an ISO date (YYYY-MM-DD), got {value!r}"
        ) from None


@app.route("/api/analytics")
def analytics():
    range_ = request.args.get("range", "day")
    if range_ not in ("day", "week", "month", "custom"):
        return jsonify(
            error=f"unknown range {range_!r} -- expected day, week, month, or custom"
        ), 400

    try:
        if range_ == "custom":
            from_date = _parse_date(request.args.get("from"), "from")
            to_date = _parse_date(request.args.get("to"), "to")
            result = store.analytics(range_, from_date=from_date, to_date=to_date)
        else:
            ref_date = (
                _parse_date(request.args.get("date"), "date")
                if request.args.get("date")
                else date.today()
            )
            mode = request.args.get("mode", "daily")
            if mode not in ("daily", "hourly_avg"):
                return jsonify(
                    error=f"unknown mode {mode!r} -- expected daily or hourly_avg"
                ), 400
            result = store.analytics(range_, ref_date=ref_date, mode=mode)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    return jsonify(result)


PORT = 5000

if __name__ == "__main__":
    # Starts stations whose config has `autostart: true` -- see
    # webapp/autostart.py. Same loopback URL as _own_url.
    autostart.Autostart(
        [s for s in STATIONS if s not in DISABLED_STATIONS],
        webapp_url=f"http://127.0.0.1:{PORT}",
        is_live=_is_live,
    ).start()
    app.run(host="0.0.0.0", port=PORT, threaded=True, debug=False)
