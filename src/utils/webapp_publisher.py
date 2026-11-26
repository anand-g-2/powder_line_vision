"""
src/utils/webapp_publisher.py

Publishes annotated frames and decision events from a running station
pipeline to a local webapp demo instance (webapp/app.py) over plain
HTTP, so the browser can display "whatever run.py is currently
processing" without needing to drive the run itself (upload a file,
click Run) -- the CLI owns the frame source (--video or --camera), the
webapp is purely a passive viewer. Same __call__(frame, event) shape as
the annotated-output sinks, so it plugs into either station's
run(..., on_frame=sink) unchanged.

This module is the shared base only. Each station's own part lives in
its own module and is imported only by that station's runner:
  - src/utils/weighing_publisher.py -- WeighingWebappPublisher, Station 1
    (WeighingStationPipeline, card "station1")
  - src/utils/pour_sequence_publisher.py -- PourSequenceWebappPublisher,
    Station 2 (PourSequenceStationPipeline, card "station2")
They differ only in which annotator draws the frame, how an event becomes
the JSON body webapp/app.py's ingest/event endpoint expects for that
station, and when that station's work is "done" for this cycle
(_should_trigger_next, below). The two stations run as separate
processes, each with its own publisher, so both Live Monitoring cards
can stream at the same time.

WHY THREE MODULES, NOT ONE: Station 1 reads the scale with PaddleOCR on
the GPU, Station 2 detects plates with PyTorch (ultralytics), and the
GPU builds of the two CANNOT be loaded into the same process, in either
order (paddle: 'generic_type ... already registered'; torch: WinError
127). Importing a module runs all of its imports, so a single module
holding both stations' publishers dragged torch into every Station 1
process and crashed it at start-up. Keep this module free of any
station-specific import -- tests/unit/test_process_isolation.py fails if
either runner ends up loading the other station's framework.

Talking back: every frame POST carries the station's current state as
an `X-Station-Status` JSON header (_frame_status, per station -- e.g.
Station 2's latched NC), which the webapp shows in the browser. The
webapp's reply to a frame POST may carry operator commands
({"commands": [...]}, e.g. Station 2's "reset cycle" from its NC
popup), each handed to _handle_command on the send thread. Riding on
the frame POST that already happens several times a second means no
extra connection and no polling.

Uses only the standard library (urllib) -- no new dependency for what's
a thin, best-effort POST per frame/event. A failed POST (webapp not
running, network hiccup) is logged as a warning and never raises --
publishing to the demo UI must never be able to interrupt the actual
weighing decision loop, same principle as the DB write in
weighing_station.py's _log_event.

Station handoff: a full production cycle is "weigh a batch, then pour
it, then weigh the next batch" -- the two stations never need to run
at the same time, so each one's publisher ends its OWN run and starts
the OTHER station the moment its own work for this cycle is done,
instead of both sitting there processing frames indefinitely:
  - Station 1: the batch's last PASS (`event.batch_complete`) --
    the 2+2 (or however `targets` is configured) readings are in.
  - Station 2: the cycle's pour order is confirmed correct
    (`event.decision == Decision.PASS`) -- the moment the second
    colour lands right behind the first, not the later press stroke
    (an extra pour before the press can still flip this to FAIL, per
    mould_cycle_gate.py, but by then this process has already exited).
Starting the other station reuses the exact same webapp route the
Live Monitoring page's own Start button calls
(POST /api/<station>/process/start, webapp/station_runner.py) -- so
the same preflight checks apply (camera assigned, calibration saved,
config loads).

`continuous=True` (plumbed from each runner's `--continuous` flag, and
from the webapp's own Start button) disables all of the above for that
run: `_should_trigger_next` is never even consulted, so this station
neither stops nor tries to start the other one -- it just keeps
processing frames for as long as its own source lasts. This is for
testing one station on its own camera, where the other station's
process starting (and succeeding, if that camera happens to also be
assigned and calibrated) would otherwise end this run after a single
PASS/batch_complete, well before the operator is done watching it.
Default is False (handoff enabled), unchanged from before this existed.

THIS STATION ONLY STOPS ITSELF IF THAT START ACTUALLY SUCCEEDED.
Deliberately not "stop regardless, log a warning if the handoff
failed" -- if only one camera is connected right now (station A under
standalone test, station B not configured or not running at all),
nothing would ever be running to trigger station A back to life once
it went idle, leaving it dead until an operator manually pressed
Start. Instead, a failed handoff just means this call is a no-op:
`stop_requested` stays False, this station keeps processing frames
exactly as if the trigger attempt never happened, and the NEXT
batch_complete/PASS tries again. The moment the other station actually
becomes available, that retry succeeds and the real handoff begins --
this is what makes the ping-pong self-starting rather than needing an
operator to kick it off by hand for every cycle, in both directions.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np
import structlog


log = structlog.get_logger(__name__)

# The only two stations there are -- see webapp/constants.py's STATIONS
# (not imported here: src/ doesn't depend on webapp/).
_OTHER_STATION = {"station1": "station2", "station2": "station1"}

_TIMEOUT_SECONDS = 2.0
_JPEG_QUALITY = 80
# The published stream is a human preview in a browser card, not an
# input to any decision -- annotation/OCR/calibration all still run on
# the full-resolution frame first. Downscaling just the JPEG sent over
# the wire cuts encode time roughly 4x and payload size roughly 5x on a
# 1920x1080 source (measured: ~42ms/1.4MB -> ~9ms/250KB), which matters
# since this runs once per processed frame.
_PREVIEW_MAX_WIDTH = 960


def _prefer_ipv4_loopback(url: str) -> str:
    """Rewrites a "localhost" host to "127.0.0.1". On Windows, "localhost"
    resolves to ::1 (IPv6) before 127.0.0.1, and since webapp/app.py's
    Flask dev server only binds IPv4 (host="0.0.0.0"), every single
    connection attempt first has to time out on the unreachable IPv6
    address before falling back -- observed here adding a rock-steady
    ~2 SECONDS to every single POST (i.e. every frame), turning an
    otherwise ~20ms round trip into the dominant cost of the whole
    pipeline. Going straight to the IPv4 address skips that entirely.
    A no-op for any other host (a real hostname, or already an IP)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.hostname == "localhost":
        netloc = "127.0.0.1" + (f":{parsed.port}" if parsed.port else "")
        parsed = parsed._replace(netloc=netloc)
        return urllib.parse.urlunsplit(parsed)
    return url


class BaseWebappPublisher:
    """Frame streaming + HTTP plumbing shared by both stations'
    publishers. Subclasses set `self.annotator` (anything with
    annotate(frame, pipeline, event)) and implement _event_document.

    By default the slow part of publishing -- downscale, JPEG encode and
    the HTTP POST, ~40 ms per frame measured on a 1080p source -- runs on
    a background thread, so the decision loop never waits on the
    webapp. Only the overlay is drawn on the caller's thread, since it
    reads the pipeline's live state for exactly this frame. If the
    webapp can't keep up, frames waiting to be sent are replaced by
    newer ones (the preview stays current rather than falling behind);
    decision events are never dropped, and are always sent before the
    frame that accompanied them."""

    def __init__(
        self,
        pipeline,
        annotator,
        webapp_url: str,
        station: str,
        background: bool = True,
        continuous: bool = False,
    ) -> None:
        """
        Args:
            pipeline: Read for its live state while annotating -- this
                class only observes it, never drives it.
            annotator: Draws the overlay (the same annotator as that
                station's --show/--annotated-output).
            webapp_url: Base URL of a running `python -m webapp.app`
                instance, e.g. "http://127.0.0.1:5000" (a "localhost"
                host is rewritten to 127.0.0.1 automatically -- see
                _prefer_ipv4_loopback).
            station: Which station card this publishes to -- must
                match one of webapp/app.py's STATIONS.
            background: Send on a background thread (default). False
                sends synchronously inside __call__ -- for tests.
            continuous: Disables the station handoff entirely -- see
                module docstring's "Station handoff" section. Default
                False keeps today's behavior (hand off, then stop).
        """
        self.pipeline = pipeline
        self.annotator = annotator
        self.base_url = _prefer_ipv4_loopback(webapp_url.rstrip("/"))
        self.station = station
        self._station_auth_token = os.environ.get("POWDER_AUTH_STATION_TOKEN")
        self._continuous = continuous
        # No local preview window here -- always False, so
        # run_weighing_station.run()'s getattr(on_frame,
        # "stop_requested", False) check stays a harmless no-op.
        self.stop_requested = False

        self._cond = threading.Condition()
        self._pending_frame: np.ndarray | None = None
        self._pending_events: list = []
        self._closing = False
        self._worker: threading.Thread | None = None
        if background:
            self._worker = threading.Thread(
                target=self._send_loop, name=f"{station}-publisher", daemon=True
            )
            self._worker.start()

    def __call__(self, frame: np.ndarray, event) -> None:
        annotated = self.annotator.annotate(frame, self.pipeline, event)
        # Read on the caller's thread, alongside the overlay, so the status
        # always describes exactly the frame it travels with.
        status = self._frame_status()
        if self._worker is None:
            if event is not None:
                self._post_event(event)
            self._post_frame(annotated, status)
        else:
            with self._cond:
                self._pending_frame = (
                    annotated,
                    status,
                )  # replaces any frame not yet sent
                if event is not None:
                    self._pending_events.append(event)
                self._cond.notify()

        # Checked after queueing/sending above, not instead of it -- the
        # triggering event itself (batch_complete, or the pour-order
        # PASS) still gets published normally, same as any other event.
        # Synchronous (not deferred to the background send thread) so
        # `stop_requested` is set in time for THIS SAME frame's run()
        # loop iteration to see it and break. Skipped entirely in
        # continuous mode -- see __init__'s `continuous` and the module
        # docstring's "Station handoff" section.
        if (
            not self._continuous
            and event is not None
            and not self.stop_requested
            and self._should_trigger_next(event)
        ):
            self.stop_requested = self._trigger_next_station()

    def _should_trigger_next(self, event) -> bool:
        """Whether `event` means this station's work for the current
        cycle is done -- see module docstring for what that is per
        station."""
        raise NotImplementedError

    def _trigger_next_station(self) -> bool:
        """Asks the webapp to start the OTHER station -- the exact same
        route the Live Monitoring page's own Start button calls, so the
        same preflight checks apply there (camera assigned, calibration
        saved, config loads). Returns whether that actually succeeded;
        see module docstring for why the caller must only stop itself
        when this is True."""
        other = _OTHER_STATION[self.station]
        log.info(
            "webapp_publisher.triggering_next_station",
            this_station=self.station,
            next_station=other,
        )
        started = self._post(
            f"/api/{other}/process/start", b"", content_type="application/octet-stream"
        )
        if not started:
            log.warning(
                "webapp_publisher.trigger_failed_continuing",
                this_station=self.station,
                next_station=other,
            )
        return started

    def _send_loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(
                    lambda: (
                        self._pending_frame is not None
                        or self._pending_events
                        or self._closing
                    )
                )
                frame, self._pending_frame = self._pending_frame, None
                events, self._pending_events = self._pending_events, []
                if frame is None and not events and self._closing:
                    return
            for event in events:
                self._post_event(event)
            if frame is not None:
                self._post_frame(*frame)

    def _event_document(self, event) -> dict:
        raise NotImplementedError

    def _frame_status(self) -> dict:
        """The station's live state, sent with every frame. Empty (no
        header sent) unless a station overrides it."""
        return {}

    def _handle_command(self, command: dict) -> None:
        """One operator command from the webapp. Runs on the send
        thread, so it must only hand the request to the pipeline (which
        applies it on its own thread), never act on it directly."""
        log.warning(
            "webapp_publisher.unknown_command", station=self.station, command=command
        )

    def _handle_frame_response(self, body: bytes) -> None:
        if not body:
            return  # 204 -- nothing pending
        try:
            commands = json.loads(body).get("commands", [])
        except (ValueError, AttributeError):
            log.warning("webapp_publisher.bad_frame_response", station=self.station)
            return
        for command in commands:
            self._handle_command(command)

    def _post_event(self, event) -> None:
        self._post(
            f"/api/{self.station}/ingest/event",
            json.dumps(self._event_document(event)).encode("utf-8"),
            "application/json",
        )

    def _post_frame(self, annotated: np.ndarray, status: dict | None = None) -> None:
        h, w = annotated.shape[:2]
        if w > _PREVIEW_MAX_WIDTH:
            scale = _PREVIEW_MAX_WIDTH / w
            annotated = cv2.resize(
                annotated,
                (_PREVIEW_MAX_WIDTH, round(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(
            ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY]
        )
        if not ok:
            log.warning("webapp_publisher.jpeg_encode_failed")
            return
        self._post(
            f"/api/{self.station}/ingest/frame",
            buf.tobytes(),
            content_type="image/jpeg",
            headers={"X-Station-Status": json.dumps(status)} if status else None,
            on_response=self._handle_frame_response,
        )

    def close(self) -> None:
        """Sends whatever is still queued (every pending event, plus the
        last frame), then signals a clean end of run so the webapp drops
        this station out of "live" immediately, rather than waiting for
        its idle-timeout. Best-effort, same as every other POST here."""
        if self._worker is not None:
            with self._cond:
                self._closing = True
                self._cond.notify()
            self._worker.join(timeout=10.0)
        self._post(
            f"/api/{self.station}/ingest/end",
            b"",
            content_type="application/octet-stream",
        )

    def _post(
        self,
        path: str,
        body: bytes,
        content_type: str,
        headers: dict | None = None,
        on_response=None,
    ) -> bool:
        """Returns whether the POST succeeded. Every call site except
        _trigger_next_station ignores this -- a dropped frame/event
        post is nothing to react to; the trigger is the one case where
        the caller needs to know. `on_response`, if given, is called
        with the response body on success."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", self._station_auth_token or ""):
            log.warning("webapp_publisher.missing_station_auth_configuration")
            return False
        request_headers = {
            "Content-Type": content_type,
            **{
                key: value
                for key, value in (headers or {}).items()
                if key.lower() != "authorization"
            },
        }
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            method="POST",
            headers=request_headers,
        )
        # urllib copies regular headers to redirects; keep credentials on the
        # original request only so another host cannot receive the station token.
        request.add_unredirected_header(
            "Authorization", f"Bearer {self._station_auth_token}"
        )
        try:
            with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
                response_body = response.read()
            if on_response is not None:
                on_response(response_body)
            return True
        except (urllib.error.URLError, OSError) as exc:
            log.warning("webapp_publisher.post_failed", path=path, error=str(exc))
            return False
