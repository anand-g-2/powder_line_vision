"""
webapp/autostart.py

Starts a station's pipeline on its own once the webapp is up (i.e. at
boot, since the webapp is a boot-time service -- deploy/
powder-line-webapp.service), and starts it again if it crashes -- so
after the first-time Calibration, nobody has to press Start each shift.
Switched on per station by `autostart: true` in that station's config
file (config/station2_config.yaml); off by default, so a fresh install
waits for the operator to calibrate first.

It goes through the exact same StationRunner.start the Start button
uses (same preflight checks, always continuous -- with Station 1
disabled there's no station to hand off to). A watcher thread checks
every CHECK_INTERVAL_SECONDS and starts the station when it isn't
running, except when:
  - the operator pressed Stop (runner state "stopped") -- it stays
    stopped until they press Start again, or the Pi reboots;
  - the station is already live from a terminal (--webapp-url) -- a
    second process would fight it for the camera;
  - the station is in DISABLED_STATIONS.

A refused start (camera not detected yet at boot, calibration missing,
...) or a crash is retried with a growing delay, RETRY_DELAY_SECONDS
doubling up to MAX_RETRY_DELAY_SECONDS, so a station that can't run
doesn't relaunch every few seconds. The delay resets once a run has
stayed up for HEALTHY_RUN_SECONDS. Each distinct reason is logged once,
not on every attempt.

The config is re-read on every check, so flipping `autostart` takes
effect within a few seconds without restarting the webapp.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable

import structlog

from webapp import station_runner

log = structlog.get_logger(__name__)

CHECK_INTERVAL_SECONDS = 5.0
RETRY_DELAY_SECONDS = 15.0
MAX_RETRY_DELAY_SECONDS = 300.0
HEALTHY_RUN_SECONDS = 120.0


class _StationState:
    def __init__(self) -> None:
        self.next_attempt = 0.0
        self.delay = RETRY_DELAY_SECONDS
        self.started_at: float | None = None  # monotonic, set when we started it
        self.last_reason: str | None = None


class Autostart:
    def __init__(
        self,
        stations: Iterable[str],
        webapp_url: str,
        is_live: Callable[[str], bool],
        runner: station_runner.StationRunner = station_runner.runner,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stations = tuple(stations)
        self.webapp_url = webapp_url
        self._is_live = is_live
        self._runner = runner
        self._clock = clock
        self._state = {station: _StationState() for station in self.stations}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="station-autostart", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.wait(CHECK_INTERVAL_SECONDS):
            for station in self.stations:
                try:
                    self.check(station)
                except Exception:
                    log.exception("autostart.check_failed", station=station)

    def _enabled(self, station: str) -> bool:
        spec = self._runner.specs[station]
        try:
            return bool(getattr(spec.load_config(spec.config_path), "autostart", False))
        except (OSError, ValueError) as exc:
            self._note(station, f"config can't be read: {exc}")
            return False

    def _note(self, station: str, reason: str) -> None:
        state = self._state[station]
        if reason != state.last_reason:
            state.last_reason = reason
            log.warning("autostart.waiting", station=station, reason=reason)

    def check(self, station: str) -> None:
        """One pass for one station -- see module docstring."""
        if not self._enabled(station):
            return
        state = self._state[station]
        now = self._clock()
        proc = self._runner.status(station)

        if proc["state"] == "running":
            if state.started_at is not None and now - state.started_at >= HEALTHY_RUN_SECONDS:
                state.delay = RETRY_DELAY_SECONDS  # it stayed up -- forget earlier failures
                state.started_at = None
            return
        if proc["state"] == "stopped":
            return  # the operator pressed Stop
        if self._is_live(station):
            return  # running from a terminal
        if now < state.next_attempt:
            return

        if proc["state"] == "error":
            self._note(station, f"stopped unexpectedly (exit code {proc.get('exit_code')}), restarting")
        try:
            self._runner.start(station, self.webapp_url, continuous=True)
        except station_runner.StartError as exc:
            self._note(station, str(exc))
            self._backoff(state, now)
            return
        except Exception as exc:
            self._note(station, f"{type(exc).__name__}: {exc}")
            self._backoff(state, now)
            return
        log.info("autostart.started", station=station)
        state.last_reason = None
        state.started_at = now
        # A run that dies before HEALTHY_RUN_SECONDS waits this long
        # before the next try.
        self._backoff(state, now)

    @staticmethod
    def _backoff(state: _StationState, now: float) -> None:
        state.next_attempt = now + state.delay
        state.delay = min(state.delay * 2, MAX_RETRY_DELAY_SECONDS)
