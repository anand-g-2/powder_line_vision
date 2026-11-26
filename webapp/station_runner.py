"""
webapp/station_runner.py

Starts and stops each station's pipeline from the Live Monitoring page's
Start/Stop buttons. Each station runs exactly as it would from a
terminal -- `python -m src.pipeline.run_weighing_station` /
`run_pour_sequence_station` with `--camera <index> --calibration <file>
--webapp-url <this app>` -- just launched as a child process of the
webapp, so the webapp stays a thin relay that never imports torch
itself, and a crash in a station can't take the webapp down.

`start`'s `continuous` flag adds `--continuous`, which disables that
station's handoff to the other one entirely (src/utils/webapp_publisher.py)
-- for testing one station alone, on one camera, so a single
batch_complete/PASS doesn't end the run.

`start`'s `video` runs the station on a recorded clip from
data/test_videos/ (VIDEO_DIR) instead of its camera -- played at real
speed, always continuous (a handoff on the first PASS would end the
replay before anything after it was seen). Only stations whose spec has
a `video_calibration_suffix` support this (Station 2). A clip's framing
rarely matches the live camera's, so a `<clip stem><suffix>` file next
to the clip (e.g. foo.pour_zone.json for foo.mp4) is used as its
calibration when present; otherwise the station's normal calibration.

The intended cycle is Calibration first, then Start. Start is refused,
with a message saying what's missing, unless the station:
  - has a camera assigned (camera_devices.json, Calibration tab),
  - has a saved calibration (calibration.json / pour_zone.json),
  - has a config file that loads (station1/station2_config.yaml).
If that station's Calibration preview still holds the camera open, it's
released first -- a camera can only be opened by one process at a time.

Stop asks the station to finish cleanly (CTRL_BREAK_EVENT on Windows,
SIGTERM elsewhere -- see src/pipeline/graceful_stop.py), so it sends its
last events and releases the camera; if it hasn't exited within
STOP_TIMEOUT_SECONDS it's killed. Every station this module started is
also stopped when the webapp itself exits.

Each run's console output goes to logs/<station>_<timestamp>.log; if a
station exits on its own with an error, status() includes the tail of
that log so the UI can show why.
"""
from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import structlog

from src.calibration.camera_devices import DEFAULT_DEVICE_MAP_PATH, CameraDeviceMap
from src.calibration.pour_zone_calibration import DEFAULT_POUR_ZONE_PATH, PourZoneCalibration
from src.calibration.station_calibration import DEFAULT_CALIBRATION_PATH, StationCalibration
from src.config import DEFAULT_CONFIG_PATH as STATION1_CONFIG_PATH
from src.config import StationConfig
from src.pour_sequence_config import DEFAULT_CONFIG_PATH as STATION2_CONFIG_PATH
from src.pour_sequence_config import PourSequenceConfig
from webapp import camera_session

log = structlog.get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = REPO_ROOT / "logs"
VIDEO_DIR = REPO_ROOT / "data" / "test_videos"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv", ".mov")


def project_python(repo_root: Path = REPO_ROOT) -> str:
    """The Python the stations are launched with: the project's own .venv
    whenever it exists, regardless of which Python is running the webapp.
    Only .venv is guaranteed to have the full, compatible set of packages
    (paddlepaddle-gpu for Station 1, torch/ultralytics for Station 2,
    numpy<2, protobuf<=3.20.2) -- a webapp started from another Python
    would otherwise launch the stations with whatever that one has."""
    for candidate in (repo_root / ".venv" / "Scripts" / "python.exe", repo_root / ".venv" / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    log.warning("station_runner.no_project_venv", using=sys.executable)
    return sys.executable
STOP_TIMEOUT_SECONDS = 8.0
LOG_TAIL_LINES = 15


class StartError(Exception):
    """Start refused -- the message says why, in operator terms."""


@dataclass(frozen=True)
class StationSpec:
    module: str
    calibration_path: Path
    load_calibration: Callable
    config_path: Path
    load_config: Callable
    label: str
    # Sidecar calibration suffix for a test clip; None = no video runs.
    video_calibration_suffix: str | None = None


SPECS = {
    "station1": StationSpec(
        module="src.pipeline.run_weighing_station",
        calibration_path=DEFAULT_CALIBRATION_PATH,
        load_calibration=StationCalibration.load,
        config_path=STATION1_CONFIG_PATH,
        load_config=StationConfig.load,
        label="Station 1 (Weighing)",
    ),
    "station2": StationSpec(
        module="src.pipeline.run_pour_sequence_station",
        calibration_path=DEFAULT_POUR_ZONE_PATH,
        load_calibration=PourZoneCalibration.load,
        config_path=STATION2_CONFIG_PATH,
        load_config=PourSequenceConfig.load,
        label="Station 2 (Pour Sequence)",
        video_calibration_suffix=".pour_zone.json",
    ),
}


@dataclass
class _Run:
    process: subprocess.Popen
    camera_index: int | None  # None for a video run
    log_path: Path
    started_at: datetime
    stop_requested: bool = False
    video: str | None = None


class StationRunner:
    def __init__(
        self,
        specs: dict[str, StationSpec] = SPECS,
        device_map_path: Path = DEFAULT_DEVICE_MAP_PATH,
        log_dir: Path = LOG_DIR,
        popen: Callable = subprocess.Popen,
        python: str | None = None,
        video_dir: Path = VIDEO_DIR,
    ) -> None:
        self.specs = specs
        self.video_dir = Path(video_dir)
        self.device_map_path = Path(device_map_path)
        self.log_dir = Path(log_dir)
        self._popen = popen
        self._python = python or project_python()
        self._lock = threading.Lock()
        self._runs: dict[str, _Run] = {}

    # ------------------------------------------------------------------ start

    def preflight(self, station: str) -> int:
        """Checks the Calibration-first prerequisites; returns the
        station's camera index, or raises StartError."""
        spec = self.specs[station]
        try:
            camera_index = getattr(CameraDeviceMap.load(self.device_map_path), station)
        except (OSError, ValueError, KeyError) as exc:
            raise StartError(f"Couldn't read the camera assignments: {exc}") from exc
        if camera_index is None:
            raise StartError(f"No camera is assigned to {spec.label} yet -- assign one on the Calibration page.")

        if not Path(spec.calibration_path).exists():
            raise StartError(
                f"{spec.label} hasn't been calibrated yet -- mark and save its region(s) on the Calibration page."
            )
        try:
            spec.load_calibration(spec.calibration_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StartError(f"{spec.label}'s saved calibration can't be read ({exc}) -- re-save it on the Calibration page.") from exc

        try:
            spec.load_config(spec.config_path)
        except (OSError, ValueError) as exc:
            raise StartError(f"{spec.label}'s config file has a problem: {exc}") from exc
        return camera_index

    # ----------------------------------------------------------------- videos

    def list_videos(self, station: str) -> list[str]:
        """Clip names (not paths) this station can be started on."""
        if self.specs[station].video_calibration_suffix is None or not self.video_dir.is_dir():
            return []
        return sorted(p.name for p in self.video_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)

    def preflight_video(self, station: str, video: str) -> tuple[Path, Path]:
        """Returns (clip path, calibration path) for a video run, or
        raises StartError. `video` must be one of list_videos() exactly,
        so nothing outside VIDEO_DIR can be named."""
        spec = self.specs[station]
        if spec.video_calibration_suffix is None:
            raise StartError(f"{spec.label} can't be run on a video from here.")
        if video not in self.list_videos(station):
            raise StartError(f"No video called {video!r} in {self.video_dir}.")
        video_path = self.video_dir / video
        sidecar = video_path.with_name(video_path.stem + spec.video_calibration_suffix)
        calibration_path = sidecar if sidecar.exists() else Path(spec.calibration_path)
        if not calibration_path.exists():
            raise StartError(
                f"No calibration for {video} -- save {sidecar.name} next to it, or calibrate {spec.label}."
            )
        try:
            spec.load_calibration(calibration_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise StartError(f"The calibration {calibration_path.name} can't be read ({exc}).") from exc
        try:
            spec.load_config(spec.config_path)
        except (OSError, ValueError) as exc:
            raise StartError(f"{spec.label}'s config file has a problem: {exc}") from exc
        return video_path, calibration_path

    # ------------------------------------------------------------------ start

    def start(self, station: str, webapp_url: str, continuous: bool = False, video: str | None = None) -> dict:
        with self._lock:
            current = self._runs.get(station)
            if current is not None and current.process.poll() is None:
                raise StartError(f"{self.specs[station].label} is already running.")

            spec = self.specs[station]
            notes = []
            if video:
                video_path, calibration_path = self.preflight_video(station, video)
                camera_index = None
                source_args = ["--video", str(video_path)]
                continuous = True  # see module docstring
                if calibration_path != Path(spec.calibration_path):
                    notes.append(f"Using {calibration_path.name} for this clip's pour zone.")
            else:
                camera_index = self.preflight(station)
                calibration_path = Path(spec.calibration_path)
                source_args = ["--camera", str(camera_index)]
                owner = camera_session.owner_of(camera_index)
                if owner is not None:
                    camera_session.close_session(camera_index, owner)
                    notes.append("Closed the Calibration preview that was using this camera.")

            self.log_dir.mkdir(parents=True, exist_ok=True)
            started_at = datetime.now()
            log_path = self.log_dir / f"{station}_{started_at:%Y%m%d_%H%M%S}.log"
            command = [
                self._python, "-m", spec.module,
                *source_args,
                "--calibration", str(calibration_path),
                "--webapp-url", webapp_url,
            ]
            if continuous:
                # Testing this station alone, on one camera -- see
                # src/utils/webapp_publisher.py's "Station handoff".
                # Without this, the other station's process starting
                # (or not) would otherwise end this run after a single
                # batch_complete/PASS.
                command.append("--continuous")
            # Own process group on Windows: needed to send it
            # CTRL_BREAK_EVENT (Stop) without also hitting the webapp,
            # and keeps a Ctrl+C in the webapp's console from reaching
            # it -- the webapp stops it explicitly instead (stop_all).
            flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            log_file = open(log_path, "wb")
            try:
                process = self._popen(
                    command, cwd=str(REPO_ROOT), stdout=log_file, stderr=subprocess.STDOUT, creationflags=flags
                )
            finally:
                log_file.close()  # the child keeps its own handle
            self._runs[station] = _Run(process, camera_index, log_path, started_at, video=video or None)
            log.info(
                "station_runner.started",
                station=station,
                pid=process.pid,
                camera_index=camera_index,
                video=video or None,
                log=str(log_path),
            )
            return {**self._status_locked(station), "notes": notes}

    # ------------------------------------------------------------------- stop

    def stop(self, station: str) -> dict:
        with self._lock:
            run = self._runs.get(station)
            if run is None or run.process.poll() is not None:
                return self._status_locked(station)
            run.stop_requested = True
            process = run.process
        self._terminate(process)
        log.info("station_runner.stopped", station=station, exit_code=process.returncode)
        with self._lock:
            return self._status_locked(station)

    def stop_all(self) -> None:
        for station in list(self._runs):
            self.stop(station)

    def _terminate(self, process: subprocess.Popen) -> None:
        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.terminate()
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            log.warning("station_runner.kill_after_timeout", pid=process.pid)
            process.kill()
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except OSError:
            pass  # already gone

    # ----------------------------------------------------------------- status

    def status(self, station: str) -> dict:
        with self._lock:
            return self._status_locked(station)

    def _status_locked(self, station: str) -> dict:
        run = self._runs.get(station)
        if run is None:
            return {"state": "idle"}
        exit_code = run.process.poll()
        if exit_code is None:
            return {
                "state": "running",
                "pid": run.process.pid,
                "started_at": run.started_at.isoformat(timespec="seconds"),
                "video": run.video,
            }
        result = {"state": "stopped" if run.stop_requested else "exited", "exit_code": exit_code, "video": run.video}
        if not run.stop_requested and exit_code != 0:
            result["state"] = "error"
            result["log_tail"] = _tail(run.log_path, LOG_TAIL_LINES)
            result["log_path"] = str(run.log_path)
        return result


def _tail(path: Path, lines: int) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [line for line in text.splitlines() if line.strip()][-lines:]


runner = StationRunner()
atexit.register(runner.stop_all)
