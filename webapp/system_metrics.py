"""
webapp/system_metrics.py

Station 2's processing rate and the Pi's resource use, for the Overview
page's System Health panel (GET /api/system/metrics).

A background thread samples every SAMPLE_INTERVAL_SECONDS:
  - Station 2's fps, as reported by the station itself in its
    X-Station-Status header (src/utils/pour_sequence_publisher.py) --
    measured where frames are actually processed, not guessed at here
  - system memory and swap, CPU % and CPU temperature (the Pi 5
    throttles when hot, which shows up as lower fps)
  - Station 2's own memory (RSS), via the pid webapp/station_runner.py
    launched it with -- the number that grows if the pipeline leaks.
    None when the station was started from a terminal instead.

The last minute of samples is kept in memory; each completed minute is
summarised into one webapp/store.py `system_metrics` row, which the 1 h /
24 h averages are read from. Rows older than RETENTION_DAYS are pruned
so the SD card doesn't fill up.

psutil's own cost at this rate is negligible next to the pipeline, so
sampling doesn't lower the fps it's measuring.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta

import psutil
import structlog

from webapp import store

log = structlog.get_logger(__name__)

SAMPLE_INTERVAL_SECONDS = 5.0
RECENT_WINDOW_SECONDS = 60.0
RETENTION_DAYS = 30
PRUNE_INTERVAL_SECONDS = 3600.0
_MB = 1024 * 1024

# (fps, min_fps) while Station 2 is live, else None.
FpsSource = Callable[[], "tuple[float | None, float | None] | None"]
PidSource = Callable[[], "int | None"]


def _cpu_temp_c() -> float | None:
    try:
        temps = psutil.sensors_temperatures()
    except (AttributeError, OSError):
        return None
    for name in ("cpu_thermal", "coretemp", "k10temp"):
        if temps.get(name):
            return round(temps[name][0].current, 1)
    return None


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


class SystemMetrics:
    def __init__(
        self,
        fps_source: FpsSource,
        pid_source: PidSource,
        sample_interval: float = SAMPLE_INTERVAL_SECONDS,
    ) -> None:
        self._fps_source = fps_source
        self._pid_source = pid_source
        self._sample_interval = sample_interval
        self._lock = threading.Lock()
        self._recent: deque[dict] = deque()  # samples from the last RECENT_WINDOW_SECONDS
        self._minute: datetime | None = None
        self._minute_samples: list[dict] = []
        self._min_fps: float | None = None
        self._process: psutil.Process | None = None
        self._thread: threading.Thread | None = None
        self._last_prune = 0.0

    def start(self) -> None:
        if self._thread is not None:
            return
        psutil.cpu_percent(interval=None)  # primes it -- the first call always returns 0.0
        self._thread = threading.Thread(target=self._run, name="system-metrics", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ sampling

    def _run(self) -> None:
        while True:
            try:
                self._tick(self.sample())
            except Exception:  # noqa: BLE001 -- a bad sample must never stop the sampler
                log.exception("system_metrics.sample_failed")
            time.sleep(self._sample_interval)

    def _station_rss_mb(self) -> float | None:
        pid = self._pid_source()
        if pid is None:
            self._process = None
            return None
        try:
            if self._process is None or self._process.pid != pid:
                self._process = psutil.Process(pid)
            return round(self._process.memory_info().rss / _MB, 1)
        except psutil.Error:
            self._process = None
            return None

    def sample(self) -> dict:
        mem = psutil.virtual_memory()
        fps_info = self._fps_source()
        fps = None
        if fps_info is not None:
            fps, min_fps = fps_info
            if min_fps is not None:
                self._min_fps = min_fps
        return {
            "time": time.monotonic(),
            "fps": fps,
            "mem_percent": mem.percent,
            "mem_used_mb": round((mem.total - mem.available) / _MB, 1),
            "mem_total_mb": round(mem.total / _MB, 1),
            "swap_percent": psutil.swap_memory().percent,
            "station_rss_mb": self._station_rss_mb(),
            "cpu_percent": psutil.cpu_percent(interval=None),
            "cpu_temp_c": _cpu_temp_c(),
        }

    def _tick(self, sample: dict) -> None:
        now = datetime.now()
        minute = now.replace(second=0, microsecond=0)
        with self._lock:
            self._recent.append(sample)
            while self._recent and sample["time"] - self._recent[0]["time"] > RECENT_WINDOW_SECONDS:
                self._recent.popleft()
            finished = None
            if self._minute is not None and minute != self._minute and self._minute_samples:
                finished = (self._minute, self._minute_samples)
                self._minute_samples = []
            self._minute = minute
            self._minute_samples.append(sample)

        if finished is not None:
            store.record_system_metrics(self._summarise(finished[1]), finished[0])
        if time.monotonic() - self._last_prune > PRUNE_INTERVAL_SECONDS:
            store.prune_system_metrics(now - timedelta(days=RETENTION_DAYS))
            self._last_prune = time.monotonic()

    @staticmethod
    def _summarise(samples: list[dict]) -> dict:
        fps = [s["fps"] for s in samples if s["fps"] is not None]
        rss = [s["station_rss_mb"] for s in samples if s["station_rss_mb"] is not None]
        temps = [s["cpu_temp_c"] for s in samples if s["cpu_temp_c"] is not None]
        return {
            "fps_avg": _mean(fps),
            "fps_min": min(fps) if fps else None,
            "mem_percent": _mean([s["mem_percent"] for s in samples]),
            "mem_used_mb": _mean([s["mem_used_mb"] for s in samples]),
            "swap_percent": _mean([s["swap_percent"] for s in samples]),
            "station_rss_mb": _mean(rss),
            "cpu_percent": _mean([s["cpu_percent"] for s in samples]),
            "cpu_temp_c": _mean(temps),
        }

    # ------------------------------------------------------------------ reading

    def snapshot(self) -> dict:
        """Latest sample, plus averages over the last minute (in memory)
        and the last hour / day (from the per-minute rows)."""
        with self._lock:
            recent = list(self._recent)
            min_fps = self._min_fps
        now = datetime.now()
        current = dict(recent[-1]) if recent else None
        if current is not None:
            current.pop("time")
        last_minute = self._summarise(recent) if recent else None
        return {
            "current": current,
            "min_fps": min_fps,
            "averages": {
                "1m": last_minute,
                "1h": store.system_metrics_averages(now - timedelta(hours=1)),
                "24h": store.system_metrics_averages(now - timedelta(days=1)),
            },
            "sample_interval_seconds": self._sample_interval,
        }
