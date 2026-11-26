"""
src/pipeline/graceful_stop.py

Lets a station runner be stopped from outside (the webapp's Stop button,
webapp/station_runner.py) the same clean way Ctrl+C stops it from a
terminal: the stop request is turned into a KeyboardInterrupt, so the
runner's existing try/finally still runs -- the webapp publisher sends
its pending events and "end of run", and the camera/video is released.

Windows has no SIGTERM to send another process; the webapp starts each
station in its own process group and sends CTRL_BREAK_EVENT, which
Python receives as SIGBREAK (whose default action would kill the process
outright, skipping all cleanup). On Linux/macOS (e.g. a future Raspberry
Pi deployment) it's the usual SIGTERM.
"""
from __future__ import annotations

import signal

STOP_SIGNALS = tuple(getattr(signal, name) for name in ("SIGBREAK", "SIGTERM") if hasattr(signal, name))


def _raise_keyboard_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f"stop requested (signal {signum})")


def install_stop_handlers() -> None:
    """Call once at the start of a runner's main(), on the main thread."""
    for sig in STOP_SIGNALS:
        signal.signal(sig, _raise_keyboard_interrupt)
