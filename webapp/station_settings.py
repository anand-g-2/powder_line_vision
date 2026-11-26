"""
webapp/station_settings.py

Reads/writes the handful of recipe parameters the Calibration tab exposes
directly in each station's YAML config -- Station 1's two target weights
and tolerance, Station 2's pour order and second-pour timeout -- without touching anything else
in those files.

Uses ruamel.yaml's round-trip mode so the long explanatory comments in
config/station*_config.yaml survive an edit. Every write is validated by
loading the candidate file through the exact same loader the pipeline
uses (StationConfig.load / PourSequenceConfig.load) before it replaces
the real one, so the webapp can never save a config the pipeline would
then refuse to start with.
"""
from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path

from ruamel.yaml import YAML

from src.config import DEFAULT_CONFIG_PATH as STATION1_CONFIG_PATH
from src.config import StationConfig
from src.pour_sequence_config import DEFAULT_CONFIG_PATH as STATION2_CONFIG_PATH
from src.pour_sequence_config import PourSequenceConfig

# Class names the plate detector (trained on data/station2_plates_v5,
# after the client repainted the blue plates yellow) can output, i.e.
# the only values pour_sequence can meaningfully hold. Reading these from the weights
# would mean importing torch into the webapp, so they're listed here --
# update alongside the detector if it's retrained with new classes.
PLATE_CLASSES = ("yellow_plate", "red_plate")


def _yaml() -> YAML:
    yaml = YAML()  # round-trip by default: keeps comments, key order, quoting
    yaml.preserve_quotes = True
    yaml.width = 4096  # never re-wrap long lines
    yaml.indent(mapping=2, sequence=4, offset=2)  # match the config files' "  - item" list style
    return yaml


def _load(path: Path):
    return _yaml().load(path.read_text())


def _validated_write(path: Path, data, loader) -> None:
    """Dumps `data` to a temp file beside `path`, validates it with
    `loader` (raises ValueError on a bad value), then atomically replaces
    `path` -- so a rejected edit leaves the real config untouched."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".yaml")
    try:
        with os.fdopen(fd, "w", newline="") as fh:  # keep the file's LF endings
            _yaml().dump(data, fh)
        loader(tmp_name)
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def get_station1(path: Path = STATION1_CONFIG_PATH) -> dict:
    config = StationConfig.load(path)
    return {
        "weights": [t.value for t in config.targets],
        "tolerance": config.tolerance,
    }


def set_station1(weights: list, tolerance, path: Path = STATION1_CONFIG_PATH) -> dict:
    if not isinstance(weights, list) or len(weights) != 2:
        raise ValueError("weights must be a list of exactly two numbers (one per powder)")
    try:
        weights = [float(w) for w in weights]
        tolerance = float(tolerance)
    except (TypeError, ValueError):
        raise ValueError("weights and tolerance must be numbers") from None

    data = _load(path)
    targets = data.get("targets") or []
    if len(targets) == 2:
        # Edit in place so each target's `count` (and any comments) stay put.
        for target, weight in zip(targets, weights):
            target["value"] = weight
    else:
        count = targets[0]["count"] if targets else 2
        data["targets"] = [{"value": w, "count": count} for w in weights]
    data["tolerance"] = tolerance

    _validated_write(path, data, StationConfig.load)
    return get_station1(path)


def get_station2(path: Path = STATION2_CONFIG_PATH) -> dict:
    config = PourSequenceConfig.load(path)
    # Union with whatever's already configured, so an unexpected value
    # still shows up in the dropdown rather than silently vanishing.
    options = list(PLATE_CLASSES) + [c for c in config.pour_sequence if c not in PLATE_CLASSES]
    return {
        "pour_sequence": list(config.pour_sequence),
        "plate_classes": options,
        "second_pour_timeout_seconds": config.second_pour_timeout_seconds,
    }


def set_station2(
    pour_sequence: list,
    second_pour_timeout_seconds=None,
    path: Path = STATION2_CONFIG_PATH,
) -> dict:
    """`second_pour_timeout_seconds` None leaves the configured value as
    it is; otherwise it must be a number > 0 (the time allowed between
    the first pour leaving the zone and the second pour, before NC)."""
    if not isinstance(pour_sequence, list) or len(pour_sequence) != 2:
        raise ValueError("pour_sequence must be a list of exactly two plate classes (first, second)")
    unknown = [c for c in pour_sequence if c not in PLATE_CLASSES]
    if unknown:
        raise ValueError(f"unknown plate class(es) {unknown} -- expected one of {list(PLATE_CLASSES)}")
    if second_pour_timeout_seconds is not None:
        if isinstance(second_pour_timeout_seconds, bool):
            raise ValueError("second_pour_timeout_seconds must be a number of seconds")
        try:
            second_pour_timeout_seconds = float(second_pour_timeout_seconds)
        except (TypeError, ValueError):
            raise ValueError("second_pour_timeout_seconds must be a number of seconds") from None
        if not math.isfinite(second_pour_timeout_seconds) or second_pour_timeout_seconds <= 0:
            raise ValueError("second_pour_timeout_seconds must be greater than 0")

    data = _load(path)
    seq = data.get("pour_sequence")
    if seq is not None and len(seq) == 2:
        seq[0], seq[1] = pour_sequence
    else:
        data["pour_sequence"] = list(pour_sequence)
    if second_pour_timeout_seconds is not None:
        data["second_pour_timeout_seconds"] = second_pour_timeout_seconds

    _validated_write(path, data, PourSequenceConfig.load)
    return get_station2(path)
