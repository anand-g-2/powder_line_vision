"""
src/config.py

Loads Station 1's centralized decision/control parameters from a single
human-editable YAML file (config/station1_config.yaml by default) — see
that file for what each parameter means and why it's set the way it is.
This module only loads and validates it into a typed StationConfig.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "station1_config.yaml"


@dataclass(frozen=True)
class TargetSpec:
    """One target weight and how many readings within `tolerance` of it
    are required to fill its slot in a batch (see StationConfig.targets
    and WeighingEvent.batch_complete)."""
    value: float
    count: int


@dataclass(frozen=True)
class StationConfig:
    tolerance: float
    targets: tuple[TargetSpec, ...]
    required_matches: int = 8
    window_size: int = 10
    # How far (absolute) a reading may be from a target and still count
    # as "this plate is plausibly being weighed toward it" -- wider than
    # `tolerance` (which decides PASS/FAIL once that close). See
    # WeighingStationPipeline's module docstring for why this exists as
    # its own, separate band.
    weighing_band_tolerance: float = 2.0
    # Below this absolute weight, the scale is considered empty -- the
    # plate has been removed. Readings below it never count as "being
    # weighed" even inside weighing_band_tolerance of a target, and a
    # run of removal_frames_required such reads (or "UndFLo") confirms
    # removal. Must stay below every target's weighing band (validated
    # below) so the two can never both claim the same reading.
    removal_weight_threshold: float = 4.0
    removal_frames_required: int = 8
    # Which OCR backend reads the display: "cnn" (default --
    # src/reading/display_reader.py, a model trained specifically on
    # one display's glyph style) or "paddleocr"
    # (src/reading/paddle_display_reader.py, general-purpose text
    # recognition -- no training needed, but check it actually reads
    # YOUR display correctly before trusting it; see that module's
    # docstring for when it's the better choice).
    display_reader_backend: str = "cnn"
    snapshot_dir: str | None = None
    snapshot_prefix: str = "weighing_pass"
    event_log_backend: str = "none"
    mongo_uri: str | None = None
    mongo_database: str = "powder_line_vision"
    mongo_collection: str = "weighing_events"
    sql_uri: str | None = None
    sql_table: str = "weighing_events"

    def __post_init__(self) -> None:
        if self.tolerance < 0:
            raise ValueError(f"tolerance must be >= 0, got {self.tolerance}")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {self.window_size}")
        if not 1 <= self.required_matches <= self.window_size:
            raise ValueError(
                f"required_matches must be between 1 and window_size ({self.window_size}), got {self.required_matches}"
            )
        if self.weighing_band_tolerance <= self.tolerance:
            raise ValueError(
                f"weighing_band_tolerance must be > tolerance ({self.tolerance}), got {self.weighing_band_tolerance}"
            )
        if self.removal_weight_threshold < 0:
            raise ValueError(f"removal_weight_threshold must be >= 0, got {self.removal_weight_threshold}")
        if self.removal_frames_required < 1:
            raise ValueError(f"removal_frames_required must be >= 1, got {self.removal_frames_required}")
        if self.display_reader_backend not in {"cnn", "paddleocr"}:
            raise ValueError(
                f"display_reader_backend must be one of 'cnn', 'paddleocr', got {self.display_reader_backend!r}"
            )
        if not self.targets:
            raise ValueError("targets must be non-empty")
        for target in self.targets:
            if target.value < 0:
                raise ValueError(f"targets[].value must be >= 0, got {target.value}")
            if target.count < 1:
                raise ValueError(f"targets[].count must be >= 1, got {target.count}")
            if target.value - self.weighing_band_tolerance <= self.removal_weight_threshold:
                raise ValueError(
                    f"target {target.value}'s weighing band reaches down to "
                    f"{target.value - self.weighing_band_tolerance} (value - weighing_band_tolerance), at or "
                    f"below removal_weight_threshold ({self.removal_weight_threshold}) -- a reading in that "
                    "overlap could ambiguously count as both 'being weighed' and 'plate removed'"
                )
        for i, a in enumerate(self.targets):
            for b in self.targets[i + 1 :]:
                if abs(a.value - b.value) <= 2 * self.weighing_band_tolerance:
                    raise ValueError(
                        f"targets {a.value} and {b.value} are within 2*weighing_band_tolerance "
                        f"({2 * self.weighing_band_tolerance}) of each other -- a reading could match both "
                        "targets' weighing bands ambiguously"
                    )
        if self.event_log_backend not in {"none", "mongo", "sql"}:
            raise ValueError(f"event_log_backend must be one of 'none', 'mongo', 'sql', got {self.event_log_backend!r}")
        if self.event_log_backend == "mongo" and not self.mongo_uri:
            raise ValueError("event_log_backend is 'mongo' but mongo_uri is not set")
        if self.event_log_backend == "sql" and not self.sql_uri:
            raise ValueError("event_log_backend is 'sql' but sql_uri is not set")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> StationConfig:
        """Loads and validates a StationConfig from a YAML file. Raises
        FileNotFoundError if `path` doesn't exist, and ValueError for an
        unknown key or an out-of-range value."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        data = yaml.safe_load(path.read_text()) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a YAML mapping of parameter: value, got {type(data).__name__}")

        known_fields = {f.name for f in fields(cls)}
        unknown = set(data) - known_fields
        if unknown:
            raise ValueError(f"Unknown config key(s) in {path}: {sorted(unknown)}")

        # An operator writing `snapshot_dir:` with nothing after it
        # parses as None already; treat an empty string the same way
        # so both spellings work.
        if data.get("snapshot_dir") == "":
            data["snapshot_dir"] = None
        if data.get("mongo_uri") == "":
            data["mongo_uri"] = None
        if data.get("sql_uri") == "":
            data["sql_uri"] = None

        if "targets" in data:
            if not isinstance(data["targets"], list):
                raise ValueError(f"{path}: targets must be a YAML list of {{value, count}} mappings")
            try:
                data["targets"] = tuple(TargetSpec(value=t["value"], count=t["count"]) for t in data["targets"])
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{path}: each targets[] entry must be a mapping with 'value' and 'count'") from exc

        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"{path} is missing a required key: {exc}") from exc
