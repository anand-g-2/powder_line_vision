"""
src/pour_sequence_config.py

Loads Station 2's centralized decision/control parameters from a single
human-editable YAML file (config/station2_config.yaml by default) --
see that file for what each parameter means and why it's set the way it
is. Mirrors src/config.py's pattern for Station 1, kept as its own
module/file rather than a second class in that one: the two stations
are independent edge deployments (design proposal §03) with independent
config files, even though both currently load the same trained
plate-color detector weights.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "station2_config.yaml"


@dataclass(frozen=True)
class PourSequenceConfig:
    plate_detector_weights: str
    pour_sequence: tuple[str, str]
    plate_detector_confidence: float = 0.5
    plate_detector_imgsz: int = 416
    pour_window_seconds: float = 0.5
    pour_min_fraction: float = 0.6
    pour_min_samples: int = 3
    pour_end_gap_seconds: float = 1.5
    second_pour_timeout_seconds: float | None = None
    min_processing_fps: float = 8.0
    snapshot_dir: str | None = None
    snapshot_prefix: str = "sequence_event"
    event_log_backend: str = "none"
    mongo_uri: str | None = None
    mongo_database: str = "powder_line_vision"
    mongo_collection: str = "sequence_events"
    sql_uri: str | None = None
    sql_table: str = "sequence_events"
    plc_output_enabled: bool = False
    plc_modbus_host: str | None = None
    plc_modbus_port: int = 502
    plc_modbus_unit_id: int = 1
    plc_modbus_start_register: int = 0
    plc_modbus_write_interval_seconds: float = 0.2
    plc_modbus_timeout_seconds: float = 1.0
    autostart: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.plate_detector_confidence <= 1.0:
            raise ValueError(f"plate_detector_confidence must be in (0, 1], got {self.plate_detector_confidence}")
        if self.plate_detector_imgsz < 32:
            raise ValueError(f"plate_detector_imgsz must be >= 32, got {self.plate_detector_imgsz}")
        if len(self.pour_sequence) != 2:
            raise ValueError(f"pour_sequence must have exactly two colors, got {self.pour_sequence!r}")
        if self.pour_sequence[0] == self.pour_sequence[1]:
            raise ValueError(f"pour_sequence's two colors must be distinct, got {self.pour_sequence!r}")
        if self.pour_window_seconds <= 0:
            raise ValueError(f"pour_window_seconds must be > 0, got {self.pour_window_seconds}")
        if not 0.0 < self.pour_min_fraction <= 1.0:
            raise ValueError(f"pour_min_fraction must be in (0, 1], got {self.pour_min_fraction}")
        if self.pour_min_samples < 1:
            raise ValueError(f"pour_min_samples must be >= 1, got {self.pour_min_samples}")
        if self.pour_end_gap_seconds <= 0:
            raise ValueError(f"pour_end_gap_seconds must be > 0, got {self.pour_end_gap_seconds}")
        if self.second_pour_timeout_seconds is not None and self.second_pour_timeout_seconds <= 0:
            raise ValueError(f"second_pour_timeout_seconds must be > 0, got {self.second_pour_timeout_seconds}")
        if self.min_processing_fps <= 0:
            raise ValueError(f"min_processing_fps must be > 0, got {self.min_processing_fps}")
        if self.event_log_backend not in {"none", "mongo", "sql"}:
            raise ValueError(f"event_log_backend must be one of 'none', 'mongo', 'sql', got {self.event_log_backend!r}")
        if self.event_log_backend == "mongo" and not self.mongo_uri:
            raise ValueError("event_log_backend is 'mongo' but mongo_uri is not set")
        if self.event_log_backend == "sql" and not self.sql_uri:
            raise ValueError("event_log_backend is 'sql' but sql_uri is not set")
        if self.plc_output_enabled and not self.plc_modbus_host:
            raise ValueError("plc_output_enabled is true but plc_modbus_host is not set")
        if not 1 <= self.plc_modbus_port <= 65535:
            raise ValueError(f"plc_modbus_port must be in 1-65535, got {self.plc_modbus_port}")
        if not 0 <= self.plc_modbus_unit_id <= 255:
            raise ValueError(f"plc_modbus_unit_id must be in 0-255, got {self.plc_modbus_unit_id}")
        if not 0 <= self.plc_modbus_start_register <= 65533:
            raise ValueError(f"plc_modbus_start_register must be in 0-65533, got {self.plc_modbus_start_register}")
        if self.plc_modbus_write_interval_seconds <= 0:
            raise ValueError(
                f"plc_modbus_write_interval_seconds must be > 0, got {self.plc_modbus_write_interval_seconds}"
            )
        if self.plc_modbus_timeout_seconds <= 0:
            raise ValueError(f"plc_modbus_timeout_seconds must be > 0, got {self.plc_modbus_timeout_seconds}")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> PourSequenceConfig:
        """Loads and validates a PourSequenceConfig from a YAML file.
        Raises FileNotFoundError if `path` doesn't exist, and
        ValueError for an unknown key or an out-of-range value."""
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

        # An operator writing `snapshot_dir:` (or `mongo_uri:`) with
        # nothing after it parses as None already; treat an empty
        # string the same way so both spellings work.
        if data.get("snapshot_dir") == "":
            data["snapshot_dir"] = None
        if data.get("mongo_uri") == "":
            data["mongo_uri"] = None
        if data.get("sql_uri") == "":
            data["sql_uri"] = None
        if data.get("plc_modbus_host") == "":
            data["plc_modbus_host"] = None
        if "pour_sequence" in data:
            data["pour_sequence"] = tuple(data["pour_sequence"])

        try:
            return cls(**data)
        except TypeError as exc:
            raise ValueError(f"{path} is missing a required key: {exc}") from exc
