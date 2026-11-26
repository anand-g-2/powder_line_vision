"""
src/utils/plc_modbus_output.py

Sends Station 2's OK/NC result to the client's PLC over Modbus TCP, so
the PLC can control the machine from it. The Pi is the Modbus CLIENT:
it writes three consecutive holding registers on the PLC (the Modbus
server), starting at `start_register`:

    start_register + 0   status     0 = undecided (mould in progress, or
                                        NC just reset by the operator)
                                    1 = OK  (blue then red)
                                    2 = NC  (wrong order / red too late)
    start_register + 1   heartbeat  +1 on every processed frame, wraps
                                    at 65535 -> 0
    start_register + 2   cycle      the current mould cycle number,
                                    wraps at 65535 -> 0

Status follows PourSequenceStationPipeline.decision exactly: an NC stays
2 until the operator resets it from the webapp popup.

THE PLC MUST WATCH THE HEARTBEAT. It only changes while the vision loop
is actually processing frames, so a crashed or stopped program, a dead
camera, a pulled cable or a powered-off Pi all look the same to the PLC:
the heartbeat stops changing (and `status` keeps its last value). The
PLC should treat "heartbeat unchanged for ~2 s" as NC.

Writes happen on a background thread -- immediately when the status
changes, and every `write_interval_seconds` otherwise -- so a slow or
unreachable PLC can never stall frame processing. Connection failures
are logged once when they start and once when they recover, not every
attempt; the thread keeps reconnecting on its own.

Enabled from config/station2_config.yaml's plc_output_enabled (off by
default) -- see that file's "PLC output" section.
"""
from __future__ import annotations

import logging
import threading

import structlog

from src.pipeline.data_types import Decision

log = structlog.get_logger(__name__)

STATUS_UNDECIDED = 0
STATUS_OK = 1
STATUS_NC = 2

_STATUS_FOR_DECISION = {None: STATUS_UNDECIDED, Decision.PASS: STATUS_OK, Decision.FAIL: STATUS_NC}


class PlcModbusOutput:
    def __init__(
        self,
        host: str,
        port: int = 502,
        unit_id: int = 1,
        start_register: int = 0,
        write_interval_seconds: float = 0.2,
        timeout_seconds: float = 1.0,
    ) -> None:
        """
        Args:
            host: The PLC's IP address or hostname.
            port: Modbus TCP port on the PLC (502 is the standard).
            unit_id: Modbus unit/slave id the PLC answers to.
            start_register: Address of the first of the three holding
                registers (0-based, as sent on the wire -- a PLC manual
                listing "40001" usually means address 0).
            write_interval_seconds: How often the registers are rewritten
                when nothing changed -- sets how fresh the heartbeat is.
            timeout_seconds: How long one write/connect may take before
                it counts as failed.
        """
        # Imported here so a station with the PLC output disabled
        # doesn't need pymodbus installed at all.
        from pymodbus.client import ModbusTcpClient

        # pymodbus logs every failed connect itself; this module already
        # reports outages (once per outage), so keep pymodbus quiet.
        logging.getLogger("pymodbus").setLevel(logging.CRITICAL)

        self.host = host
        self.port = port
        self.unit_id = unit_id
        self.start_register = start_register
        self.write_interval_seconds = write_interval_seconds
        self._client = ModbusTcpClient(host, port=port, timeout=timeout_seconds, retries=0)

        self._lock = threading.Lock()
        self._status = STATUS_UNDECIDED
        self._heartbeat = 0
        self._cycle = 0
        self._failing = False
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="plc-modbus-output", daemon=True)
        self._thread.start()
        log.info("plc_modbus_output.started", host=host, port=port, unit_id=unit_id, start_register=start_register)

    @classmethod
    def from_config(cls, config) -> PlcModbusOutput:
        """Builds the output from a PourSequenceConfig's plc_* fields."""
        return cls(
            host=config.plc_modbus_host,
            port=config.plc_modbus_port,
            unit_id=config.plc_modbus_unit_id,
            start_register=config.plc_modbus_start_register,
            write_interval_seconds=config.plc_modbus_write_interval_seconds,
            timeout_seconds=config.plc_modbus_timeout_seconds,
        )

    def update(self, decision: Decision | None, cycle_number: int) -> None:
        """Call once per processed frame with the pipeline's current
        decision and cycle number. Never blocks on the network."""
        status = _STATUS_FOR_DECISION[decision]
        with self._lock:
            changed = status != self._status
            self._status = status
            self._heartbeat = (self._heartbeat + 1) & 0xFFFF
            self._cycle = cycle_number & 0xFFFF
        if changed:
            self._wake.set()

    def close(self) -> None:
        """Stops the write thread and closes the connection. The PLC
        sees the heartbeat stop changing."""
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=5.0)
        self._client.close()
        log.info("plc_modbus_output.stopped")

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(self.write_interval_seconds)
            self._wake.clear()
            if self._stop.is_set():
                break
            with self._lock:
                values = [self._status, self._heartbeat, self._cycle]
            self._write(values)

    def _write(self, values: list[int]) -> None:
        try:
            if not self._client.connected and not self._client.connect():
                self._report_failure("connect failed")
                return
            response = self._client.write_registers(self.start_register, values, slave=self.unit_id)
            if response.isError():
                self._report_failure(f"PLC rejected the write: {response}")
                return
        except Exception as exc:
            # A dropped connection: close it so the next write reconnects.
            self._client.close()
            self._report_failure(f"{type(exc).__name__}: {exc}")
            return
        if self._failing:
            self._failing = False
            log.info("plc_modbus_output.recovered", host=self.host)

    def _report_failure(self, reason: str) -> None:
        if not self._failing:
            self._failing = True
            log.warning("plc_modbus_output.write_failed", host=self.host, port=self.port, reason=reason)
