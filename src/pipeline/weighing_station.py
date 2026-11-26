"""
src/pipeline/weighing_station.py

Orchestrates Station 1 end-to-end: the display reader (a custom-trained
CNN, see src/reading/display_reader.py) reads the scale's value every
frame, a stability gate requires most of the last several reads to
agree (within tolerance, not necessarily identical -- real readings
flicker frame to frame, see src/reading/stability_gate.py) before
trusting a value, and each
confirmed reading drives a small episode/batch state machine -- no
image-diff presence gate and no plate-color detection are involved
(this line has plain steel trays, and plate swaps happen too fast for
a frame-count-debounced gate to reliably segment).

Segmentation is OCR-driven instead: a plate is confirmed removed once
`removal_frames_required` consecutive reads are either the scale's
"UndFLo" status text OR a real number below `removal_weight_threshold`
(default 4.0). Earlier versions trusted "UndFLo" alone, on the premise
that the scale always shows it between plates -- real footage proved
that wrong: a fast swap sometimes skips straight to a low numeric
reading (0.0, or some other small residual value) without the display
ever showing "UndFLo" at all. Both signals are kept, not just the
numeric one: "UndFLo" is a precise, unambiguous text match with zero
risk of mistaking a real low reading for it, so there's no reason to
drop it just because it's no longer sufficient alone. Driven by the
load cell's own display either way, not by how fast a camera sees the
swap happen. After a PASS, stability detection is switched off
entirely and only re-armed by a removal signal, so the plate that just
passed can't be re-evaluated.

Separately, `weighing_band_tolerance` (wider than `tolerance`) decides
whether a reading is plausibly "this plate being weighed toward a
target" at all, before `tolerance` decides PASS/FAIL within that: e.g.
target 10.0, tolerance 0.5, weighing_band_tolerance 2.0 -> readings
8.0-12.0 count as an in-progress weighing of this target, but only
9.5-10.5 actually PASS. StationConfig guarantees
`removal_weight_threshold` sits below every target's weighing band, so
a reading can never be ambiguously both "being weighed" and "removed"
at once.

One episode is one plate's placement-to-removal lifecycle:
  - While the plate sits on the scale, every confirmed stable numeric
    reading that falls in some open target's weighing band is checked
    against `targets` (each a value + tolerance band, see
    StationConfig). A match within tolerance decides a PASS immediately
    and resolves the episode (batch counts update, stability detection
    stops), but the PASS event itself -- returned to the caller,
    displayed, snapshotted, logged -- is only published once the plate
    is removed, carrying the LAST in-tolerance read seen while it sat
    there (see `_pending_log`) -- further readings on the same plate are
    ignored (the operator is done, the plate just hasn't been lifted
    yet). A reading in the weighing band but outside tolerance is NOT
    logged -- the operator may still be adjusting/pouring, so nothing is
    recorded until either a matching reading arrives or the plate is
    removed.
  - Once the plate is confirmed removed (see above) without ever having
    PASSed, a FAIL is logged for that episode, using the last numeric
    reading seen and whichever target it was nearest to.

A batch is "two readings near 10.0 and two near 69.0, any order" (or
whatever `targets` configures) -- each target has its own required
`count`. Every PASS decrements its matched target's remaining count;
the PASS that brings every target's remaining count to zero is marked
`batch_complete=True` (the "four readings in sequence" success signal),
and the counts reset for the next batch. A reading matching a target
whose quota is already filled is not considered at all: only targets
with quota left are matched against, so it can't PASS, and if the plate
is removed unmatched the FAIL is logged against the nearest open target.
"""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import structlog

from src.calibration.station_calibration import StationCalibration
from src.config import StationConfig, TargetSpec
from src.pipeline.data_types import Decision, WeighingEvent, WeightReading
from src.reading.paddle_display_reader import PaddleDisplayReader
from src.reading.stability_gate import StabilityGate
from src.utils.mongo_client import MongoRepository
from src.utils.snapshot import FrameSnapshotWriter
from src.utils.sql_client import SQLRepository

if TYPE_CHECKING:
    # Import-time only (see from_config's own comment for why this
    # can't be a normal top-level import): DisplayReader pulls in
    # torch (via digit_classifier.py), which cannot coexist in the
    # same process as paddlepaddle-gpu on this machine (confirmed:
    # `import torch` then `import paddle` raises "generic_type: type
    # '_gpuDeviceProperties' is already registered!" -- both bundle
    # their own CUDA pybind11 bindings and collide). A plain CPU
    # `paddlepaddle` install doesn't hit this, only `paddlepaddle-gpu`
    # (see requirements.txt). Deferring the import means a run that
    # only ever selects ONE backend never loads the other's library at
    # all, so the conflict never has a chance to occur.
    from src.reading.display_reader import DisplayReader

log = structlog.get_logger(__name__)


class WeighingStationPipeline:
    def __init__(
        self,
        display_reader: DisplayReader | PaddleDisplayReader,
        stability_gate: StabilityGate,
        targets: tuple[TargetSpec, ...],
        tolerance: float,
        snapshot_writer: FrameSnapshotWriter | None = None,
        event_repository: MongoRepository | SQLRepository | None = None,
        removal_frames_required: int = 3,
        weighing_band_tolerance: float = 2.0,
        removal_weight_threshold: float = 4.0,
    ) -> None:
        """
        Args:
            display_reader: Reads the scale's display via OCR -- either
                backend (DisplayReader or PaddleDisplayReader, chosen
                by `from_config` via config.display_reader_backend)
                exposes the same read(frame) -> WeightReading contract.
            stability_gate: Requires most of the last several reads
                (numeric or non-numeric) to agree within tolerance
                before a reading is trusted.
            targets: Each target's value + tolerance-band match count
                required per batch (see StationConfig.targets). Must be
                non-empty and pairwise unambiguous (StationConfig
                already validates this).
            tolerance: Allowed absolute deviation from a target's
                value, shared by every target -- decides PASS/FAIL.
            snapshot_writer: If given, saves the full frame to disk for
                every PASS decision (audit evidence). None means no
                snapshots are written.
            event_repository: If given, every PASS and FAIL decision is
                written as a document/row -- either a MongoRepository
                or a SQLRepository, chosen by `from_config` via
                config's event_log_backend. A write failure is logged
                as a warning and never affects the returned
                WeighingEvent -- the audit log must never be able to
                disrupt the actual weighing decision.
            removal_frames_required: How many consecutive removal-signal
                reads (see module docstring) confirm the plate was
                taken off the scale. After a PASS, stability detection
                stays off until it fires, and it is what turns an
                unresolved episode into a FAIL.
            weighing_band_tolerance: Allowed absolute deviation from a
                target's value that still counts as "this plate is
                plausibly being weighed toward it" -- must be greater
                than `tolerance` (StationConfig validates this).
            removal_weight_threshold: Below this absolute weight, the
                scale is considered empty regardless of how close that
                is to any target (StationConfig validates it's below
                every target's weighing band, so the two checks can
                never both claim the same reading).
        """
        if removal_frames_required < 1:
            raise ValueError(f"removal_frames_required must be >= 1, got {removal_frames_required}")
        if weighing_band_tolerance <= tolerance:
            raise ValueError(f"weighing_band_tolerance must be > tolerance ({tolerance}), got {weighing_band_tolerance}")
        if removal_weight_threshold < 0:
            raise ValueError(f"removal_weight_threshold must be >= 0, got {removal_weight_threshold}")
        self.removal_frames_required = removal_frames_required
        self.weighing_band_tolerance = weighing_band_tolerance
        self.removal_weight_threshold = removal_weight_threshold
        self.display_reader = display_reader
        self.stability_gate = stability_gate
        self.targets = targets
        self.tolerance = tolerance
        self.snapshot_writer = snapshot_writer
        self.event_repository = event_repository

        self._batch_remaining: dict[float, int] = {t.value: t.count for t in targets}
        self._episode_active = False
        self._episode_had_pass = False
        self._last_episode_reading: WeightReading | None = None
        # False from a PASS until the plate is removed (a removal
        # signal seen removal_frames_required times in a row); stability
        # detection is skipped while False.
        self._armed = True
        self._removal_streak = 0
        # A PASS is decided the moment the reading is stable, but its
        # snapshot and event-log record are deferred: (event, latest
        # in-tolerance reading, its frame) until the reading first
        # leaves the target's band, so what gets logged is the LAST
        # in-tolerance value, not the one at the moment of decision.
        self._pending_log: tuple[WeighingEvent, WeightReading, np.ndarray] | None = None
        # Most recent OCR read, set on every processed frame regardless
        # of stability -- for visualization/debugging
        # (src/utils/annotator.py), not used in any decision logic here.
        self.last_reading: WeightReading | None = None

    @classmethod
    def from_config(cls, calibration: StationCalibration, config: StationConfig) -> WeighingStationPipeline:
        """Builds a pipeline from a saved StationCalibration and a
        StationConfig — every decision/control parameter comes from
        `config` (see config/station1_config.yaml), nothing is
        hardcoded here. Only `calibration.display_region` is used —
        the weighing region is no longer consulted by this pipeline
        (segmentation is OCR-driven, see module docstring), but stays
        part of calibration for the annotator's overlay box."""
        event_repository: MongoRepository | SQLRepository | None = None
        if config.event_log_backend == "mongo":
            event_repository = MongoRepository(config.mongo_uri, config.mongo_database, config.mongo_collection)
        elif config.event_log_backend == "sql":
            event_repository = SQLRepository(config.sql_uri, config.sql_table)
        display_reader: DisplayReader | PaddleDisplayReader
        if config.display_reader_backend == "paddleocr":
            display_reader = PaddleDisplayReader(display_region=calibration.display_region)
        else:
            # Imported here, not at module top -- see the TYPE_CHECKING
            # comment above. Keeping torch out of a paddleocr-backend
            # run (and paddle out of a cnn-backend run) is what avoids
            # the two libraries' CUDA bindings ever colliding.
            from src.reading.display_reader import DisplayReader

            display_reader = DisplayReader(display_region=calibration.display_region)
        return cls(
            display_reader=display_reader,
            stability_gate=StabilityGate(
                required_matches=config.required_matches,
                window_size=config.window_size,
                match_tolerance=config.tolerance,
            ),
            targets=config.targets,
            tolerance=config.tolerance,
            snapshot_writer=(
                FrameSnapshotWriter(config.snapshot_dir, prefix=config.snapshot_prefix)
                if config.snapshot_dir
                else None
            ),
            event_repository=event_repository,
            removal_frames_required=config.removal_frames_required,
            weighing_band_tolerance=config.weighing_band_tolerance,
            removal_weight_threshold=config.removal_weight_threshold,
        )

    @property
    def armed(self) -> bool:
        """False after a PASS until the plate is removed, i.e. while
        stability detection is switched off. For visualization."""
        return self._armed

    @property
    def plate_present(self) -> bool:
        """True whenever the latest read isn't a removal signal (see
        module docstring) -- an empty plate on the scale shows a low
        weight or "UndFLo", and only removing it triggers one of those.
        Purely visual (src/utils/annotator.py); not used in any
        decision."""
        return self.last_reading is not None and not self._is_removal_signal(self.last_reading)

    @property
    def episode_active(self) -> bool:
        """True while a plate is believed present -- from the first
        confirmed-stable numeric reading of this episode until the
        plate is confirmed removed. For visualization
        (src/utils/annotator.py)."""
        return self._episode_active

    @property
    def batch_remaining(self) -> dict[float, int]:
        """Remaining reading count needed per target to complete the
        current batch, e.g. {10.0: 1, 69.0: 2}. For visualization."""
        return dict(self._batch_remaining)

    def process_frame(self, frame: np.ndarray, timestamp: float | None = None) -> WeighingEvent | None:
        """
        Feeds one frame through the full Station 1 flow. Returns a
        WeighingEvent when a PASS is confirmed (reading landed within
        tolerance) or a FAIL is confirmed (plate removed without ever
        landing in tolerance); returns None while still waiting (OCR
        not yet stable, plate present but out of tolerance, or this
        episode already PASSed and the plate hasn't been removed).
        """
        reading = self.display_reader.read(frame)
        self.last_reading = reading

        self._removal_streak = self._removal_streak + 1 if self._is_removal_signal(reading) else 0
        self._track_pending_pass(reading, frame)
        if self._removal_streak >= self.removal_frames_required:
            return self._handle_plate_removed()

        if not self._armed:
            return None

        stable = self.stability_gate.submit(reading)
        if stable is None or stable.value is None:
            return None

        return self._handle_confirmed_value(stable, frame)

    def _track_pending_pass(self, reading: WeightReading, frame: np.ndarray) -> None:
        """While a PASS awaits publication: remember each read within
        tolerance of its target as the latest candidate. Out-of-band
        reads (OCR glitches, wobble) are ignored rather than ending the
        tracking -- on real footage the display often returns to the
        band a few frames after a glitch -- so the PASS is only
        published when the plate is removed (see _handle_plate_removed)."""
        if self._pending_log is None:
            return
        event = self._pending_log[0]
        if reading.value is not None and abs(reading.value - event.target) <= self.tolerance:
            self._pending_log = (event, reading, frame.copy())

    def flush_pending_log(self) -> WeighingEvent | None:
        """Finishes the last PASS: returns it carrying the last
        in-tolerance reading seen (and its timestamp), after saving the
        snapshot and writing the event-log record for that same reading.
        Called when the plate is removed; also call it at end of
        stream so a run that ends mid-plate (video EOF, Ctrl+C) doesn't
        drop the PASS. Returns None if no PASS is pending."""
        if self._pending_log is None:
            return None
        event, last, frame = self._pending_log
        self._pending_log = None
        event = dataclasses.replace(event, reading=last, timestamp=last.timestamp)
        if self.snapshot_writer is not None:
            event.snapshot_path = self.snapshot_writer.save(frame, event.timestamp)
        log.info("weighing_station.pass_published", value=last.value, target=event.target)
        self._log_event(event)
        return event

    @staticmethod
    def _is_undflo(reading: WeightReading) -> bool:
        """The scale's "plate removed" status text. A garbled
        non-numeric read (value None but different text) is not it."""
        return reading.raw_text is not None and reading.raw_text.strip().lower() == "undflo"

    def _is_removal_signal(self, reading: WeightReading) -> bool:
        """A reading counts toward the plate-removed streak if EITHER
        the display is showing its literal "UndFLo" status text, or
        it's a real number below removal_weight_threshold -- "UndFLo"
        isn't always shown during a fast plate swap (see module
        docstring), so a low numeric reading is an equally valid
        removal signal on its own, not just a fallback for when OCR
        garbles the text. An arbitrary unparseable misread that's
        neither of these (value is None but raw_text isn't "UndFLo")
        does NOT count -- a momentary OCR glitch shouldn't look like a
        removal."""
        if self._is_undflo(reading):
            return True
        return reading.value is not None and abs(reading.value) < self.removal_weight_threshold

    def _handle_plate_removed(self) -> WeighingEvent | None:
        """A removal signal was read `removal_frames_required` times in
        a row: the plate is gone. If this episode never PASSed, that's
        a FAIL -- logged now, using the last numeric reading seen and
        whichever target it was nearest to. Either way, re-arms
        stability detection for the next plate."""
        event = self.flush_pending_log()
        if event is None and self._episode_active and not self._episode_had_pass and self._last_episode_reading is not None:
            last = self._last_episode_reading
            nearest = self._nearest_target(last.value)
            event = WeighingEvent(
                decision=Decision.FAIL,
                reading=last,
                target=nearest.value,
                tolerance=self.tolerance,
                timestamp=last.timestamp,
                reason=self._fail_reason(last.value, nearest.value),
            )
            log.info("weighing_station.decision", decision="FAIL", value=last.value, target=nearest.value)
            self._log_event(event)

        self._episode_active = False
        self._episode_had_pass = False
        self._last_episode_reading = None
        self._armed = True
        self._removal_streak = 0
        self.stability_gate.reset()
        return event

    def _handle_confirmed_value(self, stable: WeightReading, frame: np.ndarray) -> WeighingEvent | None:
        """`stable` is any confirmed-stable NUMERIC reading (never
        None). episode_active/_last_episode_reading are only marked
        once `stable` actually lands in some open target's weighing
        band -- that's what "the plate is present" means here; a
        reading nowhere near any target (idle noise between plates, or
        a wild misread) must never be mistaken for a real episode."""
        if self._episode_had_pass:
            # Already resolved this episode -- ignore further plateaus
            # on the same plate (it just hasn't been lifted off yet).
            return None

        target = self._target_in_weighing_band(stable.value)
        if target is None:
            # Not within any open target's weighing band -- the
            # operator may still be adjusting/pouring, or this reading
            # just doesn't belong to any target yet. Nothing logged
            # until it either lands in tolerance or the plate is
            # removed.
            return None

        self._episode_active = True
        self._last_episode_reading = stable

        if abs(stable.value - target.value) > self.tolerance:
            # In the weighing band but not yet within PASS tolerance --
            # same reasoning as above.
            return None

        self._episode_had_pass = True
        # Stop stability detection until a removal signal shows the plate is gone.
        self._armed = False
        self.stability_gate.reset()
        self._batch_remaining[target.value] -= 1
        batch_complete = all(count <= 0 for count in self._batch_remaining.values())

        event = WeighingEvent(
            decision=Decision.PASS,
            reading=stable,
            target=target.value,
            tolerance=self.tolerance,
            timestamp=stable.timestamp,
            batch_complete=batch_complete,
        )
        log.info(
            "weighing_station.decision",
            decision="PASS",
            value=stable.value,
            target=target.value,
            batch_complete=batch_complete,
        )

        self._pending_log = (event, stable, frame.copy())

        if batch_complete:
            self._batch_remaining = {t.value: t.count for t in self.targets}

        # The decision is made, but the PASS is published (returned,
        # displayed, logged) only once the last in-tolerance read is
        # known -- see _track_pending_pass.
        return None

    def _open_targets(self) -> list[TargetSpec]:
        """Targets whose quota in the current batch isn't filled yet. A
        completed batch resets immediately, so this is never empty."""
        return [t for t in self.targets if self._batch_remaining[t.value] > 0]

    def _target_in_weighing_band(self, value: float) -> TargetSpec | None:
        """The one OPEN target whose WEIGHING band (value +/-
        weighing_band_tolerance) contains `value`, or None -- wider
        than the PASS tolerance band (see module docstring): this
        decides whether a reading plausibly belongs to an in-progress
        weighing of some target at all, before _handle_confirmed_value
        checks whether it's actually close enough to PASS. A target
        whose quota is already filled is not a candidate at all: with
        10.0 done, a 9.8 must not count toward it -- it is far more
        likely a misread of a 69.x plate than a third 10.0 plate.
        StationConfig guarantees weighing bands across different open
        targets never overlap, so at most one can match."""
        for target in self._open_targets():
            if abs(value - target.value) <= self.weighing_band_tolerance:
                return target
        return None

    def _nearest_target(self, value: float) -> TargetSpec:
        """Nearest OPEN target -- the one this plate was expected to hit."""
        return min(self._open_targets(), key=lambda t: abs(t.value - value))

    def _log_event(self, event: WeighingEvent) -> None:
        """Writes `event` to whichever event_repository is configured
        (Mongo or SQL) — both PASS and FAIL. Never raises: a database
        outage must not be able to take down the weighing decision
        loop, which is the safety-critical path."""
        if self.event_repository is None:
            return
        document = {
            "decision": event.decision.value,
            "timestamp": event.timestamp,
            "detected_weight": event.reading.value,
            "weight_detection_confidence": event.reading.confidence,
            "target_weight": event.target,
            "tolerance": event.tolerance,
            "reason": event.reason,
            "batch_complete": event.batch_complete,
            "snapshot_path": str(event.snapshot_path) if event.snapshot_path else None,
        }
        try:
            self.event_repository.insert_one(document)
        except Exception:
            log.warning("weighing_station.event_log_write_failed", decision=event.decision.value, exc_info=True)

    def _fail_reason(self, value: float | None, target_weight: float) -> str:
        if value is None:
            return "OCR could not read the display"
        return f"plate removed with reading {value} outside tolerance of nearest target {target_weight}"
