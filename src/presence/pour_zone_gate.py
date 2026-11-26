"""
src/presence/pour_zone_gate.py

Confirms a pour is under way, not just that plates are visible
somewhere in frame (design proposal §5.3, refined: a pour always
involves exactly TWO plates poured together, one per hand). The
detector itself now only ever sees a crop of this same pour-zone
region (src/pipeline/pour_sequence_station.py._detect_in_pour_zone),
so a track's bbox centre is already inside `pour_zone` by construction
in the normal case -- this gate's real job is the DWELL requirement: a
PAIR of tracked plates only counts as "at the inlet together" once
EXACTLY two tracks have had their bbox centres CONTINUOUSLY inside
that zone for at least `min_dwell_seconds`. The membership check
itself is kept (rather than assumed) because a box can still be
clipped at the crop's edge as a plate enters/leaves, or a calibration
can be replayed against a different frame size than it was captured
against (see `_detect_in_pour_zone`'s own clipping) -- either can push
a bbox centre just outside the nominal zone for a frame or two.

Zero, one, or three-or-more tracks currently inside the zone never
confirms -- this station always expects exactly two. Dwell is keyed by
the SET of the two qualifying track_ids, so a different pair (or the
same track_id combined with a different partner) restarts the timer,
and a pair nudged briefly outside the zone and back must restart too --
matching plates genuinely paused at the inlet together rather than one
plate passing through on its own. Whether the two plates that dwelled
together actually match in colour, or actually tilted enough to count
as a real pour, is NOT this gate's job -- see
src/pipeline/pour_sequence_station.py, which checks both once this gate
confirms the pair is here.
"""
from __future__ import annotations

from src.calibration.station_calibration import Region
from src.detection.plate_tracker import PlateTrack

Bbox = tuple[float, float, float, float]
PairKey = frozenset[int]


def _center_in_region(bbox: Bbox, region: Region) -> bool:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rx, ry, rw, rh = region
    return rx <= cx <= rx + rw and ry <= cy <= ry + rh


class PourZoneGate:
    def __init__(self, pour_zone: Region, min_dwell_seconds: float = 1.0) -> None:
        """
        Args:
            pour_zone: Calibrated (x, y, w, h) region near the
                machine's inlet.
            min_dwell_seconds: How long EXACTLY two tracks' bbox centres
                must stay continuously inside `pour_zone`, together,
                before they count as a pour-ready pair.
        """
        self.pour_zone = pour_zone
        self.min_dwell_seconds = min_dwell_seconds
        self._dwell_pair_key: PairKey | None = None
        self._dwell_start_timestamp: float | None = None

    def update(self, tracks: list[PlateTrack], timestamp: float) -> tuple[PlateTrack, PlateTrack] | None:
        """
        Returns the confirmed pair of tracks (sorted by track_id), once
        exactly two of `tracks` have had their bbox centres continuously
        inside the pour zone, TOGETHER, for >= min_dwell_seconds as of
        `timestamp`. Returns None otherwise -- including while the
        dwell is still building up, or the pair changes mid-dwell.

        Like RegionChangeGate.is_open, this reports current physical
        state -- it keeps returning the same confirmed pair for every
        subsequent frame the dwell is still satisfied; a caller that
        only wants the rising edge tracks that itself.
        """
        inside = [t for t in tracks if t.last_bbox is not None and _center_in_region(t.last_bbox, self.pour_zone)]

        if len(inside) != 2:
            self._dwell_pair_key = None
            self._dwell_start_timestamp = None
            return None

        inside.sort(key=lambda t: t.track_id)
        pair_key: PairKey = frozenset(t.track_id for t in inside)

        if pair_key != self._dwell_pair_key:
            self._dwell_pair_key = pair_key
            self._dwell_start_timestamp = timestamp

        if (timestamp - self._dwell_start_timestamp) >= self.min_dwell_seconds:
            return (inside[0], inside[1])
        return None

    def reset(self) -> None:
        """Clears dwell-tracking state."""
        self._dwell_pair_key = None
        self._dwell_start_timestamp = None
