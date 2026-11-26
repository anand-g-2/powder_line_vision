"""
src/detection/plate_tracker.py

Station 2 always has TWO plates in frame per pour event -- one per hand.
Box-to-track association and track lifecycle (surviving brief occlusion,
suppressing one-off false detections) are delegated to `boxmot`'s
ByteTrack, pinned at 19.0.0 (a proven configuration already used
elsewhere: it has a real Kalman-filter motion model, so an occluded
track's position keeps advancing based on its estimated velocity
instead of freezing at its last seen box, and a `min_hits` confirmation
scheme means a single spurious detection never gets emitted as a track
at all -- both verified empirically against this exact confidence-score
/occlusion-during-motion combination before adopting it here). A
hand-rolled IoU-only tracker (this module's previous version) has
neither: it matches purely against a track's frozen last position, so a
plate that's both occluded AND still moving/rotating (exactly what
happens mid-pour) loses its identity, and any detection above the
confidence threshold instantly becomes a "real" track with no
probation period.

What THIS module still owns, layered on top of whatever track_id
ByteTrack assigns:

1. Settling each track's COLOUR by majority vote over its last
   `vote_window` MATCHED detections (design proposal §5.2) instead of
   trusting any one frame. Only frames where boxmot actually paired a
   real detection to this track cast a vote -- a frame where boxmot is
   only Kalman-predicting through occlusion doesn't (there's no fresh
   colour reading to trust that frame).

2. Deciding whether the plate has actually been TILTED to pour, not
   just sat in the pour zone. There's no rotation signal available (the
   detector only gives axis-aligned boxes), so this is inferred from
   how the box's SHAPE changes: a round plate/cap viewed face-on has
   one aspect ratio (height/width); rotated ~90° to pour, the visible
   box collapses toward a narrow rectangle, a very different ratio --
   regardless of where in frame it happens to be. The track's
   first-seen ratio becomes its `baseline_aspect_ratio`; once the
   current ratio has changed from it by at least
   `tilt_aspect_ratio_factor`-fold (either direction -- narrower or
   wider), the plate is considered tilted.

   An earlier version of this instead watched the box's CENTRE move
   (a technique adapted from direction-of-travel gating in a related
   project) and confirmed tilt once that movement's direction swung
   90° from however it first started. That measures TRANSLATION, and
   real pour footage showed why that's the wrong proxy here: these
   plates are rotated roughly about their OWN centre (a wrist twist),
   not swung over an edge, so the box barely translates even while
   visibly, dramatically rotating -- confirmed against a real recorded
   pour, where one plate's centroid-swing angle topped out around 53°
   (never confirming) despite the plate being fully tilted and pouring
   on camera, while its aspect ratio changed by a factor of ~3-4x over
   the same span. Shape collapse doesn't care where the rotation pivot
   is; centre-of-mass drift does.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from boxmot.trackers import ByteTrack

from src.detection.plate_detector import PlateDetection

Bbox = tuple[float, float, float, float]

# boxmot's `dets` array only needs a numeric class id, not a name -- the
# real colour is recovered afterward via each output row's det_ind,
# looked up straight from the input PlateDetection. Tracking itself
# doesn't need to distinguish blue_plate from bare_plate; a single
# placeholder class keeps ByteTrack's (optional) per-class splitting
# out of the way entirely.
_PLACEHOLDER_CLASS_ID = 0.0


def _aspect_ratio(bbox: Bbox) -> float:
    """height / width of a box, or 0.0 for a degenerate (zero-area) box."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return h / w if w > 0 else 0.0


def _shape_change_factor(baseline_ratio: float, current_ratio: float) -> float:
    """Symmetric measure of how many-fold an aspect ratio has changed
    from `baseline_ratio` -- 1.0 means unchanged; 3.0 means the ratio
    is now (or was) three times as tall-relative-to-wide, regardless of
    which direction the change went. Returns 1.0 (no-op) if either
    ratio is non-positive (a degenerate box)."""
    if baseline_ratio <= 0.0 or current_ratio <= 0.0:
        return 1.0
    ratio = current_ratio / baseline_ratio
    return max(ratio, 1.0 / ratio)


@dataclass
class PlateTrack:
    track_id: int
    votes: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=8))
    last_bbox: Bbox | None = None
    # Tilt-detection state -- see module docstring. `baseline_aspect_ratio`
    # (height/width) is set once, on this track's first appearance, and
    # never changes. `tilt_confirmed` is STICKY: once the current ratio
    # has diverged from baseline by `tilt_aspect_ratio_factor`-fold, it
    # stays True for the rest of this track's life (a plate that's
    # finished tipping and settled back shouldn't "un-tilt").
    baseline_aspect_ratio: float | None = None
    tilt_confirmed: bool = False

    @property
    def majority_class(self) -> str | None:
        """The class name with the most votes in the current window,
        or None if this track has never had a vote."""
        if not self.votes:
            return None
        counts = Counter(class_name for class_name, _ in self.votes)
        return counts.most_common(1)[0][0]

    @property
    def majority_confidence(self) -> float | None:
        """Average confidence of the votes that agree with
        `majority_class`, or None if there are no votes yet."""
        majority = self.majority_class
        if majority is None:
            return None
        matching = [confidence for class_name, confidence in self.votes if class_name == majority]
        return sum(matching) / len(matching)


class PlateTracker:
    def __init__(
        self,
        vote_window: int = 8,
        tilt_aspect_ratio_factor: float = 1.8,
        frame_rate: int = 30,
        track_thresh: float = 0.45,
        match_thresh: float = 0.8,
        track_buffer: int = 25,
        min_hits: int = 3,
    ) -> None:
        """
        Args:
            vote_window: Number of recent MATCHED detections a track's
                colour vote is taken over.
            tilt_aspect_ratio_factor: How many-fold (>1.0) a track's
                box aspect ratio (height/width) must have changed from
                its first-seen value before it's considered tilted --
                symmetric, so either a narrower or a wider collapse
                counts.
            frame_rate: Actual frames-per-second of the video/camera
                feed -- ByteTrack scales its occlusion-tolerance buffer
                by this, so an inaccurate value under- or over-estimates
                how long (in real time) a lost track is kept alive.
            track_thresh: Minimum detection confidence ByteTrack itself
                requires for a "high-confidence" association pass.
            match_thresh: Association distance threshold (as 1 - IoU) --
                higher tolerates more positional drift/occlusion when
                matching a detection back to an existing track.
            track_buffer: How many frames (scaled by `frame_rate`) a
                track survives with no matching detection before it's
                dropped -- ByteTrack's Kalman filter keeps predicting
                its position for this long, bridging occlusion.
            min_hits: Consecutive matched detections required before a
                new track is emitted at all -- a one-off false positive
                that never repeats simply never surfaces as a track.
        """
        self.vote_window = vote_window
        self.tilt_aspect_ratio_factor = tilt_aspect_ratio_factor
        self._byte_track = ByteTrack(
            track_thresh=track_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
            frame_rate=frame_rate,
            min_hits=min_hits,
        )
        self._track_state: dict[int, PlateTrack] = {}

    @property
    def tracks(self) -> list[PlateTrack]:
        """All currently active (ByteTrack-confirmed) tracks (0-2 in
        normal operation), as of the last `update()` call."""
        return list(self._track_state.values())

    def update(self, detections: list[PlateDetection], frame: np.ndarray) -> list[PlateTrack]:
        """
        Feeds one frame's detections (possibly empty) and the frame
        image itself (ByteTrack's API requires it, for frame
        dimensions -- it isn't otherwise inspected; ByteTrack has no
        appearance/ReID model). Returns the list of tracks ByteTrack
        currently considers confirmed and active -- a track only
        appears here once it's cleared `min_hits`, and keeps appearing
        (Kalman-predicted) through a gap of up to `track_buffer` frames
        with no matching detection.
        """
        det_array = self._to_det_array(detections)
        result = self._byte_track.update(det_array, frame)

        active_ids: set[int] = set()
        tracks_out: list[PlateTrack] = []

        for i in range(len(result)):
            track_id = int(result.id[i])
            det_idx = int(result.det_ind[i])

            track = self._track_state.get(track_id)
            if track is None:
                track = PlateTrack(track_id=track_id, votes=deque(maxlen=self.vote_window))
                self._track_state[track_id] = track

            if 0 <= det_idx < len(detections):
                # A real detection was matched to this track this frame
                # -- cast a colour vote, and use ITS bbox (not
                # ByteTrack's Kalman-SMOOTHED estimate) for position:
                # the smoothed estimate blends the predicted and
                # observed position, which lags behind a genuine abrupt
                # direction change (exactly what a tilt is) for several
                # frames -- responsiveness matters more than smoothness
                # here. The predicted box is only what we've got during
                # an actual occlusion gap (no fresh detection at all),
                # which is the case below falls through to.
                detection = detections[det_idx]
                track.votes.append((detection.class_name, detection.confidence))
                bbox: Bbox = detection.bbox
            else:
                bbox = tuple(float(v) for v in result.xyxy[i])

            track.last_bbox = bbox
            self._update_tilt_state(track, bbox)

            active_ids.add(track_id)
            tracks_out.append(track)

        # Drop internal state for any track ByteTrack itself is no
        # longer reporting (expired past its own track_buffer, or never
        # cleared min_hits) -- lifecycle is entirely its call now.
        for track_id in list(self._track_state):
            if track_id not in active_ids:
                del self._track_state[track_id]

        return tracks_out

    @staticmethod
    def _to_det_array(detections: list[PlateDetection]) -> np.ndarray:
        if not detections:
            return np.empty((0, 6), dtype=np.float32)
        return np.array(
            [[*detection.bbox, detection.confidence, _PLACEHOLDER_CLASS_ID] for detection in detections],
            dtype=np.float32,
        )

    def _update_tilt_state(self, track: PlateTrack, bbox: Bbox) -> None:
        if track.tilt_confirmed:
            return

        current_ratio = _aspect_ratio(bbox)
        if current_ratio <= 0.0:
            return  # degenerate box -- nothing trustworthy to compare

        if track.baseline_aspect_ratio is None:
            track.baseline_aspect_ratio = current_ratio
            return

        change = _shape_change_factor(track.baseline_aspect_ratio, current_ratio)
        if change >= self.tilt_aspect_ratio_factor:
            track.tilt_confirmed = True

    def reset(self) -> None:
        """Drops every active track and resets ByteTrack's own internal
        state (track_id counter included -- unlike the previous
        hand-rolled tracker, ByteTrack owns id assignment, so a reset
        can reuse ids ByteTrack has already retired)."""
        self._track_state = {}
        if hasattr(self._byte_track, "reset"):
            self._byte_track.reset()
