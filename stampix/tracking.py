"""Track bookkeeping on top of the tracker IDs (ByteTrack / DeepSORT style).

The original prototype divided the unique-ID count by two to hide ID switches.
Here a track ID only counts as a *unique person* after it has been seen in
``min_hits`` frames, which filters the short-lived IDs that ID switches and
false positives create, without a magic constant.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field


@dataclass
class Track:
    track_id: int
    first_frame: int
    last_frame: int
    hits: int = 0
    history: deque = field(default_factory=deque)  # (t, x, y)

    @property
    def position(self) -> tuple[float, float]:
        _, x, y = self.history[-1]
        return x, y


class TrackRegistry:
    def __init__(self, min_hits: int = 5, trail_length: int = 20, max_age_frames: int = 60):
        if min_hits < 1:
            raise ValueError("min_hits must be >= 1")
        self.min_hits = min_hits
        self.trail_length = trail_length
        self.max_age_frames = max_age_frames
        self.tracks: dict[int, Track] = {}
        self._confirmed: set[int] = set()
        self.current_ids: set[int] = set()
        self.frame_idx = -1

    def update(self, t: float, ids: Iterable[int], centers: Iterable[Sequence[float]]) -> None:
        """Register one frame of tracked detections at time ``t`` (seconds)."""
        self.frame_idx += 1
        self.current_ids = set()
        for tid, (x, y) in zip(ids, centers):
            tid = int(tid)
            track = self.tracks.get(tid)
            if track is None:
                track = Track(tid, self.frame_idx, self.frame_idx, history=deque(maxlen=self.trail_length))
                self.tracks[tid] = track
            track.last_frame = self.frame_idx
            track.hits += 1
            track.history.append((float(t), float(x), float(y)))
            self.current_ids.add(tid)
            if track.hits >= self.min_hits:
                self._confirmed.add(tid)
        self._prune()

    def _prune(self) -> None:
        stale = [tid for tid, tr in self.tracks.items() if self.frame_idx - tr.last_frame > self.max_age_frames]
        for tid in stale:
            del self.tracks[tid]

    @property
    def unique_count(self) -> int:
        """Distinct confirmed people seen so far (``set`` of confirmed IDs)."""
        return len(self._confirmed)

    @property
    def current_count(self) -> int:
        return len(self.current_ids)

    def active_tracks(self) -> list[Track]:
        return [self.tracks[t] for t in sorted(self.current_ids) if t in self.tracks]

    def reset(self) -> None:
        self.tracks.clear()
        self._confirmed.clear()
        self.current_ids.clear()
        self.frame_idx = -1
