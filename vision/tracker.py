"""Follow faces from one video frame to the next.

Boxes that overlap a lot (IoU) in consecutive frames are treated as the same
face and keep the same track id. That lets the live mode:
  * steady the name shown (majority vote over the last few frames), and
  * know that all crops of one unknown face belong to the same person.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field


def iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    id: int
    box: tuple
    missed: int = 0
    names: deque = field(default_factory=lambda: deque(maxlen=8))


class FaceTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 10):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, boxes: list) -> list[int]:
        ids: list[int | None] = [None] * len(boxes)
        pairs = sorted(
            ((iou(t.box, b), tid, i) for tid, t in self.tracks.items() for i, b in enumerate(boxes)),
            reverse=True,
        )
        used_tracks: set[int] = set()
        for score, tid, i in pairs:
            if score < self.iou_threshold:
                break
            if tid in used_tracks or ids[i] is not None:
                continue
            ids[i] = tid
            used_tracks.add(tid)
            self.tracks[tid].box = tuple(boxes[i][:4])
            self.tracks[tid].missed = 0
        for i, b in enumerate(boxes):
            if ids[i] is None:
                tid = self._next_id
                self._next_id += 1
                self.tracks[tid] = Track(tid, tuple(b[:4]))
                ids[i] = tid
                used_tracks.add(tid)
        for tid in list(self.tracks):
            if tid not in used_tracks:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > self.max_missed:
                    del self.tracks[tid]
        return ids  # type: ignore[return-value]

    def vote(self, track_id: int, name: str) -> str:
        """Most common name for this track over the last few frames."""
        track = self.tracks.get(track_id)
        if track is None:
            return name
        track.names.append(name)
        counts = Counter(track.names)
        best = max(counts.values())
        for candidate in reversed(track.names):  # ties go to the most recent name
            if counts[candidate] == best:
                return candidate
        return name
