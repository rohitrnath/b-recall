"""IoU tracker + embedding de-duplication.

Adapted conceptually from qdrant-glasses ObjectTracker.kt: detection<->track pairs of the
same label are claimed globally best-first by IoU, a track is 'confirmed' after N
sightings and is embedded at most once (dedup)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from b_recall.vision.detector import Detection, iou


@dataclass
class Track:
    track_id: int
    label: str
    box: tuple
    sightings: int
    last_seen: int
    conf: float
    embedded: bool = False


class IoUTracker:
    def __init__(self, confirm_sightings: int = 2, iou_threshold: float = 0.4, max_missed: int = 15):
        self.confirm, self.iou_thr, self.max_missed = confirm_sightings, iou_threshold, max_missed
        self.tracks: list[Track] = []
        self._next = 1
        self.tick = 0

    def update(self, dets: list[Detection]) -> list[Track]:
        self.tick += 1
        cands = []
        for di, d in enumerate(dets):
            for ti, t in enumerate(self.tracks):
                if t.label == d.label:
                    s = iou(t.box, d.box)
                    if s >= self.iou_thr:
                        cands.append((s, di, ti))
        cands.sort(reverse=True)
        cd, ct = set(), set()
        for s, di, ti in cands:
            if di in cd or ti in ct:
                continue
            cd.add(di); ct.add(ti)
            t = self.tracks[ti]
            t.box, t.sightings, t.last_seen, t.conf = dets[di].box, t.sightings + 1, self.tick, dets[di].score
        for di, d in enumerate(dets):
            if di not in cd:
                self.tracks.append(Track(self._next, d.label, d.box, 1, self.tick, d.score))
                self._next += 1
        self.tracks = [t for t in self.tracks if self.tick - t.last_seen <= self.max_missed]
        return list(self.tracks)

    def confirmed_unembedded(self) -> list[Track]:
        return [t for t in self.tracks if t.sightings >= self.confirm and not t.embedded]

    def mark_embedded(self, track_id: int) -> None:
        for t in self.tracks:
            if t.track_id == track_id:
                t.embedded = True


def dedup_embeddings(vecs: list[np.ndarray], max_cos: float = 0.97) -> list[int]:
    """Greedy selection of mutually-distinct vectors (cos < max_cos). Returns kept indices."""
    kept: list[int] = []
    for i, v in enumerate(vecs):
        if all(float(np.dot(v, vecs[j])) < max_cos for j in kept):
            kept.append(i)
    return kept
