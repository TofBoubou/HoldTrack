"""What is known about a video, frame by frame: its tracks, its detections, the objects of SAM 3."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..steps.camera_motion import transport

READINGS = ("rf_2xl", "rf_2xl_1280", "rf_2xl_mirrored", "rf_large", "yolox")
LEAST_SCORE = dict(zip(READINGS, (0.1, 0.1, 0.1, 0.1, 0.05)))
PASSES = ("native", "exclusive", "guarded", "backward")
SAME_DETECTION = 0.6  # IoU of two readings of one person
NEVER = 9999


def iou(a, b):
    """IoU of every box of `a` with every box of `b`, as x1, y1, x2, y2."""
    width = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    height = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    both = width.clip(0) * height.clip(0)
    size = [(x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]) for x in (a, b)]
    union = size[0][:, None] + size[1][None] - both
    return np.where(union > 0, both / np.maximum(union, 1e-12), 0)


def area(boxes):
    width = np.maximum(0, boxes[..., 2] - boxes[..., 0])
    return width * np.maximum(0, boxes[..., 3] - boxes[..., 1])


def inside(a, b):
    """Share of each box of `a` that lies in each box of `b`."""
    width = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    height = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return width.clip(0) * height.clip(0) / np.maximum(area(a)[:, None], 1e-9)


def covered(boxes, others, columns=8, rows=16):
    """Share of each box under the union of the other boxes, and under those that stand in front
    of it, whose lower edge is lower."""
    if not len(others):
        return np.zeros(len(boxes)), np.zeros(len(boxes))
    u, v = (np.arange(columns) + 0.5) / columns, (np.arange(rows) + 0.5) / rows
    x = boxes[:, 0:1] + u * (boxes[:, 2] - boxes[:, 0])[:, None]
    y = boxes[:, 1:2] + v * (boxes[:, 3] - boxes[:, 1])[:, None]
    in_x = (x[:, :, None] >= others[None, None, :, 0]) & (x[:, :, None] <= others[None, None, :, 2])
    in_y = (y[:, :, None] >= others[None, None, :, 1]) & (y[:, :, None] <= others[None, None, :, 3])
    under = in_x[:, :, None, :] & in_y[:, None, :, :]
    front = others[None, :, 3] > boxes[:, 3:4]
    return (
        under.any(-1).mean((1, 2)),
        (under & front[:, None, None, :]).any(-1).mean((1, 2)),
    )


def carry(motion, source, target, box):
    """A box of frame `source` in frame `target`, moved with the background."""
    return box.copy() if source == target else transport(motion, source, target, box)


@dataclass
class Detections:
    """Persons seen by the detectors, sorted by frame. scores: one column per reading, 0 where the
    reading does not see the person. count: number of readings that do."""

    frames: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    count: np.ndarray

    @property
    def strength(self):
        s = self.scores
        return s[:, :3].mean(1) * 0.5 + s[:, 3] * 0.25 + s[:, 4] * 0.25


def suppress(boxes, scores, limit=0.7):
    """Greedy non-maximum suppression."""
    order, kept = np.argsort(-scores, kind="stable"), []
    while len(order):
        kept.append(order[0])
        if len(order) == 1:
            break
        order = order[1:][iou(boxes[order[:1]], boxes[order[1:]])[0] < limit]
    return np.array(kept, int)


def merge(readings, first, last) -> Detections:
    """One person per group of readings that overlap. readings: name -> frames, boxes and scores."""
    sorted_readings = []
    for name in READINGS:
        frames, boxes, scores = readings[name]
        boxes, scores = boxes.astype(float), scores.astype(float)
        large = (boxes[:, 2] > boxes[:, 0] + 1) & (boxes[:, 3] > boxes[:, 1] + 1)
        kept = (scores >= LEAST_SCORE[name]) & large & (frames >= first)
        order = np.argsort(frames[kept], kind="stable")
        parts = frames[kept][order], boxes[kept][order], scores[kept][order]
        bounds = np.searchsorted(parts[0], np.arange(last + 2))
        sorted_readings.append((bounds, *parts[1:]))
    out = [], [], [], []
    for frame in range(first, last + 1):
        seen = []
        for k, (bounds, boxes, scores) in enumerate(sorted_readings):
            i, j = bounds[frame], bounds[frame + 1]
            if j > i:
                one = suppress(boxes[i:j], scores[i:j])
                seen.append(np.c_[boxes[i:j][one], scores[i:j][one], np.full(len(one), k)])
        if not seen:
            continue
        seen = np.concatenate(seen)
        seen = seen[np.argsort(-seen[:, 4], kind="stable")]
        overlap, taken = iou(seen[:, :4], seen[:, :4]), np.zeros(len(seen), bool)
        for i in range(len(seen)):
            if taken[i]:
                continue
            group = np.flatnonzero((overlap[i] >= SAME_DETECTION) & ~taken)
            group = group[np.argsort(-overlap[i, group], kind="stable")]
            group = group[np.unique(seen[group, 5], return_index=True)[1]]
            taken[group] = taken[i] = True
            scores = np.zeros(len(READINGS))
            scores[seen[group, 5].astype(int)] = seen[group, 4]
            # YOLOX places the box only where no RF-DETR sees the person
            placed = group[seen[group, 5] < 4] if (seen[group, 5] < 4).any() else group
            weight = seen[placed, 4]
            box = (seen[placed, :4] * weight[:, None]).sum(0) / weight.sum()
            for values, value in zip(out, (frame, box, scores, len(group))):
                values.append(value)
    return Detections(*map(np.array, out))


@dataclass
class Clip:
    """The inputs of a video. Frames are numbered from 1 and boxes are x1, y1, x2, y2.

    motion: {frame: 3x3 matrix from the first frame}, see `steps.camera_motion`.
    passes: name -> frames, objects and boxes around the masks, sorted by frame.
    crops: frames, boxes and appearance features of crops of the tracks.
    """

    frames: np.ndarray
    identities: np.ndarray
    boxes: np.ndarray
    fps: float
    first: int
    last: int
    width: int
    height: int
    motion: dict[int, np.ndarray]
    passes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    detections: Detections
    crops: tuple[np.ndarray, np.ndarray, np.ndarray]

    def with_tracks(self, frames, identities, boxes):
        return replace(self, frames=frames, identities=identities, boxes=boxes)


@dataclass
class Objects:
    """The masks of the four passes, sorted by frame. row: the row of the tracks that the mask lies
    on, or -1. before, after: the identity that the object of SAM 3 carried last, and the one that
    it carries next, with the number of frames in between."""

    frames: np.ndarray
    of_pass: np.ndarray
    objects: np.ndarray
    boxes: np.ndarray
    row: np.ndarray
    before: np.ndarray
    since: np.ndarray
    after: np.ndarray
    until: np.ndarray


class Scene:
    """The rows of a clip sorted by frame and identity, with what the detectors and SAM 3 say."""

    def __init__(self, clip: Clip):
        order = np.lexsort((clip.identities, clip.frames))
        self.clip, self.order = clip, order
        self.frames = clip.frames[order]
        self.identity = clip.identities[order]
        self.boxes = clip.boxes[order]
        times = np.arange(clip.last + 3)
        self._rows = np.searchsorted(self.frames, times)
        self.seen = clip.detections
        self.strength = self.seen.strength
        self._seen = np.searchsorted(self.seen.frames, times)
        self.rows_of = {}
        for one in np.unique(self.identity):
            rows = np.flatnonzero(self.identity == one)
            self.rows_of[int(one)] = rows[np.argsort(self.frames[rows], kind="stable")]
        self._match_detections()
        parts = [self._follow(k, *clip.passes[name]) for k, name in enumerate(PASSES)]
        parts = [np.concatenate(values) for values in zip(*parts)]
        order = np.argsort(parts[0], kind="stable")
        self.masks = Objects(*(values[order] for values in parts))
        self._masks = np.searchsorted(self.masks.frames, times)
        self._fit_heights()

    def rows(self, frame, until=None):
        until = frame if until is None else until
        return slice(self._rows[frame], self._rows[until + 1])

    def seen_at(self, frame):
        return slice(self._seen[frame], self._seen[frame + 1])

    def masks_at(self, frame):
        return slice(self._masks[frame], self._masks[frame + 1])

    def _match_detections(self):
        """detection: of each row, or -1. row_of_seen: the row of each detection, or -1. closest:
        IoU of each detection with the nearest row."""
        self.detection = np.full(len(self.frames), -1)
        self.row_of_seen = np.full(len(self.seen.frames), -1)
        self.closest = np.zeros(len(self.seen.frames))
        for frame in range(1, self.clip.last + 1):
            rows, seen = self.rows(frame), self.seen_at(frame)
            if rows.stop == rows.start or seen.stop == seen.start:
                continue
            overlap = iou(self.boxes[rows], self.seen.boxes[seen])
            self.closest[seen] = overlap.max(0)
            value = np.where(overlap >= 0.5, overlap + 0.3 * self.strength[seen][None], 0)
            i, j = linear_sum_assignment(-value)
            kept = overlap[i, j] >= 0.5
            self.detection[rows.start + i[kept]] = seen.start + j[kept]
            self.row_of_seen[seen.start + j[kept]] = rows.start + i[kept]

    def _follow(self, number, frames, objects, boxes):
        """The identity that each object of a pass carries, carried last and carries next."""
        bounds = np.searchsorted(frames, np.arange(self.clip.last + 3))
        row = np.full(len(frames), -1)
        for frame in range(1, self.clip.last + 1):
            rows, here = self.rows(frame), slice(bounds[frame], bounds[frame + 1])
            if rows.stop == rows.start or here.stop == here.start:
                continue
            overlap = iou(boxes[here], self.boxes[rows])
            share = inside(boxes[here], self.boxes[rows])
            value = np.where((overlap >= 0.12) & (share >= 0.55), overlap + 0.3 * share, 0)
            i, j = linear_sum_assignment(-value)
            kept = value[i, j] > 0
            row[here.start + i[kept]] = rows.start + j[kept]
        order = np.lexsort((frames, objects))
        n, objects, frames = len(order), objects[order], frames[order]
        carried = np.where(row >= 0, self.identity[np.maximum(row, 0)], -1)[order]
        starts = np.r_[True, objects[1:] != objects[:-1]]
        track = np.cumsum(starts) - 1
        first = np.flatnonzero(starts)[track]
        last = np.r_[np.flatnonzero(starts)[1:], n][track] - 1
        known = np.where(carried >= 0, np.arange(n), -1)
        before = np.maximum.accumulate(known)
        before = np.where(before >= first, before, -1)
        known = np.where(carried >= 0, np.arange(n), n)
        after = np.minimum.accumulate(known[::-1])[::-1]
        after = np.where(after <= last, after, -1)
        return (
            frames,
            np.full(n, number),
            objects,
            boxes[order],
            row[order],
            np.where(before >= 0, carried[np.maximum(before, 0)], -1),
            np.where(before >= 0, frames - frames[np.maximum(before, 0)], NEVER),
            np.where(after >= 0, carried[np.maximum(after, 0)], -1),
            np.where(after >= 0, frames[np.maximum(after, 0)] - frames, NEVER),
        )

    def _fit_heights(self):
        """Height of a person as a line in the position of the feet, robust to outliers."""
        feet, height = self.boxes[:, 3], self.boxes[:, 3] - self.boxes[:, 1]
        a, weight = np.c_[feet, np.ones(len(feet))], np.ones(len(feet))
        for _ in range(8):
            line = np.linalg.lstsq(a * weight[:, None], height * weight, rcond=None)[0]
            error = np.abs(a @ line - height) / np.maximum(height, 1)
            weight = 1 / np.maximum(error, 0.05) ** 0.5
        self.height_line = line

    def object_of_rows(self):
        """The object of each pass on each row, or -1: (rows, passes)."""
        out = np.full((len(self.frames), len(PASSES)), -1)
        m = self.masks
        on = m.row >= 0
        out[m.row[on], m.of_pass[on]] = m.objects[on]
        return out

    def crops_of_rows(self):
        """The rows that have an appearance feature, and their unit features."""
        frames, boxes, features = self.clip.crops
        features = features.astype("f4")
        features /= np.linalg.norm(features, axis=1, keepdims=True) + 1e-9
        row = np.full(len(frames), -1)
        for frame in np.unique(frames):
            here, crops = self.rows(frame), np.flatnonzero(frames == frame)
            if here.stop == here.start:
                continue
            overlap = iou(boxes[crops], self.boxes[here])
            i, j = linear_sum_assignment(-overlap)
            kept = overlap[i, j] >= 0.4
            row[crops[i[kept]]] = here.start + j[kept]
        found = row >= 0
        return row[found], features[found]
