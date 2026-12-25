"""The readings of the detectors: RF-DETR-2XL, YOLO26X, YOLO26X on the mirrored frame, D-FINE-L."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .video import iou, pair

READINGS = ("rf_2xl", "yolo", "yolo_mirrored", "dfine")
LEAST_SCORE = {"rf_2xl": 0.05, "yolo": 0.05, "yolo_mirrored": 0.05, "dfine": 0.1}


@dataclass
class Detections:
    """Boxes of a detector, sorted by frame."""

    frames: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray

    @classmethod
    def sorted(cls, frames, boxes, scores, least=0.05):
        size = boxes[:, 2:] - boxes[:, :2]
        kept = np.flatnonzero((scores >= least) & (size > 1).all(1))
        kept = kept[np.argsort(frames[kept], kind="stable")]
        return cls(frames[kept].astype(int), boxes[kept].astype(float), scores[kept].astype(float))

    def at(self, frame):
        return slice(*np.searchsorted(self.frames, [frame, frame + 1]))


@dataclass
class Groups:
    """Boxes seen by one or several readings, sorted by frame. scores: one column per reading, 0
    where it does not see the box."""

    frames: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray

    def at(self, frame):
        return slice(*np.searchsorted(self.frames, [frame, frame + 1]))

    @classmethod
    def of(cls, rows, readings):
        rows = np.array(rows, float).reshape(-1, 5 + readings)
        return cls(rows[:, 0].astype(int), rows[:, 1:5], rows[:, 5:])


def merged(readings: Sequence[Detections], last_frame, same=0.65) -> Groups:
    """The boxes of all the readings. Those of one person make one group, with their mean box."""
    out, count = [], len(readings)
    for frame in range(last_frame + 2):
        here = [r.at(frame) for r in readings]
        boxes = np.concatenate([r.boxes[s] for r, s in zip(readings, here)])
        scores = np.concatenate([r.scores[s] for r, s in zip(readings, here)])
        reading = np.repeat(np.arange(count), [s.stop - s.start for s in here])
        order = np.argsort(-scores, kind="stable")
        boxes, scores, reading = boxes[order], scores[order], reading[order]
        overlap = iou(boxes, boxes)
        free = np.ones(len(boxes), bool)
        for i in range(len(boxes)):
            if not free[i]:
                continue
            members, seen = [i], {reading[i]}
            free[i] = False
            for j in np.flatnonzero(free & (overlap[i] >= same)):
                if reading[j] not in seen:
                    members.append(j)
                    seen.add(reading[j])
                    free[j] = False
            weight = scores[members] + 1e-3
            by_reading = np.zeros(count)
            by_reading[reading[members]] = scores[members]
            mean = (boxes[members] * weight[:, None]).sum(0) / weight.sum()
            out.append(np.r_[frame, mean, by_reading])
    return Groups.of(out, count)


def unclaimed(readings: Sequence[Detections], frames, boxes, taken=0.4, same=0.6) -> Groups:
    """The detections that lie on no row. frames, boxes: the rows, sorted by frame."""
    out, count = [], len(readings)
    bounds = np.searchsorted(frames, np.arange(int(frames.max()) + 3))
    for frame in range(1, int(frames.max()) + 2):
        rows = boxes[bounds[frame] : bounds[frame + 1]]
        groups = []
        for number, reading in enumerate(readings):
            here = reading.at(frame)
            near, scores = reading.boxes[here], reading.scores[here]
            free = np.ones(len(near), bool)
            if len(near) and len(rows):
                free[pair(rows, near, taken)[1]] = False
            for box, score in zip(near[free], scores[free]):
                for group in groups:
                    if group[5 + number] == 0 and iou(box[None], group[None, 1:5])[0, 0] >= same:
                        group[5 + number] = score
                        break
                else:
                    group = np.r_[frame, box, np.zeros(count)]
                    group[5 + number] = score
                    groups.append(group)
        out += groups
    return Groups.of(out, count)
