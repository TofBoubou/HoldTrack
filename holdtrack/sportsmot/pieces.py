"""Link the detections into pieces that show one player each.

From a frame to the next one, a box continues in another one if each is the best match of the
other, once the motion of the camera and the speed of the player are applied. When a third box is
nearly as good, the link is cut: the decision is left to what follows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..whole_video.video import iou
from .video import Detections, between, carry, rows_by_frame

LEAST_IOU = 0.25
RIVAL = 0.7  # largest IoU of a third box, as a share of that of the link
SPEED = 3  # links in the average that gives the speed
SHORTEST = 6  # boxes: a shorter piece is not decided, its boxes follow the players around it


@dataclass
class Pieces:
    """of_row: the piece of each detection, -1 if it is too short. rows: the detections of each
    piece in the order of time. The pieces are in the order of their first frames."""

    of_row: np.ndarray
    rows: list[np.ndarray]
    start: np.ndarray
    end: np.ndarray

    def __len__(self):
        return len(self.rows)

    @property
    def length(self):
        return np.array([len(rows) for rows in self.rows])


def link(detections: Detections, motion, rival=RIVAL):
    """The number of the run of linked boxes that holds each detection."""
    frames, boxes = detections.frames, detections.boxes
    rows = rows_by_frame(frames)
    run, runs = np.full(len(frames), -1), 0
    speed, age = np.zeros((len(frames), 4)), np.zeros(len(frames), int)
    before = np.zeros(0, int)
    for frame in range(1, len(motion) + 1):
        now = rows.get(frame, np.zeros(0, int))
        if len(now) and len(before):
            carried = carry(boxes[before], between(motion, frame - 1, frame))
            overlap = iou(carried + speed[before], boxes[now])
            forward, backward = overlap.argmax(1), overlap.argmax(0)
            for i, row in enumerate(before):
                j = forward[i]
                best = overlap[i, j]
                if best < LEAST_IOU or backward[j] != i:
                    continue
                third = max(
                    np.delete(overlap[i], j).max(initial=0),
                    np.delete(overlap[:, j], i).max(initial=0),
                )
                if third > rival * best:
                    continue
                new = now[j]
                run[new] = run[row]
                step = boxes[new] - carried[i]
                step = np.tile((step[:2] + step[2:]) / 2, 2)
                known = min(age[row], SPEED)
                speed[new] = (speed[row] * known + step) / (known + 1)
                age[new] = age[row] + 1
        for row in now[run[now] < 0]:
            run[row] = runs
            runs += 1
        before = now
    return run


def runs_of(run, frames):
    """The rows of each run in the order of time."""
    order = np.lexsort((frames, run))
    return np.split(order, np.flatnonzero(np.diff(run[order])) + 1)


def cut(detections: Detections, run) -> Pieces:
    """The runs of at least `SHORTEST` boxes."""
    rows = [r for r in runs_of(run, detections.frames) if len(r) >= SHORTEST]
    of_row = np.full(len(run), -1)
    for k, r in enumerate(rows):
        of_row[r] = k
    start = np.array([detections.frames[r[0]] for r in rows], int)
    end = np.array([detections.frames[r[-1]] for r in rows], int)
    return Pieces(of_row, rows, start, end)
