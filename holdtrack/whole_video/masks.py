"""What the masks themselves say, read directly on the rows.

The passes of `video` reach the boxes through the tracks of ByteTrack. Under an occlusion the two
may differ, and the mask is the better witness. Here the box around the visible part of each
object of SAM 3 is compared with the rows of its frame, and one mask is given to one row at most.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

PASSES = (
    "native",
    "exclusive",
    "guarded",
    "backward",
    "mirrored",
    "native_2xl",
    "exclusive_2xl",
)
LEAST_IOU = 0.12
LEAST_INSIDE = 0.55


def read_masks(path: str | Path):
    """Rows frame, object, x, y, width, height of the boxes around the masks -> an array sorted by
    frame of frame, object, x1, y1, x2, y2."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2)[:, :6].astype(float)
    rows[:, 4:6] += rows[:, 2:4]
    return rows[np.argsort(rows[:, 0], kind="stable")]


def area(boxes):
    return np.maximum(boxes[:, 2] - boxes[:, 0], 0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0)


def resemblance(masks, boxes):
    """Score of each mask with each box, their IoU, and the share of the mask inside the box. A
    person who is partly hidden shows a small mask inside a large box."""
    low = np.maximum(masks[:, None, :2], boxes[None, :, :2])
    high = np.minimum(masks[:, None, 2:], boxes[None, :, 2:])
    both = (high - low).clip(0).prod(-1)
    size, other = area(masks)[:, None], area(boxes)[None]
    overlap = both / np.maximum(size + other - both, 1e-6)
    inside = both / np.maximum(size, 1e-6)
    return 0.6 * overlap + 0.4 * inside, overlap, inside


def rows_of_masks(frames, boxes, masks):
    """The row that each mask lies on, or -1."""
    out = np.full(len(masks), -1)
    known = masks[:, 0].astype(int)
    for frame in np.unique(frames):
        rows = np.flatnonzero(frames == frame)
        here = np.arange(*np.searchsorted(known, [frame, frame + 1]))
        if not len(here):
            continue
        score, overlap, inside = resemblance(masks[here, 2:6], boxes[rows])
        good = (overlap >= LEAST_IOU) & (inside >= LEAST_INSIDE)
        i, j = linear_sum_assignment(-np.where(good, score, -1.0))
        kept = good[i, j]
        out[here[i[kept]]] = rows[j[kept]]
    return out


def objects_of_rows(frames, boxes, masks):
    """The object whose mask lies on each row, or -1."""
    out = np.full(len(frames), -1)
    rows = rows_of_masks(frames, boxes, masks)
    out[rows[rows >= 0]] = masks[rows >= 0, 1].astype(int)
    return out
