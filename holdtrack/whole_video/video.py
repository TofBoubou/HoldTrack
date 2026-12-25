"""The tracks of a video, and what each tracker pass says about each of their boxes."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# The seven passes of SAM 3, and the runs of the same pass from another detector. The runs of
# one pass count as one opinion.
FAMILIES = {
    "native": ("native", "native_l65"),
    "exclusive": ("exclusive", "exclusive_l65"),
    "guarded": ("guarded", "guarded_l65"),
    "backward": ("backward", "backward_l65"),
    "mirrored": ("mirrored",),
    "native_2xl": ("native_2xl",),
    "exclusive_2xl": ("exclusive_2xl",),
}
PASSES = (
    *(name for name in ("native", "exclusive", "guarded", "backward")),
    *(name + "_l65" for name in ("native", "exclusive", "guarded", "backward")),
    "mirrored",
    "native_2xl",
    "exclusive_2xl",
)
SAME_BOX = 0.5


def iou(a, b):
    """IoU of every box of `a` with every box of `b`, as x1, y1, x2, y2."""
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    sides = (high - low).clip(0)
    both = sides[..., 0] * sides[..., 1]

    def area(x):
        return (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])

    return both / (area(a)[:, None] + area(b)[None] - both)


def most(labels):
    """The most frequent of the labels that are not negative, the smallest in a tie, or -1."""
    labels = labels[labels >= 0]
    if not len(labels):
        return -1
    values, counts = np.unique(labels, return_counts=True)
    return int(values[counts.argmax()])


def read_tracks(path):
    """Frames, identities and boxes (x1, y1, x2, y2) of a MOT file, in the order of the file."""
    rows = np.loadtxt(path, delimiter=",", usecols=range(6), ndmin=2)
    corners = np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]]
    return rows[:, 0].astype(int), rows[:, 1].astype(int), corners


def pair(first, second, limit=SAME_BOX):
    """One-to-one pairs of boxes with an IoU of at least `limit`, the largest total IoU."""
    overlap = iou(first, second)
    rows, columns = linear_sum_assignment(-np.where(overlap >= limit, overlap, 0))
    keep = overlap[rows, columns] >= limit
    return rows[keep], columns[keep]


def attach(frames, boxes, tracks):
    """For each box, the object of a pass that lies on it in its frame, or -1."""
    pass_frames, objects, pass_boxes = tracks
    order = np.argsort(pass_frames, kind="stable")
    pass_frames, objects, pass_boxes = pass_frames[order], objects[order], pass_boxes[order]
    out = np.full(len(frames), -1)
    for frame in np.unique(frames):
        rows = np.flatnonzero(frames == frame)
        first, last = np.searchsorted(pass_frames, [frame, frame + 1])
        if first == last:
            continue
        ours, theirs = pair(boxes[rows], pass_boxes[first:last])
        out[rows[ours]] = objects[first:last][theirs]
    return out


@dataclass
class Video:
    """Rows sorted by frame and identity. objects: one column per pass, named in `passes`."""

    frames: np.ndarray
    identities: np.ndarray
    boxes: np.ndarray
    passes: tuple[str, ...]
    objects: np.ndarray

    @cached_property
    def families(self):
        """One boolean row per family of passes, one column per pass."""
        return np.array([[name in f for name in self.passes] for f in FAMILIES.values()])

    @cached_property
    def covered(self):
        """Share of each box that lies under the other box of its frame that covers it most."""
        out = np.zeros(len(self.frames), "f4")
        for frame in np.unique(self.frames):
            rows = np.flatnonzero(self.frames == frame)
            box = np.asarray(self.boxes[rows], "f4")
            low = np.maximum(box[:, None, :2], box[None, :, :2])
            high = np.minimum(box[:, None, 2:], box[None, :, 2:])
            both = np.clip(high - low, 0, None).prod(-1)
            np.fill_diagonal(both, 0)
            area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
            out[rows] = both.max(1) / np.maximum(area, 1.0)
        return out


def load_video(tracks: str | Path, passes: dict[str, str | Path]) -> Video:
    """tracks: the MOT file to decide again. passes: MOT file of each pass, see `PASSES`."""
    frames, identities, boxes = read_tracks(tracks)
    order = np.lexsort((identities, frames))
    frames, identities, boxes = frames[order], identities[order], boxes[order]
    names = tuple(name for name in PASSES if name in passes)
    if not names:
        raise ValueError("No tracker pass is given")
    objects = np.stack([attach(frames, boxes, read_tracks(passes[n])) for n in names], 1)
    return Video(frames, identities, boxes, names, objects)
