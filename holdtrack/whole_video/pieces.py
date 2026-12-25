"""Cut the identities into pieces that show one person each.

An identity may be cut where the object of a tracker pass changes, or at an absence. At each such
place and for each pass, the object before is compared with the object after. The identity is cut
when fewer than nine passes in ten keep their object. An exchange involves two identities, so a
change seen by fewer passes is also a cut when the same pass takes the person from, or to,
another cut nearby.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .video import Video, most

SHORTEST_RUN = 6  # boxes: a shorter run of a pass on another object is ignored
SAME_PLACE = 8  # frames: changes this close are one place
ABSENCE = 12  # frames
SIDE = 8  # boxes read on each side of a place
AGREEMENT = 0.9
NEARBY = 20  # frames between the two cuts of one exchange
SHORTEST_PIECE = 8  # boxes: a shorter piece follows its neighbors


@dataclass
class Pieces:
    """of_row: the piece of each row. Then one value per piece, and `long`, the pieces decided."""

    of_row: np.ndarray
    identity: np.ndarray
    start: np.ndarray
    end: np.ndarray
    length: np.ndarray

    @property
    def long(self):
        return np.flatnonzero(self.length >= SHORTEST_PIECE)


def _steady(labels):
    """The labels along an identity, without the runs that are too short to be a change."""
    labels = labels.copy()
    known = np.flatnonzero(labels >= 0)
    if not len(known):
        return labels
    last = np.maximum.accumulate(np.where(labels >= 0, np.arange(len(labels)), -1))
    labels = np.where(last >= 0, labels[np.maximum(last, 0)], labels[known[0]])
    while True:
        changes = np.flatnonzero(np.diff(labels) != 0) + 1
        first, last = np.r_[0, changes], np.r_[changes, len(labels)]
        size = last - first
        if len(size) == 1 or size.min() >= SHORTEST_RUN:
            return labels
        k = int(size.argmin())
        left = k > 0 and (k == len(size) - 1 or size[k - 1] >= size[k + 1])
        labels[first[k] : last[k]] = labels[first[k] - 1] if left else labels[last[k]]


def _places(frames, objects):
    """Positions along an identity where a pass changes object or where the person is absent."""
    changes = []
    for column in objects.T:
        changes += (np.flatnonzero(np.diff(_steady(column)) != 0) + 1).tolist()
    changes.sort()
    places = []
    while changes:
        group = [c for c in changes if frames[c] - frames[changes[0]] <= SAME_PLACE]
        values, counts = np.unique(group, return_counts=True)
        places.append(int(values[counts.argmax()]))
        changes = changes[len(group) :]
    places += (np.flatnonzero(np.diff(frames) > ABSENCE) + 1).tolist()
    return sorted(set(places))


def cut(video: Video) -> Pieces:
    frames, identities, objects = video.frames, video.identities, video.objects
    parts = []  # rows between two places, one identity after the other
    joints = []  # (part before, part after), -1 where the identity starts or ends
    for identity in np.unique(identities):
        rows = np.flatnonzero(identities == identity)
        rows = rows[np.argsort(frames[rows])]
        split = np.split(rows, _places(frames[rows], objects[rows]))
        numbers = list(range(len(parts), len(parts) + len(split)))
        parts += split
        if frames[rows[0]] > frames.min() + 2:
            joints.append((-1, numbers[0]))
        joints += zip(numbers[:-1], numbers[1:])
        if frames[rows[-1]] < frames.max() - 2:
            joints.append((numbers[-1], -1))
    start = np.array([frames[rows[0]] for rows in parts])
    end = np.array([frames[rows[-1]] for rows in parts])
    head = np.array([[most(column) for column in objects[rows[:SIDE]].T] for rows in parts])
    tail = np.array([[most(column) for column in objects[rows[-SIDE:]].T] for rows in parts])

    inside = np.array([i >= 0 and j >= 0 for i, j in joints])
    agreement = np.array(
        [np.mean(tail[i] == head[j]) if ok else 0.0 for (i, j), ok in zip(joints, inside)]
    )
    before = np.array([end[i] if i >= 0 else start[j] - 1 for i, j in joints])
    after = np.array([start[j] if j >= 0 else end[i] + 1 for i, j in joints])
    clear = np.flatnonzero(agreement < AGREEMENT)

    def exchanged(place):
        """Does a pass take the person from, or to, another cut nearby?"""
        i, j = joints[place]
        for other in clear:
            if before[other] - NEARBY > after[place] or before[place] > after[other] + NEARBY:
                continue
            gap = max(before[other], before[place]) - min(after[other], after[place])
            if gap > NEARBY:
                continue
            x, y = joints[other]
            if x >= 0 and ((tail[x] == head[j]) & (tail[x] >= 0)).any():
                return True
            if y >= 0 and ((tail[i] == head[y]) & (tail[i] >= 0)).any():
                return True
        return False

    root = np.arange(len(parts))
    for place, (i, j) in enumerate(joints):
        if not inside[place] or agreement[place] < AGREEMENT:
            continue
        if agreement[place] < 1 and exchanged(place):
            continue
        root[j] = root[i]
    kept, piece = np.unique(root, return_inverse=True)
    of_row = np.empty(len(frames), int)
    for number, rows in zip(piece, parts):
        of_row[rows] = number
    rows = [np.flatnonzero(of_row == k) for k in range(len(kept))]
    return Pieces(
        of_row,
        identity=np.array([identities[r[0]] for r in rows]),
        start=np.array([frames[r].min() for r in rows]),
        end=np.array([frames[r].max() for r in rows]),
        length=np.array([len(r) for r in rows]),
    )
