"""Give each piece to a player, over the whole video.

The best chaining of the pieces is the starting point. The search of `holdtrack.whole_video` then
looks for the assignment with the highest score, from the links, the portraits and the way the
players leave and appear.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..whole_video.identities import Weights
from ..whole_video.search import FORBIDDEN, Assignment, Cue
from ..whole_video.video import iou
from .links import Links, chain
from .pieces import Pieces
from .video import Clip, Detections, between, carry

KIND = "portrait"
LEAST_LIKELY = -12.0
LONGEST_PATH = 75  # frames between two boxes of a player whose path is followed
BOTH_ENDS = 50  # frames: a shorter absence is interpolated, a longer one followed from each end
# IoU with the path of a player, and frames during which it is followed from one end
ROUNDS = ((0.5, 6), (0.4, 12), (0.3, 25), (0.3, 25))


def decide(pieces: Pieces, links: Links, likelihood, ends, portraits, weights: Weights):
    """The player of each piece. ends: of `links.ends`. portraits: of `portraits.compare`."""
    count, (leave, appear) = len(pieces), ends
    score = np.full((count, count), float(FORBIDDEN))
    score[links.first, links.second] = np.maximum(likelihood, LEAST_LIKELY) * weights.link[0]
    first = chain(count, links, likelihood)
    persons = [np.flatnonzero(first == k).tolist() for k in np.unique(first)]
    cue = Cue(
        *portraits,
        weights.curves[KIND],
        np.array(weights.steepness[KIND]),
        np.array(weights.votes[KIND]),
        floor=weights.floor,
    )
    search = Assignment(
        persons, [cue], score, appear @ weights.first, leave @ weights.last, pieces.start
    )
    search.climb()
    player = np.empty(count, int)
    for k, own in enumerate(search.result()):
        player[own] = k
    return player


def _paths(frames, boxes, motion, last, reach):
    """Where a player should be in the frames without a box: frame, box. frames, boxes: of the
    player in the order of time. reach: frames during which it is followed from one end."""
    for k in range(len(frames) + 1):
        before, after = k - 1 if k else None, k if k < len(frames) else None
        first = frames[after] - reach if before is None else frames[before]
        end = frames[before] + reach if after is None else frames[after]
        if not 2 <= end - first <= LONGEST_PATH:
            continue
        low = max(1, first + (before is not None))
        for frame in range(low, min(last, end - (after is not None)) + 1):
            there = back = None
            if before is not None:
                move = between(motion, frames[before], frame)
                there = carry(boxes[[before]], move)[0]
            if after is not None:
                back = carry(boxes[[after]], between(motion, frames[after], frame))[0]
            if there is not None and back is not None and end - first <= BOTH_ENDS:
                share = (frame - first) / (end - first)
                yield frame, (1 - share) * there + share * back
            elif there is not None and frame - first <= reach:
                yield frame, there
            elif back is not None and end - frame <= reach:
                yield frame, back


def name_boxes(clip: Clip, detections: Detections, motion, pieces: Pieces, player):
    """The player of each detection, -1 if there is none. A box in no piece goes to the absent
    player whose path crosses it."""
    frames, boxes = detections.frames, detections.boxes
    out = np.where(pieces.of_row >= 0, player[pieces.of_row], -1)
    length = np.where(pieces.of_row >= 0, pieces.length[pieces.of_row], 0)
    taken = set()
    for row in np.argsort(-length, kind="stable"):  # the longest piece keeps its box
        if out[row] >= 0:
            key = frames[row], out[row]
            if key in taken:
                out[row] = -1
            taken.add(key)
    for least, reach in ROUNDS:
        expected = {}
        for one in np.unique(out[out >= 0]):
            rows = np.flatnonzero(out == one)
            rows = rows[np.argsort(frames[rows])]
            for frame, box in _paths(frames[rows], boxes[rows], motion, clip.last, reach):
                expected.setdefault(frame, []).append((one, box))
        for frame, absent in expected.items():
            free = np.flatnonzero((frames == frame) & (out < 0))
            if not len(free):
                continue
            overlap = iou(np.array([box for _, box in absent]), boxes[free])
            for i, j in zip(*linear_sum_assignment(-overlap)):
                present = (out[frames == frame] == absent[i][0]).any()
                if overlap[i, j] >= least and not present:
                    out[free[j]] = absent[i][0]
    return out
