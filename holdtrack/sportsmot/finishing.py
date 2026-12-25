"""Remove the persons who do not play, and fill the short gaps of the players."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..whole_video.video import iou
from .video import Detections, between, carry, rows_by_frame

LONGEST_GAP = 12  # frames
SAME = 0.45  # IoU of a weak detection with the path of a player


def player_scores(player, views):
    """Each player of the tracks, and the average score of its views, 0 if it has none. player: of
    each detection."""
    found, owner = np.unique(player[player >= 0]), player[views.row]
    scores = [views.player[owner == k] for k in found]
    return found, np.array([float(s.mean()) if len(s) else 0.0 for s in scores])


def remove_others(player, views, threshold):
    """The player of each detection, -1 for the persons whose score is under the threshold."""
    found, score = player_scores(player, views)
    return np.where(np.isin(player, found[score < threshold]), -1, player)


def fill(frames, player, boxes, weak: Detections, motion):
    """The boxes missing in the gaps of at most `LONGEST_GAP` frames: frames, players and boxes. A
    missing box is the weak detection on the path of the player, or else the path itself."""
    expected = {}
    for one in np.unique(player):
        rows = np.flatnonzero(player == one)
        rows = rows[np.argsort(frames[rows])]
        step = np.diff(frames[rows])
        for k in np.flatnonzero((step > 1) & (step <= LONGEST_GAP + 1)):
            first, end = frames[rows[k]], frames[rows[k + 1]]
            for frame in range(first + 1, end):
                share = (frame - first) / (end - first)
                there = carry(boxes[[rows[k]]], between(motion, first, frame))[0]
                back = carry(boxes[[rows[k + 1]]], between(motion, end, frame))[0]
                path = (1 - share) * there + share * back
                expected.setdefault(frame, []).append((one, path))
    seen, found = rows_by_frame(weak.frames), []
    for frame, absent in expected.items():
        path = np.array([box for _, box in absent])
        own = seen.get(frame, np.zeros(0, int))
        if len(own):
            overlap = iou(path, weak.boxes[own])
            for i, j in zip(*linear_sum_assignment(-overlap)):
                if overlap[i, j] >= SAME:
                    path[i] = weak.boxes[own[j]]
        found += [(frame, one, *box) for (one, _), box in zip(absent, path)]
    found = np.array(found, float).reshape(-1, 6)
    return found[:, 0].astype(int), found[:, 1].astype(int), found[:, 2:]
