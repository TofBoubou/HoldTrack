"""Four motion trackers, whose opinions `links` reads.

They match boxes by IoU after the motion of the camera and the speed of the player, forward or
backward in time, with the boxes as detected or enlarged. They read no image and learn nothing.
The forward tracker with enlarged boxes is the base tracker of the paper on SportsMOT.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..whole_video.video import iou
from .video import STRONG, WEAK, Detections, between, carry, rows_by_frame

# backward in time, enlargement on each side as a share of the size
TRACKERS = ((False, 0.0), (True, 0.0), (False, 0.35), (True, 0.35))
KEPT = 30  # frames without a box after which a track is dropped
MOVING = 12  # frames without a box during which its speed is still applied
RECENT = 3  # frames without a box during which a weak detection can continue a track
LEAST_STRONG, LEAST_WEAK = 0.15, 0.4  # IoU


def _enlarge(boxes, share):
    margin = np.tile(boxes[:, 2:] - boxes[:, :2], 2) * share
    margin[:, :2] *= -1
    return boxes + margin


def _overlap(tracks, boxes, absent, share):
    """IoU of the enlarged boxes, lowered when their heights differ. The enlargement of a track
    grows while it has no box."""
    grown = share * np.minimum(1 + absent / 10, 2.5)[:, None]
    overlap = iou(_enlarge(tracks, grown), _enlarge(boxes, share))
    heights = (tracks[:, 3] - tracks[:, 1])[:, None] / (boxes[:, 3] - boxes[:, 1])[None]
    return overlap * np.minimum(heights, 1 / heights) ** 0.5


def follow(detections: Detections, motion, backward=False, share=0.0):
    """The track of each detection, -1 for a weak one that continues none."""
    frames, boxes, scores = detections.frames, detections.boxes, detections.scores
    rows, track, tracks = rows_by_frame(frames), np.full(len(frames), -1), 0
    # One line per track that is alive: box, speed, number of boxes, frames without one, name
    box, speed = np.zeros((0, 4)), np.zeros((0, 2))
    count, absent, name = (np.zeros(0, int) for _ in range(3))
    previous = None
    order = range(1, len(motion) + 1)
    for frame in reversed(order) if backward else order:
        if previous is not None and len(box):
            moving = np.where(absent < MOVING, 1, 0)[:, None]
            box = carry(box, between(motion, previous, frame)) + np.tile(speed * moving, 2)
        previous = frame
        here = rows.get(frame, np.zeros(0, int))
        strong, weak = here[scores[here] >= STRONG], here[scores[here] < STRONG]
        taken = np.zeros(len(box), bool)
        for own, least, recent in ((strong, LEAST_STRONG, KEPT + 1), (weak, LEAST_WEAK, RECENT)):
            free = np.flatnonzero(~taken & (absent < recent))
            if not len(own) or not len(free):
                continue
            overlap = _overlap(box[free], boxes[own], absent[free], share)
            for i, j in zip(*linear_sum_assignment(-overlap)):
                if overlap[i, j] < least:
                    continue
                k, new = free[i], boxes[own[j]]
                step = ((new[:2] + new[2:]) - (box[k, :2] + box[k, 2:])) / 2
                rate = max(1 / (1 + min(count[k], 4)), 0.3)
                speed[k] += rate * step / (1 + absent[k])
                box[k] = new
                count[k] += 1
                absent[k] = -1
                taken[k] = True
                track[own[j]] = name[k]
        absent += 1
        first = strong[track[strong] < 0]
        if len(first):
            track[first] = np.arange(tracks, tracks + len(first))
            tracks += len(first)
            box, speed = np.r_[box, boxes[first]], np.r_[speed, np.zeros((len(first), 2))]
            count = np.r_[count, np.ones(len(first), int)]
            absent, name = np.r_[absent, np.zeros(len(first), int)], np.r_[name, track[first]]
        alive = absent <= KEPT
        box, speed = box[alive], speed[alive]
        count, absent, name = count[alive], absent[alive], name[alive]
    return track


def opinions(detections: Detections, motion):
    """(strong detections, trackers): the track of each of them for each tracker."""
    found = detections.above(WEAK)
    tracks = np.stack([follow(found, motion, *options) for options in TRACKERS], 1)
    return tracks[found.scores >= STRONG]
