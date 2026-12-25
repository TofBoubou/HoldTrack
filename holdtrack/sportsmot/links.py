"""Which piece may be the next one of the same player, and how likely it is.

Two pieces are described by the geometry of their two ends, by what surrounds them, and by whether
the four motion trackers join them. Trees and a logistic regression answer, and their log-odds are
averaged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from ..whole_video.video import iou, most
from .pieces import Pieces
from .video import Clip, Detections, between, carry, covered

SHARED = 8  # frames that two pieces of a player may share
ANYWHERE = 25  # frames without a box after which a player can return anywhere
END = 8  # boxes read at the end of a piece
CLOSE = 2.0  # rough distance under which a piece counts as near
TREES = 0.7  # weight of the trees, against the logistic regression
FEATURES = (
    "log_gap",
    "distance",  # in body heights, as the next ones
    "distance_with_speed_before",
    "distance_with_speed_after",
    "iou_with_speed_before",
    "log_height_ratio",
    "border_end",
    "border_start",
    "outside",
    "log_length_before",
    "log_length_after",
    "covered_end",
    "covered_start",
    "rank_next",
    "rank_previous",
    "near_next",
    "near_previous",
    "margin_next",
    "margin_previous",
    "missing_players",
    "score_end",
    "score_start",
    "players_present",
    "shared_frames",
    "forward_tracker",
    "backward_tracker",
    "forward_tracker_enlarged",
    "backward_tracker_enlarged",
    "trackers_mean",
    "trackers_margin_next",
    "trackers_margin_previous",
)


@dataclass
class Links:
    """first, second: the pieces of each pair. features: one row per pair."""

    first: np.ndarray
    second: np.ndarray
    features: np.ndarray


def _end(detections: Detections, motion, rows, last):
    """The frame of one end of a piece, its box there, and its speed in pixels per frame."""
    near = rows[-END:] if last else rows[:END]
    frames = detections.frames[near]
    frame = frames[-1 if last else 0]
    there = np.concatenate(
        [
            carry(detections.boxes[[row]], between(motion, at, frame))
            for row, at in zip(near, frames)
        ]
    )
    center, time = (there[:, :2] + there[:, 2:]) / 2, frames - frame
    speed = np.array([np.cov(time, x)[0, 1] for x in center.T]) / np.var(time, ddof=1)
    middle = np.median(there[-3:] if last else there[:3], 0)
    half = (middle[2:] - middle[:2]) / 2
    place = center[-1 if last else 0]
    return frame, np.r_[place - half, place + half], speed * min(1, len(near) / END)


def _ranks(group, value, features, rank, near, margin):
    """For each pair, how it compares with the other pairs of the same piece."""
    order = np.lexsort((value, group))
    first = np.r_[True, np.diff(group[order]) > 0]
    place = np.arange(len(order))
    start = np.maximum.accumulate(np.where(first, place, 0))
    features[order, rank] = place - start
    best = value[order[start]]
    following = np.minimum(start + 1, len(order) - 1)
    same = group[order[following]] == group[order]
    second = np.where(same, value[order[following]], 99)
    features[order, margin] = np.where(place == start, second, best) - value[order]
    features[:, near] = np.bincount(group[value < CLOSE], minlength=group.max() + 1)[group]


def _margin(group, value):
    """How much higher a pair is than the best other pair of the same piece."""
    order = np.lexsort((-value, group))
    first = np.r_[True, np.diff(group[order]) > 0]
    place = np.arange(len(order))
    start = np.maximum.accumulate(np.where(first, place, 0))
    following = np.minimum(start + 1, len(order) - 1)
    same = group[order[following]] == group[order]
    second = np.where(same, value[order[following]], 0)
    rival = np.empty(len(order))
    rival[order] = np.where(place == start, second, value[order[start]])
    return value - rival


def describe(clip: Clip, detections: Detections, motion, pieces: Pieces, tracks) -> Links:
    """detections: the strong ones. tracks: of `trackers.opinions`."""
    frames, boxes, scores = detections.frames, detections.boxes, detections.scores
    rows, hidden = pieces.rows, covered(frames, boxes)
    end, end_box, end_speed = map(
        np.array, zip(*(_end(detections, motion, r, last=True) for r in rows))
    )
    start, start_box, start_speed = map(
        np.array, zip(*(_end(detections, motion, r, last=False) for r in rows))
    )
    length = pieces.length
    hidden_end = np.array([hidden[r[-5:]].max() for r in rows])
    hidden_start = np.array([hidden[r[:5]].max() for r in rows])
    score_end = np.array([scores[r[-5:]].mean() for r in rows])
    score_start = np.array([scores[r[:5]].mean() for r in rows])
    present = np.bincount(frames, minlength=clip.last + 2)[1 : clip.last + 1]
    usual = np.median(present)

    first, second, features = [], [], []
    for x in range(len(rows)):
        y = np.flatnonzero((start > end[x] - SHARED) & (start > start[x]) & (end > end[x]))
        if not len(y):
            continue
        there = np.concatenate(
            [carry(end_box[[x]], between(motion, end[x], frame)) for frame in start[y]]
        )
        tall = there[:, 3] - there[:, 1]
        height = np.sqrt(tall * (start_box[y, 3] - start_box[y, 1]))
        gap = start[y] - end[x]
        longer = np.maximum(gap, 1)
        speed = end_speed[x] * (tall / (end_box[x, 3] - end_box[x, 1]))[:, None]
        away = (start_box[y, :2] + start_box[y, 2:] - there[:, :2] - there[:, 2:]) / 2
        time = np.clip(gap, -8, 12)[:, None]
        center = (there[:, :2] + there[:, 2:]) / 2
        beyond = np.maximum.reduce(
            [-center[:, 0], center[:, 0] - clip.width, -center[:, 1], center[:, 1] - clip.height]
        )
        z = np.zeros((len(y), 24), "f4")
        z[:, 0] = np.log(longer)
        z[:, 1] = np.hypot(*away.T) / height
        z[:, 2] = np.hypot(*(away - speed * time).T) / height
        z[:, 3] = np.hypot(*(away - start_speed[y] * time).T) / height
        z[:, 4] = np.diag(iou(there + np.tile(speed * time, 2), start_box[y]))
        z[:, 5] = np.log((start_box[y, 3] - start_box[y, 1]) / tall)
        z[:, 6] = clip.border(end_box[[x]])[0] / height[0]
        z[:, 7] = clip.border(start_box[y]) / height
        z[:, 8] = beyond / height
        z[:, 9], z[:, 10] = np.log(length[x]), np.log(length[y])
        z[:, 11], z[:, 12] = hidden_end[x], hidden_start[y]
        z[:, 19] = usual - present[np.maximum(start[y] - 2, 0)]
        z[:, 20], z[:, 21], z[:, 22] = score_end[x], score_start[y], usual
        z[:, 23] = np.maximum(0, 1 - gap)
        kept = (z[:, 1] < 4 + 0.4 * longer) | (longer > ANYWHERE)
        first.append(np.full(kept.sum(), x))
        second.append(y[kept])
        features.append(z[kept])
    if not first:
        return Links(np.zeros(0, int), np.zeros(0, int), np.zeros((0, len(FEATURES)), "f4"))
    first, second, z = map(np.concatenate, (first, second, features))
    rough = z[:, 2] / np.exp(z[:, 0]) ** 0.5 + 0.3 * z[:, 0]
    _ranks(first, rough, z, 13, 15, 17)
    _ranks(second, rough, z, 14, 16, 18)

    before = np.array([[most(column) for column in tracks[r[-END:]].T] for r in rows])
    after = np.array([[most(column) for column in tracks[r[:END]].T] for r in rows])
    joined = (before[first] == after[second]).astype("f4")
    mean = joined.mean(1)
    z = np.c_[z, joined, mean, _margin(first, mean), _margin(second, mean)].astype("f4")
    return Links(first, second, z)


def ends(clip: Clip, detections: Detections, pieces: Pieces):
    """How a player leaves after each piece and appears before it: (pieces, 4) each, 0 at the end
    and at the start of the video."""
    frames, boxes = detections.frames, detections.boxes
    hidden = covered(frames, boxes)

    def terms(frames_left, rows):
        low, high = boxes[rows, :2].min(0), boxes[rows, 2:].max(0)
        border = min(low[0], low[1], clip.width - high[0], clip.height - high[1])
        near = border / np.median(boxes[rows, 3] - boxes[rows, 1]) < 0.15
        return np.r_[1, np.log1p(max(0, frames_left)) / 5, near, hidden[rows].max()]

    leave, appear = np.zeros((len(pieces), 4)), np.zeros((len(pieces), 4))
    for k, rows in enumerate(pieces.rows):
        if pieces.end[k] < clip.last - 5:
            leave[k] = terms(clip.last - pieces.end[k], rows[-5:])
        if pieces.start[k] > 5:
            appear[k] = terms(pieces.start[k], rows[:5])
    return leave, appear


@dataclass
class LinkModel:
    """trees and logistic: classifiers of a pair, is the second piece the next one of the player?"""

    trees: object
    logistic: object

    @classmethod
    def fit(cls, features, answer, weight):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        trees = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=12,
            min_samples_leaf=30,
            l2_regularization=5,
            random_state=0,
        ).fit(features, answer, weight)
        logistic = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        logistic.fit(np.clip(features, -20, 20), answer, logisticregression__sample_weight=weight)
        return cls(trees, logistic)

    def likelihood(self, features):
        """Log-odds, one value per pair."""
        if not len(features):
            return np.zeros(0)

        def log_odds(model, x):
            p = model.predict_proba(x)[:, 1]
            return np.log(np.clip(p, 1e-5, 1 - 1e-5) / np.clip(1 - p, 1e-5, 1))

        trees = log_odds(self.trees, features)
        return TREES * trees + (1 - TREES) * log_odds(self.logistic, np.clip(features, -20, 20))


def chain(pieces: int, links: Links, likelihood, bonus=2.0):
    """The best chaining: each piece has at most one next piece and one previous piece, and the sum
    of the likelihoods, with `bonus` added to each, is the largest. Returns the first piece of the
    chain of each piece."""
    kept = likelihood > -bonus
    first, second, gain = links.first[kept], links.second[kept], likelihood[kept] + bonus
    chain = np.arange(pieces)
    if not len(first):
        return chain
    alone = np.arange(pieces)  # each piece may also be the last one of its chain
    cost = coo_matrix(
        (
            np.r_[-gain - 1e-6, np.full(pieces, 1e-9)],
            (np.r_[first, alone], np.r_[second, pieces + alone]),
        ),
        (pieces, 2 * pieces),
    )
    before, after = min_weight_full_bipartite_matching(cost.tocsr())
    for x, y in sorted(zip(before, after), key=lambda pair: pair[1]):
        if y < pieces:  # the previous piece starts earlier, so its chain is known
            chain[y] = chain[x]
    return chain
