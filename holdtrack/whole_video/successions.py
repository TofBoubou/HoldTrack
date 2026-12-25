"""How likely a piece is to follow another one in the life of a person.

A pair of pieces is described by 33 numbers: what the passes say on both sides, how far and how
long the person would have moved, what covered them, and how the other candidates compare. The
average of boosted trees and of a logistic regression, in log odds, gives the likelihood.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .pieces import Pieces
from .video import Video, iou, most

FEATURES = (
    "same object",
    "object seen before",
    "same objects over the pieces",
    "best pass",
    "worst pass",
    "same identity",
    "next piece of the identity",
    "gap",
    "overlap in time",
    "distance",
    "speed",
    "distance to the predicted place",
    "iou",
    "size",
    "edge before",
    "edge after",
    "covered before",
    "covered after",
    "length before",
    "length after",
    "missing at the start",
    "missing at the end",
    "rival of the first",
    "rival of the second",
    "margin of the first",
    "margin of the second",
    "margin of the first over the pieces",
    "margin of the second over the pieces",
    "persons",
    "identity starts here",
    "identity ends here",
    "rank by distance",
    "candidates",
)
SIDE = 12  # boxes read on each side
COMMON = 10  # frames that two pieces of a person may share, around a contact
LATE = 25  # frames by which the first may end after the start of the second
IMPOSSIBLE = -12.0


@dataclass
class Successions:
    """pairs: (first, second), as positions in `pieces.long`. features: one row per pair."""

    pairs: np.ndarray
    features: np.ndarray
    starts: np.ndarray  # is the piece there at the start of the video?
    ends: np.ndarray


def group_size(frames, held=10):
    """The largest number of persons seen together for `held` frames in a row."""
    count = np.bincount(frames)[1:]
    if len(count) < held:
        return int(count.max())
    return int(np.lib.stride_tricks.sliding_window_view(count, held).min(1).max())


def _shared(first, second):
    """Overlap of two distributions of objects."""
    total, other = sum(first.values()), sum(second.values())
    if not total or not other:
        return np.nan
    return sum(min(first[k] / total, second[k] / other) for k in first if k in second)


def _best_other(values, group):
    """For each pair, the best value of the other pairs of its group, 0 if there are none."""
    out = np.zeros(len(values))
    for key in np.unique(group):
        members = np.flatnonzero(group == key)
        if len(members) > 1:
            order = np.argsort(values[members])[::-1]
            top, second = values[members][order[:2]]
            out[members] = np.where(np.arange(len(members)) == order[0], second, top)
    return out


def describe(video: Video, pieces: Pieces) -> Successions | None:
    """The possible successions of a video, or None if there is nothing to decide."""
    frames, boxes, objects = video.frames, video.boxes, video.objects
    long = pieces.long
    start, end, length = pieces.start[long], pieces.end[long], pieces.length[long]
    identity = pieces.identity[long]
    n, passes = len(long), objects.shape[1]
    families = [family for family in video.families if family.any()]
    rows = []
    for piece in long:
        own = np.flatnonzero(pieces.of_row == piece)
        rows.append(own[np.argsort(frames[own])])

    candidates = [
        (x, y)
        for x in range(n)
        for y in range(n)
        if x != y and start[y] > start[x] and end[x] <= start[y] + LATE and end[y] > end[x]
    ]
    pairs = [
        (x, y)
        for x, y in candidates
        if end[x] < start[y] + 1 or len(np.intersect1d(frames[rows[x]], frames[rows[y]])) <= COMMON
    ]
    if not pairs:
        return None
    pairs = np.array(pairs)
    x, y = pairs.T

    head = np.array([[most(c) for c in objects[r[:SIDE]].T] for r in rows], float)
    tail = np.array([[most(c) for c in objects[r[-SIDE:]].T] for r in rows], float)
    seen = []
    for r in rows:
        counts = []
        for column in objects[r].T:
            values, number = np.unique(column[column >= 0], return_counts=True)
            counts.append(dict(zip(values.tolist(), number.tolist())))
        seen.append(counts)
    first_box = np.array([np.median(boxes[r[:3]], 0) for r in rows])
    last_box = np.array([np.median(boxes[r[-3:]], 0) for r in rows])
    speed = np.zeros((n, 2))
    for k, r in enumerate(rows):
        near = r[-6:]
        center = (boxes[near, :2] + boxes[near, 2:]) / 2
        speed[k] = (center[-1] - center[0]) / max(1, frames[near[-1]] - frames[near[0]])
    covered_start = np.array([video.covered[r[:5]].mean() for r in rows])
    covered_end = np.array([video.covered[r[-5:]].mean() for r in rows])

    f = np.zeros((len(pairs), len(FEATURES)), "f4")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a family that says nothing on a pair
        same = (tail[x] == head[y]) & (head[y] >= 0)
        known = (tail[x] >= 0) & (head[y] >= 0)
        vote = np.stack(
            [
                np.where(
                    known[:, w].any(1),
                    same[:, w].sum(1) / np.maximum(1, known[:, w].sum(1)),
                    np.nan,
                )
                for w in families
            ],
            1,
        )
        f[:, 0] = np.nan_to_num(np.nanmean(vote, 1))
        f[:, 3] = np.nan_to_num(np.nanmax(vote, 1))
        f[:, 4] = np.nan_to_num(np.nanmin(vote, 1))
        overlap = np.array(
            [[_shared(seen[a][k], seen[b][k]) for k in range(passes)] for a, b in pairs]
        )
        f[:, 2] = np.nan_to_num(
            np.nanmean(np.stack([np.nanmean(overlap[:, w], 1) for w in families], 1), 1)
        )
        past = np.array(
            [
                [
                    seen[a][k].get(head[b, k], 0) / max(1, sum(seen[a][k].values()))
                    for k in range(passes)
                ]
                for a, b in pairs
            ]
        )
        f[:, 1] = np.nan_to_num(np.nanmean(np.stack([past[:, w].mean(1) for w in families], 1), 1))

    following = {}
    for name in np.unique(identity):
        own = np.flatnonzero(identity == name)
        own = own[np.argsort(start[own])]
        following.update(zip(own[:-1], own[1:]))
    f[:, 5] = identity[x] == identity[y]
    f[:, 6] = [following.get(a, -1) == b for a, b in pairs]

    gap = start[y] - end[x]
    height = (last_box[x, 3] - last_box[x, 1] + first_box[y, 3] - first_box[y, 1]) / 2
    step = (first_box[y, :2] + first_box[y, 2:]) / 2 - (last_box[x, :2] + last_box[x, 2:]) / 2
    right = np.nanmax(np.asarray(boxes[:, 2], "f4"))

    def edge(box):
        return np.minimum(box[:, 0], right - box[:, 2])

    f[:, 7] = np.log1p(np.maximum(0, gap))
    f[:, 8] = np.maximum(0, -gap)
    distance = np.hypot(*step.T) / height
    f[:, 9] = distance
    f[:, 10] = distance / np.maximum(3, gap) ** 0.5
    f[:, 11] = np.hypot(*(step - speed[x] * np.clip(gap, 0, 8)[:, None]).T) / height
    f[:, 12] = [iou(last_box[a][None], first_box[b][None])[0, 0] for a, b in pairs]
    f[:, 13] = np.log((first_box[y, 3] - first_box[y, 1]) / (last_box[x, 3] - last_box[x, 1]))
    f[:, 14] = edge(last_box[x]) / height
    f[:, 15] = edge(first_box[y]) / height
    f[:, 16] = covered_end[x]
    f[:, 17] = covered_start[y]
    f[:, 18] = np.log1p(length[x])
    f[:, 19] = np.log1p(length[y])

    last = int(frames.max())
    persons = group_size(frames)
    count = np.bincount(frames, minlength=last + 2)

    def present(at):
        return np.array([np.median(count[max(1, a) : a + 6]) for a in at])

    f[:, 20] = persons - present(start[y])
    f[:, 21] = persons - present(np.minimum(last - 5, end[x] + 1))
    f[:, 22] = _best_other(f[:, 0], x)
    f[:, 23] = _best_other(f[:, 0], y)
    f[:, 24] = f[:, 0] - f[:, 22]
    f[:, 25] = f[:, 0] - f[:, 23]
    f[:, 26] = f[:, 2] - _best_other(f[:, 2], x)
    f[:, 27] = f[:, 2] - _best_other(f[:, 2], y)
    f[:, 28] = persons
    followers = set(following.values())
    f[:, 29] = [b not in followers for b in y]
    f[:, 30] = [a not in following for a in x]
    for b in np.unique(y):
        own = np.flatnonzero(y == b)
        f[own, 31] = np.argsort(np.argsort(f[own, 9]))
        f[own, 32] = (gap[own] < 200).sum()
    return Successions(pairs, f, start <= int(frames.min()) + 5, end >= last - 5)


def log_odds(p, low):
    p = np.clip(p, low, 1 - low)
    return np.log(p / (1 - p))


class SuccessionModel:
    """Boosted trees and a logistic regression, averaged in log odds."""

    def __init__(self, trees=None, linear=None):
        self.trees, self.linear = trees, linear

    def fit(self, features, follows, weights):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        weights = weights / weights.mean()
        self.trees = HistGradientBoostingClassifier(
            max_iter=160,
            learning_rate=0.05,
            max_leaf_nodes=9,
            min_samples_leaf=30,
            l2_regularization=5,
            random_state=0,
        ).fit(features, follows, weights)
        self.linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(
            features, follows, logisticregression__sample_weight=weights
        )
        return self

    def score(self, features):
        """Log odds that the second piece of each pair follows the first."""
        a, b = (m.predict_proba(features)[:, 1] for m in (self.trees, self.linear))
        return 0.5 * log_odds(a, 1e-5) + 0.5 * log_odds(b, 1e-5)


def plausible(successions: Successions, score):
    """The score, at its lowest where the person would have moved too far for the gap."""
    gap = np.maximum(1, np.expm1(successions.features[:, 7]))
    too_far = successions.features[:, 9] > np.maximum(1.4, 0.6 * gap**0.7)
    return np.maximum(np.where(too_far, -1000.0, score), IMPOSSIBLE)
