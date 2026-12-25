"""Decide frame by frame which box belongs to which person around a contact.

The persons are known before and after the contact. Between the two, each box of a frame is
compared with the persons who may be there: where the person is expected from the frames nearby,
which objects of the passes carry the box and carried the person, and how the other boxes and the
other persons compare. Boosted trees score every pair of a box and a person, and each frame gives
each person at most one box. The decision is made twice, the second time from the result of the
first.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .video import Video

SEEN_NEARBY = 45  # frames: the person is seen this close before or after
SHORT_ABSENCE = 150  # frames: or the absence is shorter than this
NEAR = (1, 2, 3, 4, 5, 6)
FAR = (8, 10, 12, 14, 17, 20, 23, 26, 30, 35, 40)
NOBODY = -4.0  # score below which a box is given to nobody
WITHOUT_PERSON = 10**6
FAR_AWAY = -9e3

FEATURES = (
    "iou expected",
    "iou expected, clear frames",
    "iou before",
    "iou after",
    "objects just before",
    "objects before",
    "objects just after",
    "objects after",
    "same piece before",
    "same piece after",
    "gap before",
    "gap after",
    "person has another box",
    "current person",
    "height",
    "width",
    "height, clear frames",
    "dx",
    "dy",
    "covered",
    "passes",
    "other person: iou expected",
    "other person: iou expected, clear frames",
    "other person: objects before",
    "other person: objects after",
    "other box: iou expected",
    "other box: iou expected, clear frames",
    "other box: objects",
    "persons",
    "clear frames",
    "objects before and after",
)
OF_OBJECTS = (4, 5, 6, 7, 23, 24, 27, 30)  # the features above that the objects decide


@dataclass
class Objects:
    """Objects that carry each row: one column per pass, then the identity of the readers.
    families: one boolean row per family of passes, one column per pass."""

    of_row: np.ndarray
    families: np.ndarray


def box_iou(a, b):
    low, high = np.maximum(a[..., :2], b[..., :2]), np.minimum(a[..., 2:], b[..., 2:])
    both = np.clip(high - low, 0, None).prod(-1)

    def area(x):
        return (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])

    return np.nan_to_num(both / np.maximum(area(a) + area(b) - both, 1e-6))


def best_other(values, group):
    """For each value, the best of the others of its group: -1 if there are none."""
    values = np.nan_to_num(values, nan=-0.5)
    _, group = np.unique(group, return_inverse=True)
    order = np.lexsort((-values, group))
    first = np.flatnonzero(np.r_[True, np.diff(group[order]) != 0])
    several = np.diff(np.r_[first, len(order)]) > 1
    second = np.full(len(first), -1.0)
    second[several] = values[order[first[several] + 1]]
    out = values[order[first]][group]
    out[order[first]] = second
    return out


def expected_boxes(boxes, weight, reach, decay, stiffness):
    """The box of each person in each frame, from the frames around it but not from the frame
    itself: a straight line fitted on (x, y, log width, log height).

    boxes: (frames, persons, 4), weight: (frames, persons). Returns the boxes as x1, y1, x2, y2,
    NaN where nothing is known, and the sum of the weights."""
    count = len(boxes)
    boxes = np.nan_to_num(boxes)
    s0, s1, s2 = (np.zeros(weight.shape) for _ in range(3))
    y0, y1 = np.zeros(boxes.shape), np.zeros(boxes.shape)
    for d in [*range(-reach, 0), *range(1, reach + 1)]:
        w, z = np.zeros(weight.shape), np.zeros(boxes.shape)
        here = slice(-d, None) if d < 0 else slice(None, count - d)
        there = slice(None, count + d) if d < 0 else slice(d, None)
        w[here], z[here] = weight[there], boxes[there]
        w *= np.exp(-abs(d) / decay)
        s0 += w
        s1 += w * d
        s2 += w * d * d
        y0 += w[..., None] * z
        y1 += w[..., None] * z * d
    s2 = s2 + stiffness * s0
    determinant = s0 * s2 - s1 * s1
    known = (s0 > 1e-4) & (determinant > 1e-9)
    fit = (s2[..., None] * y0 - s1[..., None] * y1) / np.where(known, determinant, 1.0)[..., None]
    fit = np.where(known[..., None], fit, np.nan)
    half = np.exp(fit[..., 2:]) / 2
    return np.concatenate((fit[..., :2] - half, fit[..., :2] + half), -1), s0


class _Persons:
    """Where each person is in each frame, and where each person is expected."""

    def __init__(self, video: Video, person, count):
        self.video, self.count = video, count
        frames, boxes = video.frames, video.boxes
        self.last = last = int(frames.max()) + 2
        rows = np.flatnonzero(person >= 0)
        self.row = np.full((last, count), -1)
        self.row[frames[rows], person[rows]] = rows
        there = self.row >= 0
        covered = np.minimum(np.nan_to_num(video.covered, nan=1.0)[self.row], 1)
        size = np.maximum(boxes[:, 2:] - boxes[:, :2], 2)
        shape = np.c_[(boxes[:, :2] + boxes[:, 2:]) / 2, np.log(size)]
        shape = np.where(there[..., None], shape[self.row], np.nan)
        free = np.where(there, (1 - covered) ** 2 + 0.03, 0.0)
        clear = np.where(there & (covered < 0.25), 1.0, 0.0)
        self.nearby, _ = expected_boxes(shape, free, 6, 3.0, 1.0)
        self.clear, self.amount = expected_boxes(shape, clear, 30, 10.0, 4.0)
        self.before, self.after = np.full((last, count), -1), np.full((last, count), -1)
        for t in range(1, last):
            self.before[t] = np.where(there[t - 1], t - 1, self.before[t - 1])
        for t in range(last - 2, -1, -1):
            self.after[t] = np.where(there[t + 1], t + 1, self.after[t + 1])
        time = np.arange(last)[:, None]
        early, late = self.before >= 0, self.after >= 0
        self.possible = (
            there
            | (early & (time - self.before <= SEEN_NEARBY))
            | (late & (self.after - time <= SEEN_NEARBY))
            | (early & late & (self.after - self.before <= SHORT_ABSENCE))
        )

    def pairs(self, person):
        """The rows and the persons to compare."""
        boxes, frames = self.video.boxes, self.video.frames
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        height = boxes[:, 3] - boxes[:, 1]
        rows, persons = [], []
        for frame in np.unique(frames):
            here = np.flatnonzero(frames == frame)
            who = np.flatnonzero(self.possible[frame])
            if not len(who):
                continue
            expected = [part[frame, who] for part in (self.nearby, self.clear)]
            overlap = np.maximum(
                *(
                    box_iou(boxes[here][:, None], np.nan_to_num(e, nan=FAR_AWAY)[None])
                    for e in expected
                )
            )
            places = [(e[:, :2] + e[:, 2:]) / 2 for e in expected]
            for time in (self.before[frame, who], self.after[frame, who]):
                row = self.row[np.maximum(time, 0), who]
                places.append(np.where((time >= 0)[:, None], center[np.maximum(row, 0)], np.nan))
            distance = np.full(overlap.shape, np.inf)
            for place in places:
                step = np.hypot(*np.moveaxis(center[here][:, None] - place[None], -1, 0))
                distance = np.fmin(distance, step / height[here][:, None])
            close = (overlap > 0.12) | (person[here][:, None] == who[None]) | (distance < 0.9)
            i, j = np.nonzero(close)
            rows.append(here[i])
            persons.append(who[j])
        if not rows:
            return np.zeros(0, int), np.zeros(0, int)
        return np.concatenate(rows), np.concatenate(persons)


def _carried(video, persons: _Persons, rows, person, objects: Objects):
    """How the objects of each row agree with those of the person before and after: four shares,
    then one share per family and for the identity of the readers, before and after."""
    covered = np.minimum(np.nan_to_num(video.covered, nan=1.0), 1)
    time, own = video.frames[rows], objects.of_row[rows]
    sums = []
    for side in (-1, 1):
        for steps in (NEAR, FAR):
            same, known = np.zeros(own.shape), np.zeros(own.shape)
            for step in steps:
                t = time + side * step
                inside = (t >= 0) & (t < persons.last)
                other = np.where(inside, persons.row[np.clip(t, 0, persons.last - 1), person], -1)
                there = np.maximum(other, 0)
                weight = np.where(other >= 0, 1.05 - covered[there], 0.0)[:, None]
                carried = objects.of_row[there]
                valid = (carried >= 0) & (own >= 0)
                same += weight * (valid & (carried == own))
                known += weight * valid
            sums.append((same, known))
    shares = []
    for same, known in sums:
        share = np.where(known > 0, same / np.maximum(known, 1e-9), 0.0)
        voters = (known > 0).sum(1)
        shares.append(np.where(voters > 0, share.sum(1) / np.maximum(voters, 1), np.nan))
    by_family = []
    for near, far in (sums[:2], sums[2:]):
        same, known = (a + 0.5 * b for a, b in zip(near, far))
        for family in np.vstack(
            (
                np.c_[objects.families, np.zeros(len(objects.families), bool)],
                [False] * objects.families.shape[1] + [True],
            )
        ):
            total = known[:, family].sum(1)
            share = same[:, family].sum(1) / np.maximum(total, 1e-9)
            by_family.append(np.where(total > 0, share, np.nan))
    return shares, by_family


def _mean_known(a, b):
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, (a + b) / 2))


def _log_ratio(a, b):
    ratio = np.maximum(a, 2) / np.maximum(np.nan_to_num(b, nan=1.0), 2)
    return np.where(np.isfinite(b), np.log(ratio), np.nan)


def describe(video: Video, person, count, piece, evidence: Sequence[Objects]):
    """The pairs of a box and a person that are open to doubt, and their features.

    person: 0 to count - 1 for each row, anything else for a row without a person. piece: the
    piece of each row. evidence: the passes attached to the rows, then the masks read on them.
    """
    frames, boxes = video.frames, video.boxes
    person = np.where((person >= 0) & (person < count), person, -1)
    persons = _Persons(video, person, count)
    rows, who = persons.pairs(person)
    time, box = frames[rows], boxes[rows]
    height, width = box[:, 3] - box[:, 1], box[:, 2] - box[:, 0]
    nearby, clear = persons.nearby[time, who], persons.clear[time, who]
    before, after = persons.before[time, who], persons.after[time, who]

    def row_at(t):
        return np.where(t >= 0, persons.row[np.maximum(t, 0), who], -1)

    previous, following = row_at(before), row_at(after)

    def overlap(expected):
        return box_iou(box, np.nan_to_num(expected, nan=FAR_AWAY))

    near_iou = overlap(nearby)
    clear_iou = np.where(np.isnan(clear[:, 0]), np.nan, overlap(clear))
    iou_before, iou_after = (
        np.where((row >= 0) & (gap <= 15), box_iou(box, boxes[np.maximum(row, 0)]), np.nan)
        for row, gap in ((previous, time - before), (following, after - time))
    )
    current = person[rows] == who
    fit = np.maximum(near_iou, np.nan_to_num(clear_iou))
    other_fit, own_fit = np.zeros(len(frames)), np.zeros(len(frames))
    np.maximum.at(other_fit, rows[~current], fit[~current])
    np.maximum.at(own_fit, rows[current], near_iou[current])
    doubt = ~((own_fit > 0.55) & (other_fit < 0.3))[rows]

    moment = time.astype("i8") * 1000 + who
    taken = persons.row[time, who]
    expected_height = nearby[:, 3] - nearby[:, 1]
    x = np.full((len(rows), len(FEATURES)), np.nan)
    x[:, 0], x[:, 1], x[:, 2], x[:, 3] = near_iou, clear_iou, iou_before, iou_after
    x[:, 8] = np.where(previous >= 0, piece[np.maximum(previous, 0)] == piece[rows], np.nan)
    x[:, 9] = np.where(following >= 0, piece[np.maximum(following, 0)] == piece[rows], np.nan)
    x[:, 10] = np.where(before >= 0, np.minimum(time - before, 99), 99)
    x[:, 11] = np.where(after >= 0, np.minimum(after - time, 99), 99)
    x[:, 12] = (taken >= 0) & (taken != rows)
    x[:, 13] = current
    x[:, 14] = _log_ratio(height, expected_height)
    x[:, 15] = _log_ratio(width, nearby[:, 2] - nearby[:, 0])
    x[:, 16] = _log_ratio(height, clear[:, 3] - clear[:, 1])
    x[:, 17] = ((box[:, 0] + box[:, 2]) - (nearby[:, 0] + nearby[:, 2])) / 2 / height
    x[:, 18] = ((box[:, 1] + box[:, 3]) - (nearby[:, 1] + nearby[:, 3])) / 2 / height
    x[:, 19] = np.nan_to_num(video.covered, nan=1.0)[rows]
    x[:, 21], x[:, 22] = best_other(near_iou, rows), best_other(clear_iou, rows)
    x[:, 25], x[:, 26] = best_other(near_iou, moment), best_other(clear_iou, moment)
    x[:, 28] = np.bincount(rows, minlength=len(frames))[rows]
    x[:, 29] = np.minimum(persons.amount[time, who], 9)
    place = [(box[:, k] - e[:, k]) / height for e in (nearby, clear) for k in range(4)]
    for e in (nearby, clear):
        foot, tall = e[:, 3], e[:, 3] - e[:, 1]
        other = best_other(np.where(np.isfinite(foot), foot, -1e4), rows)
        place.append((foot - np.where(np.isfinite(foot), other, np.nan)) / height)
        other = best_other(np.where(np.isfinite(tall), tall, -1.0), rows)
        place.append(tall / np.maximum(other, 1.0))

    readings, kept = [], []
    for objects in evidence:
        shares, by_family = _carried(video, persons, rows, who, objects)
        early, late = _mean_known(*shares[:2]), _mean_known(*shares[2:])
        low, high = np.nan_to_num(early, nan=0.3), np.nan_to_num(late, nan=0.3)
        columns = [
            *shares,
            best_other(early, rows),
            best_other(late, rows),
            best_other((low + high) / 2, moment),
            np.minimum(np.abs(low - high), 1),
            *by_family,
        ]
        readings.append(np.column_stack(columns))
        likely = (np.nan_to_num(early) > 0.2) | (np.nan_to_num(late) > 0.2)
        kept.append(doubt & (current | (fit > 0.12) | likely))
    passes = [(objects.of_row[rows] >= 0).sum(1) for objects in evidence]
    x[:, 20] = np.where(kept[0], passes[0], passes[-1])
    for reading, keep in zip(readings, kept):
        reading[~keep] = np.nan
    x[:, OF_OBJECTS] = readings[0][:, : len(OF_OBJECTS)]
    features = np.column_stack((x, readings[0][:, len(OF_OBJECTS) :], *place, *readings[1:]))
    keep = np.any(kept, 0)
    order = np.lexsort((who[keep], rows[keep]))
    return rows[keep][order], who[keep][order], features[keep][order].astype("f4")


def rewrite(frames, person, count, rows, who, score, nobody=NOBODY):
    """Give each person at most one box in each frame. Only the rows in `rows` change. A row left
    without a person receives an identity of its own."""
    if not len(rows):
        return person.astype(int).copy()
    out = person.astype(int).copy()
    open_rows = np.zeros(len(person), bool)
    open_rows[rows] = True
    fixed = np.flatnonzero(~open_rows & (person < count))
    taken = set(zip(frames[fixed].tolist(), person[fixed].tolist()))
    out[open_rows] = WITHOUT_PERSON + np.flatnonzero(open_rows)
    order = np.argsort(frames[rows], kind="stable")
    rows, who, score = rows[order], who[order], score[order]
    time = frames[rows]
    bounds = np.flatnonzero(np.r_[True, np.diff(time) != 0, True])
    for first, last in zip(bounds[:-1], bounds[1:]):
        boxes, i = np.unique(rows[first:last], return_inverse=True)
        persons, j = np.unique(who[first:last], return_inverse=True)
        cost = np.full((len(boxes), len(persons) + len(boxes)), 1e3)
        cost[np.arange(len(boxes)), len(persons) + np.arange(len(boxes))] = -nobody
        blocked = [(int(time[first]), int(p)) in taken for p in who[first:last]]
        cost[i, j] = np.where(blocked, 1e3, -score[first:last])
        a, b = linear_sum_assignment(cost)
        good = (b < len(persons)) & (cost[a, b] < 900)
        out[boxes[a[good]]] = persons[b[good]]
    return out


class ContactModel:
    """The average of a few boosted trees, each of which sees half of the features at a split."""

    def __init__(self, trees=()):
        self.trees = list(trees)

    def fit(self, features, own, members=5):
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.trees = [
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=31,
                min_samples_leaf=60,
                l2_regularization=5.0,
                max_features=0.5,
                random_state=seed,
                early_stopping=False,
            ).fit(features, own)
            for seed in range(members)
        ]
        return self

    def score(self, features):
        return np.mean([tree.decision_function(features) for tree in self.trees], 0)


def decide(video: Video, person, count, piece, evidence, models):
    """The person of each row after one decision per model."""
    for model in models:
        rows, who, features = describe(video, person, count, piece, evidence)
        score = model.score(features) if len(rows) else np.zeros(0)
        person = rewrite(video.frames, person, count, rows, who, score)
    return person
