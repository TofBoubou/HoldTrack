"""Give a name to the persons whom the detectors see and nobody claims.

A detection that lies on no row may be a person who is absent from the tracks. These detections
are linked into sequences. For each sequence and each absent person, 32 numbers say how much they
look alike, how well the sequence continues the path of the person, and how clear the detections
are. Two models answer two questions: is somebody there, and is it this person? A sequence is
written when the expected gain is high enough. The appearance is read by SapiensID.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .missed import SHORT_ABSENCE, Written, _shown_by_passes, add_rows
from .readings import Detections, Groups, merged, unclaimed
from .video import iou, pair

START, CONTINUE = 0.35, 0.1  # mean score that starts a sequence, and that continues it
OVERLAP = 0.65  # largest IoU with a row
LINK, PAUSE = 0.4, 4  # IoU and frames between two detections of a sequence
VIEWS = 4  # portraits of a sequence
LONG_AGO = 999
# Gain of a right name, of a wrong name and of a box where nobody is.
RIGHT, WRONG, NOBODY = 1.8, -0.8, -1.6
LEAST_GAIN = -0.6
FREE = 0.8  # share of the frames where the person must be absent
CLAIMED = 0.6  # IoU with a row: the detection belongs to the row

FEATURES = (
    "resemblance",
    "mean resemblance",
    "lead over the other absent persons",
    "lead over the persons present",
    "rank",
    "absent persons",
    "lead over the neighbor",
    "frames since",
    "frames until",
    "distance before",
    "distance after",
    "passes",
    "length",
    "mean score",
    "best score",
    *(f"score of {name}" for name in ("rf_2xl", "yolo", "yolo_mirrored", "dfine")),
    "iou with a row",
    "covered",
    "at the place of an absent person",
    "size",
    "edge",
    "rows",
    "missing rows",
    "rows of the person",
    "ends of the absence",
    "speed",
    "covered at the start",
    "absence",
    "best resemblance",
)
OF_SEQUENCE = (*range(12, 26), 28, 29)  # the features that do not depend on the person


@dataclass
class Sequences:
    """groups: the detections used. kept: their positions among all those that lie on no row, see
    `readings.unclaimed`. overlap, hidden: with the row of the same frame. placed: IoU with a place
    of `places`. members: positions in `groups`, one array per sequence."""

    groups: Groups
    kept: np.ndarray
    overlap: np.ndarray
    hidden: np.ndarray
    placed: np.ndarray
    members: list[np.ndarray]

    @property
    def score(self):
        return self.groups.scores.mean(1)


def places(written: Written, passes, groups: Groups):
    """Where a person who has no row was expected: the frame and the box of each place. The rows
    on which a person is mostly hidden are ignored, as if they had not been written."""
    frames, person, boxes = written.frames, written.person, written.boxes
    ignored = np.zeros(len(frames), bool)
    for rows in written.rows.values():
        hidden = written.hidden[rows] > 0.5
        at = np.flatnonzero(hidden)
        for i, j in zip(at[:-1], at[1:]):
            if 1 < j - i <= 3 and frames[rows[j]] - frames[rows[i]] <= 6:
                hidden[i:j] = True
        if (~hidden).sum() >= 5:
            ignored[rows] = hidden
    clear = Written(frames[~ignored], person[~ignored], boxes[~ignored], hidden=False)
    path = {key: box for key, (box, _) in clear.path().items()}
    shown = {key: _best(by_pass) for key, by_pass in _shown_by_passes(clear, passes).items()}
    present = set(zip(frames.tolist(), person.tolist()))
    out_frames, out_boxes = [], []
    for key in sorted(set(path) | set(shown)):
        if key in present:
            continue
        frame, one = key
        here = groups.at(frame)
        near, scores = groups.boxes[here], groups.scores[here]
        others = boxes[written.at(frame)]
        value = np.zeros(len(near))
        for box, least in ((shown.get(key), 0.4), (path.get(key), 0.3)):
            if box is not None and len(near):
                overlap = iou(box[None], near)[0]
                value = np.maximum(value, overlap * (overlap >= least))
        if len(near):
            taken = iou(near, others).max(1) if len(others) else np.zeros(len(near))
            value = value * (taken < 0.8) * (scores.max(1) >= 0.08)
        if len(near) and value.max() > 0:
            box = near[np.argmax(value * (0.2 + scores.mean(1)))]
        elif key in shown:
            box = shown[key]
        else:
            time = clear.frames[clear.rows[one]]
            k = np.searchsorted(time, frame)
            if not 0 < k < len(time) or time[k] - time[k - 1] > SHORT_ABSENCE + 1:
                continue
            box = path[key]
        out_frames.append(frame)
        out_boxes.append(box)
    return np.array(out_frames, int), np.array(out_boxes, float).reshape(-1, 4)


def _best(by_pass):
    """The box of the first pass that shows the person."""
    return next(by_pass[k][0] for k in (0, 1, 2, 3, 4, 6, 5) if k in by_pass)


def sequences(
    written: Written, readings: Sequence[Detections], passes, before: Written
) -> Sequences:
    """before: the rows before the missed persons were written, see `missed`."""
    groups = unclaimed(readings, written.frames, written.boxes)
    n = len(groups.frames)
    overlap, hidden, placed = np.zeros(n), np.zeros(n), np.zeros(n)
    where, expected = places(before, passes, merged(readings, before.last))
    for frame in np.unique(groups.frames):
        here = groups.at(frame)
        boxes, rows = groups.boxes[here], written.boxes[written.at(frame)]
        if len(rows):
            low = np.maximum(boxes[:, None, :2], rows[None, :, :2])
            high = np.minimum(boxes[:, None, 2:], rows[None, :, 2:])
            area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
            overlap[here] = iou(boxes, rows).max(1)
            hidden[here] = (np.clip(high - low, 0, None).prod(-1) / area[:, None]).max(1)
        near = expected[where == frame]
        if len(near):
            placed[here] = iou(boxes, near).max(1)
    score = groups.scores.mean(1)
    kept = np.flatnonzero((score >= CONTINUE) & (overlap < OVERLAP))
    kept = kept[np.lexsort((-score[kept], groups.frames[kept]))]
    groups = Groups(groups.frames[kept], groups.boxes[kept], groups.scores[kept])
    score = score[kept]
    done, alive = [], []
    for frame in np.unique(groups.frames):
        here = np.arange(*np.searchsorted(groups.frames, [frame, frame + 1]))
        alive = [s for s in alive if frame - groups.frames[s[-1]] <= PAUSE]
        linked = np.zeros(len(here), bool)
        if alive:
            ends = groups.boxes[[s[-1] for s in alive]]
            for i, j in zip(*pair(ends, groups.boxes[here], LINK)):
                alive[i].append(here[j])
                linked[j] = True
        for k in here[~linked]:
            done.append([k])
            alive.append(done[-1])
    members = [np.array(s) for s in done if score[s].max() >= START]
    return Sequences(groups, kept, overlap[kept], hidden[kept], placed[kept], members)


def clearest(found: Sequences, members, most=VIEWS):
    """The members of a sequence to show to SapiensID, spread over its length."""
    value = found.score[members] * (1.2 - found.hidden[members]) * (1.2 - found.overlap[members])
    parts = np.array_split(np.arange(len(members)), min(8, len(members)))
    best = np.array([part[np.argmax(value[part])] for part in parts])
    if len(best) > most:
        best = best[np.linspace(0, len(best) - 1, most).round().astype(int)]
    return members[best]


def _place(box):
    return np.array([(box[0] + box[2]) / 2, box[3]])


def describe(found: Sequences, alike, known_person, written: Written, passes):
    """The sequences, the absent persons and the features of each pair.

    alike: for each sequence, the resemblance of its views to the portraits of the persons, as a
    matrix (views, portraits). known_person: whose portraits they are."""
    frames, person, boxes = written.frames, written.person, written.boxes
    last = written.last + 2
    row_of = {key: k for k, key in enumerate(zip(frames.tolist(), person.tolist()))}
    shown = {key: _best(by_pass) for key, by_pass in _shown_by_passes(written, passes).items()}
    for key, (box, beyond) in written.path().items():
        if not beyond and key not in shown and written.absence(*key) <= SHORT_ABSENCE + 1:
            shown[key] = box
    count = np.bincount(frames, minlength=last)
    usual = np.array([np.median(count[max(1, f - 60) : f + 61]) for f in range(last)])
    height = boxes[:, 3] - boxes[:, 1]
    tall = np.array([np.median(height[written.at(f)]) if count[f] else 0 for f in range(last)])
    pairs, features = [], []
    for number, members in enumerate(found.members):
        when, box = found.groups.frames[members], found.groups.boxes[members]
        looks = {}
        for one in written.rows:
            own = alike[number][:, known_person == one]
            if own.shape[1]:
                best = np.sort(own, 1)[:, ::-1]
                looks[one] = best[:, :5].mean(), own.mean(), best[:, :1].mean()
        there = {one: np.mean([(int(f), one) in row_of for f in when]) for one in looks}
        absent = [one for one in looks if there[one] <= 0.2]
        present = max((looks[one][0] for one in looks if there[one] >= 0.5), default=0)
        neighbors = []
        for f, b in zip(when, box):
            here = written.at(f)
            if here.stop > here.start:
                overlap = iou(b[None], boxes[here])[0]
                best = overlap.argmax()
                neighbors.append(person[here.start + best] if overlap[best] > 0.1 else -1)
        neighbor = np.bincount(np.array(neighbors) + 1).argmax() - 1 if neighbors else -1
        neighbor = looks.get(int(neighbor), (0,))[0]
        size = np.median(box[:, 3] - box[:, 1])
        ranking = sorted(absent, key=lambda one: -looks[one][0])
        score = found.score[members]
        of_sequence = [
            len(members),
            score.mean(),
            score.max(),
            *found.groups.scores[members].mean(0),
            found.overlap[members].mean(),
            found.hidden[members].mean(),
            (found.placed[members] >= 0.5).mean(),
            size / max(1, np.median(tall[when])),
            min(box[:, 0].min(), written.right - box[:, 2].max()) / size,
            count[when].mean(),
            (usual[when] - count[when]).mean(),
        ]
        for one in absent:
            life = frames[written.rows[one]]
            i, j = np.searchsorted(life, when[0]), np.searchsorted(life, when[-1], "right")
            since = when[0] - life[i - 1] if i else LONG_AGO
            until = life[j] - when[-1] if j < len(life) else LONG_AGO
            before = after = -1
            if i:
                row = row_of[int(life[i - 1]), one]
                before = np.hypot(*(_place(boxes[row]) - _place(box[0]))) / size
            if j < len(life):
                row = row_of[int(life[j]), one]
                after = np.hypot(*(_place(boxes[row]) - _place(box[-1]))) / size
            carried = [
                iou(b[None], shown[int(f), one][None])[0, 0] >= 0.5 if (int(f), one) in shown else 0
                for f, b in zip(when, box)
            ]
            look, mean, top = looks[one]
            best = max((looks[other][0] for other in absent if other != one), default=0)
            features.append(
                [
                    look,
                    mean,
                    look - best,
                    look - present,
                    ranking.index(one),
                    len(absent),
                    look - neighbor,
                    min(since, LONG_AGO),
                    min(until, LONG_AGO),
                    min(before, 9),
                    min(after, 9),
                    np.mean(carried),
                    *of_sequence,
                    len(life),
                    float(i > 0) + float(j < len(life)),
                    min(before / max(1, since), 9) if i else -1,
                    found.hidden[members[0]],
                    1 - there[one],
                    top,
                ]
            )
            pairs.append((number, one))
    return (
        np.array(pairs, int).reshape(-1, 2),
        np.array(features, "f4").reshape(-1, len(FEATURES)),
    )


def about_sequences(pairs, features):
    """The features of each sequence for the first question: its own, and the best that the absent
    persons say."""
    numbers = np.unique(pairs[:, 0])
    out = []
    for number in numbers:
        x = features[pairs[:, 0] == number]
        near = np.minimum(np.where(x[:, 7] <= 5, x[:, 9], 9), np.where(x[:, 8] <= 5, x[:, 10], 9))
        out.append(
            np.r_[
                x[0, OF_SEQUENCE],
                near.min(),
                x[:, 11].max(),
                x[:, 0].max(),
                x[:, 3].max(),
                np.minimum(x[:, 7], x[:, 8]).min(),
                (x[:, 7] + x[:, 8]).min(),
                len(x),
            ]
        )
    return numbers, np.array(out, "f4").reshape(len(numbers), -1)


class YesNo:
    """The average of boosted trees and of a logistic regression."""

    def __init__(self, trees=(), linear=None):
        self.trees, self.linear = list(trees), linear

    def fit(self, features, answer, weight, steps=800):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.trees = [
            HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.05,
                max_leaf_nodes=8,
                min_samples_leaf=40,
                l2_regularization=10.0,
                max_features=0.5,
                random_state=seed,
            ).fit(features, answer, sample_weight=weight)
            for seed in range(3)
        ]
        self.linear = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=steps))
        self.linear.fit(features, answer)
        return self

    def chance(self, features):
        if not len(features):
            return np.zeros(0)
        trees = sum(tree.predict_proba(features)[:, 1] for tree in self.trees) / len(self.trees)
        return (trees + self.linear.predict_proba(features)[:, 1]) / 2


@dataclass
class UnclaimedModel:
    somebody: YesNo
    this_person: YesNo

    def gain(self, pairs, features):
        """The expected gain of giving each sequence to each absent person."""
        numbers, x = about_sequences(pairs, features)
        chance = dict(zip(numbers.tolist(), self.somebody.chance(x)))
        there = np.array([chance[k] for k in pairs[:, 0].tolist()])
        own = self.this_person.chance(features)
        total = {k: max(1.0, own[pairs[:, 0] == k].sum()) for k in numbers.tolist()}
        own = own / np.array([total[k] for k in pairs[:, 0].tolist()])
        return RIGHT * there * own + WRONG * there * (1 - own) + NOBODY * (1 - there)


def assign(written: Written, found: Sequences, pairs, gain, least=LEAST_GAIN):
    """The new rows, from the surest sequence to the least sure. A person is in one place."""
    taken = set(zip(written.frames.tolist(), written.person.tolist()))
    frames, boxes = found.groups.frames, found.groups.boxes
    given, rows = set(), []
    for k in np.argsort(-gain):
        if gain[k] < least:
            break
        number, one = pairs[k].tolist()
        if number in given:
            continue
        members = found.members[number]
        if (found.overlap[members] < CLAIMED).mean() < 0.5:
            continue
        free = [m for m in members if (int(frames[m]), one) not in taken]
        if len(free) < FREE * len(members):
            continue
        given.add(number)
        for m in free:
            taken.add((int(frames[m]), one))
            rows.append((frames[m], one, *boxes[m]))
    rows = np.array(rows, float).reshape(-1, 6)
    return add_rows(
        written.frames, written.person, written.boxes, rows[:, 0], rows[:, 1], rows[:, 2:]
    )
