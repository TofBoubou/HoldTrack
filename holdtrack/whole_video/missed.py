"""Write the persons who are there and were missed.

A person known before or after a frame may have no box in it, although a pass of SAM 3, the
detector or a mask still shows this person. Each of these gives a candidate box: the box of an
object that was this person, a free detection where this person is expected, the whole body
rebuilt from the visible part of a mask, or the path between the two ends of an absence. Boosted
trees predict how much the detection accuracy gains if the box is written. An absent person
receives the best candidate, if it gains enough.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .masks import resemblance, rows_of_masks
from .readings import Detections
from .video import iou, pair

PASSES = (
    "native",
    "exclusive",
    "guarded",
    "native_2xl",
    "exclusive_2xl",
    "backward",
    "mirrored",
)
FORWARD = range(5)  # the first five passes
BACKWARD, MIRRORED = 5, 6
SHORT_ABSENCE = 30  # frames: the path is a candidate even if nothing shows the person
LONG_ABSENCE = 200  # frames
BEYOND = 20  # frames of the path before the first box of a person and after the last one
MEMORY = 300  # frames during which an object still stands for a person
LEAST_PASSES = 3  # whose masks show the person
LEAST_GAIN = 0.15
SAME_PLACE = 0.7  # IoU of two candidates of one frame
LONG_AGO = 999
SHOWN, MASK, PATH = 0, 1, 2  # sources of a candidate

FEATURES = (
    "forward passes",
    "mirrored pass",
    "backward pass",
    "frames since",
    "frames until",
    "absence",
    "iou with the path",
    "covered",
    "iou with a row",
    "covered by a person in front",
    "height",
    "width over height",
    "edge",
    "run",
    "place in the run",
    "rows",
    "persons alive",
    "iou with the mirrored pass",
    "covered before",
    "covered after",
    "distance to the path",
    "same person on both sides",
    "nearest end",
    "height in pixels",
    "score",
    "iou of the detection with the path",
    "iou of the detection",
    "iou of the detection with a row",
    "free detections",
    "mean score of the absence",
    "best score of the absence",
    "part of the absence detected",
    "beyond the life",
    "rank of the score",
    "masks",
    "iou of the masks",
    "masks inside",
    "size of the masks",
    "masks of the person on both sides",
    "masks on another row",
    "free masks here",
    "masks of others here",
    "frames since a mask",
    "frames until a mask",
    "distance to the masks",
    "source",
    "run of masks",
    "place in the run of masks",
)


@dataclass
class Candidates:
    """One value per candidate. boxes: (n, 4). features: (n, FEATURES). source: see above."""

    frame: np.ndarray
    person: np.ndarray
    boxes: np.ndarray
    features: np.ndarray
    source: np.ndarray


def covered(boxes, others, columns=8, rows=16):
    """Share of each box that the others cover, and that the persons in front cover: those whose
    box ends lower in the image."""
    if not len(others):
        return np.zeros(len(boxes)), np.zeros(len(boxes))
    size = boxes[:, 2:] - boxes[:, :2]
    x = boxes[:, :1] + (np.arange(columns) + 0.5) / columns * size[:, :1]
    y = boxes[:, 1:2] + (np.arange(rows) + 0.5) / rows * size[:, 1:]
    in_x = (x[..., None] >= others[:, 0]) & (x[..., None] <= others[:, 2])
    in_y = (y[..., None] >= others[:, 1]) & (y[..., None] <= others[:, 3])
    inside = in_x[:, :, None] & in_y[:, None]
    front = others[None, :, 3] > boxes[:, 3:4]
    in_front = inside & front[:, None, None]
    return inside.any(-1).mean((1, 2)), in_front.any(-1).mean((1, 2))


class Written:
    """The rows of a video by frame and by person. The rows are sorted by frame."""

    def __init__(self, frames, person, boxes, hidden=True):
        self.frames, self.person, self.boxes = frames, person, boxes
        self.last = int(frames.max())
        self.bounds = np.searchsorted(frames, np.arange(self.last + 3))
        self.rows = {int(k): np.flatnonzero(person == k) for k in np.unique(person)}
        self.lives = np.array([(frames[r[0]], frames[r[-1]]) for r in self.rows.values()])
        self.right = boxes[:, 2].max()
        self.hidden = np.zeros(len(frames))
        for frame in range(self.last + 1 if hidden else 0):
            here = self.at(frame)
            for row in range(here.start, here.stop):
                others = np.r_[here.start : row, row + 1 : here.stop]
                self.hidden[row] = covered(boxes[[row]], boxes[others])[1][0]

    def at(self, frame):
        return slice(self.bounds[frame], self.bounds[frame + 1])

    def persons_at(self, frame):
        return set(self.person[self.at(frame)].tolist())

    def absence(self, frame, person):
        """Frames between the rows before and after an absent person, a large number if none."""
        time = self.frames[self.rows[person]]
        k = np.searchsorted(time, frame)
        return time[k] - time[k - 1] if 0 < k < len(time) else 10**6

    def path(self):
        """Where each absent person is expected: (frame, person) -> box, and whether the frame
        is outside the life of the person."""
        out = {}
        frames, boxes = self.frames, self.boxes

        def place(box):
            return np.array([(box[0] + box[2]) / 2, box[3]])

        for person, rows in self.rows.items():
            time, count = frames[rows], len(rows)
            for i in np.flatnonzero(np.diff(time) > 1):
                first, last, length = boxes[rows[i]], boxes[rows[i + 1]], time[i + 1] - time[i]
                if length > LONG_ABSENCE:
                    continue
                for frame in range(time[i] + 1, time[i + 1]):
                    f = (frame - time[i]) / length
                    out[frame, person] = ((1 - f) * first + f * last, 0)
            if count < 5:
                continue
            for side, i, j in ((-1, 0, min(10, count - 1)), (1, count - 1, max(0, count - 11))):
                speed = (place(boxes[rows[i]]) - place(boxes[rows[j]])) / (time[i] - time[j])
                for step in range(1, BEYOND + 1):
                    frame = time[i] + side * step
                    if 1 <= frame <= self.last and (frame, person) not in out:
                        move = np.r_[speed, speed] * side * step
                        out[frame, person] = (boxes[rows[i]] + move, 1)
        return out


class Claims:
    """The masks of the passes, with the person that each object was before and will be after.

    table: one row per mask, sorted by frame: frame, pass, person before, frames since, person
    after, frames until, row the mask lies on or -1, and the box around the mask.
    """

    def __init__(self, frames, person, boxes, masks: Sequence[np.ndarray]):
        self.passes = len(masks)
        parts = []
        for number, mask in enumerate(masks):
            rows = rows_of_masks(frames, boxes, mask)
            order = np.lexsort((mask[:, 0], mask[:, 1]))
            mask, rows = mask[order], rows[order]
            time, count = mask[:, 0].astype(int), len(mask)
            who = np.where(rows >= 0, person[np.maximum(rows, 0)], -1)
            _, first, size = np.unique(mask[:, 1], return_index=True, return_counts=True)
            first, last = np.repeat(first, size), np.repeat(first + size - 1, size)
            place = np.arange(count)
            before = np.maximum.accumulate(np.where(who >= 0, place, -1))
            before = np.where(before >= first, before, -1)
            after = np.minimum.accumulate(np.where(who >= 0, place, count)[::-1])[::-1]
            after = np.where(after <= last, after, -1)
            columns = [time, np.full(count, number)]
            for near, side in ((before, 1), (after, -1)):
                known = np.maximum(near, 0)
                columns.append(np.where(near >= 0, who[known], -1))
                columns.append(np.where(near >= 0, side * (time - time[known]), 9999))
            parts.append(np.column_stack((*columns, rows, mask[:, 2:6])))
        table = np.concatenate(parts)
        self.table = table[np.argsort(table[:, 0], kind="stable")]

    def at(self, frame):
        return self.table[slice(*np.searchsorted(self.table[:, 0], [frame, frame + 1]))]

    def of(self, frame, person):
        """The masks of the objects of a person in a frame: free, and on the row of another."""
        here = self.at(frame)
        own = ((here[:, 2] == person) & (here[:, 3] <= MEMORY)) | (
            (here[:, 4] == person) & (here[:, 5] <= MEMORY)
        )
        free = here[:, 6] < 0
        return here[own & free], here[own & ~free]

    def absent(self, frame, present):
        """The persons without a row that free masks show: person -> number of passes."""
        out = {}
        here = self.at(frame)
        for mask in here[here[:, 6] < 0]:
            for person, away in ((mask[2], mask[3]), (mask[4], mask[5])):
                if person >= 0 and away <= MEMORY and int(person) not in present:
                    out.setdefault(int(person), set()).add(int(mask[1]))
        return {person: len(passes) for person, passes in out.items()}

    def describe(self, frame, person, box):
        """The last features of a candidate, before its source."""
        here = self.at(frame)
        if not len(here):
            return [0, 0, 0, -1, 0, 0, 0, 0, LONG_AGO, LONG_AGO, -1]
        free, taken = self.of(frame, person)
        shown = set(free[:, 1].tolist())
        elsewhere = len(set(taken[:, 1].tolist()) - shown) / self.passes
        _, overlap, inside = (x[:, 0] for x in resemblance(here[:, 7:11], box[None]))
        nobody = here[:, 6] < 0
        own = (here[:, 2] == person) | (here[:, 4] == person)
        someone = len(set(here[nobody & (overlap >= 0.5), 1].tolist())) / self.passes
        another = len(set(here[nobody & ~own & (inside >= 0.7), 1].tolist())) / self.passes
        if not len(free):
            return [0, 0, 0, -1, 0, elsewhere, someone, another, LONG_AGO, LONG_AGO, -1]
        _, overlap, inside = (x[:, 0] for x in resemblance(free[:, 7:11], box[None]))
        side = np.maximum(free[:, 9:11] - free[:, 7:9], 0)
        area = max(1.0, max(box[2] - box[0], 0) * max(box[3] - box[1], 0))
        away = (free[:, 7:9] + free[:, 9:11]) / 2 - (box[:2] + box[2:]) / 2
        before, after = free[:, 2] == person, free[:, 4] == person
        return [
            len(shown) / self.passes,
            overlap.mean(),
            inside.mean(),
            (side[:, 0] * side[:, 1] / area).mean(),
            (before & after).sum() / self.passes,
            elsewhere,
            someone,
            another,
            np.where(before, free[:, 3], LONG_AGO).min(),
            np.where(after, free[:, 5], LONG_AGO).min(),
            np.hypot(*away.T).mean() / max(1.0, box[3] - box[1]),
        ]


def whole_body(masks, height, width, neighbors):
    """The box of a person from the part that the masks show. The hidden side is the one where a
    neighbor touches the mask, and the size is the one the person had."""
    x1, y1, x2, y2 = np.median(masks, 0)

    def sides(a1, b1, a2, b2):
        w = np.minimum(a2, neighbors[:, 2]) - np.maximum(a1, neighbors[:, 0])
        h = np.minimum(b2, neighbors[:, 3]) - np.maximum(b1, neighbors[:, 1])
        return w, h

    def along(b1, b2):
        w, h = sides(x1, b1, x2, b2)
        return sum(((w > 0) & (h > 0)) * w / (x2 - x1 + 1e-6))

    def beside(a1, a2):
        if not len(neighbors):
            return 0.0
        w, h = sides(a1, y1, a2, y2)
        return (w.clip(0) * h.clip(0)).max() / max(1e-6, (a2 - a1) * (y2 - y1))

    if y2 - y1 < 0.88 * height:
        if along(y1 - 0.1 * height, y1) > along(y2, y2 + 0.1 * height) + 0.3:
            y1 = y2 - height
        else:
            y2 = y1 + height
    if x2 - x1 < 0.8 * width:
        left, right = beside(x1 - 0.25 * width, x1), beside(x2, x2 + 0.25 * width)
        if left > right + 0.15:
            x1 = x2 - width
        elif right > left + 0.15:
            x2 = x1 + width
        else:
            middle = (x1 + x2) / 2
            x1, x2 = middle - width / 2, middle + width / 2
    return np.array([x1, y1, x2, y2])


def _shown_by_passes(written: Written, passes):
    """The boxes of the passes that lie on no row, for the person that their object was before or
    will be after: (frame, person) -> pass -> box, and whether both are the same person."""
    out = {}
    for number, (frames, objects, boxes) in enumerate(passes):
        order = np.lexsort((boxes[:, 1], boxes[:, 0], frames))
        frames, objects, boxes = frames[order], objects[order], boxes[order]
        row = np.full(len(frames), -1)
        bounds = np.searchsorted(frames, np.arange(written.last + 3))
        for frame in range(written.last + 2):
            theirs, ours = slice(*bounds[frame : frame + 2]), written.at(frame)
            if theirs.start < theirs.stop and ours.start < ours.stop:
                i, j = pair(boxes[theirs], written.boxes[ours])
                row[theirs.start + i] = ours.start + j
        for one in np.unique(objects):
            own = np.flatnonzero(objects == one)
            held = own[row[own] >= 0]
            if not len(held):
                continue
            time, who = frames[held], written.person[row[held]].tolist()
            for k in own[row[own] < 0]:
                frame = int(frames[k])
                if frame > written.last + 1:
                    continue
                place = np.searchsorted(time, frame)
                before = who[place - 1] if place else None
                after = who[place] if place < len(held) else None
                present = written.persons_at(frame)
                for person in dict.fromkeys((before, after)):
                    if person is not None and person not in present:
                        shown = out.setdefault((frame, person), {})
                        shown.setdefault(number, (boxes[k], before == after))
    return out


def _runs(keys):
    """Length of the run of consecutive frames of each (frame, person), and the place in it."""
    by_person, out = {}, {}
    for frame, person in keys:
        by_person.setdefault(person, []).append(frame)
    for person, frames in by_person.items():
        frames = np.sort(frames)
        for run in np.split(frames, np.flatnonzero(np.diff(frames) != 1) + 1):
            out.update({(int(f), person): (len(run), k) for k, f in enumerate(run)})
    return out


def _describe(written: Written, frame, person, box, shown, run):
    """The first features of a candidate."""
    frames, boxes = written.frames, written.boxes
    rows = written.rows[person]
    place = np.searchsorted(frames[rows], frame)
    before = rows[place - 1] if place else None
    after = rows[place] if place < len(rows) else None
    since = frame - frames[before] if place else LONG_AGO
    until = frames[after] - frame if after is not None else LONG_AGO
    others = boxes[written.at(frame)]
    near = boxes[rows[max(0, place - 8) : place + 8]]
    tall, wide = np.median(near[:, 3] - near[:, 1]), np.median(near[:, 2] - near[:, 0])
    height, width = box[3] - box[1], box[2] - box[0]
    if place and after is not None:
        f = since / (frames[after] - frames[before])
        path = (1 - f) * boxes[before] + f * boxes[after]
        on_path = iou(box[None], path[None])[0, 0]
        away = np.hypot(*((box[:2] + box[2:]) - (path[:2] + path[2:])) / 2) / tall
    else:
        on_path = away = -1
    forward = sum(k in shown for k in FORWARD)
    hidden, in_front = covered(box[None], others)
    lives = written.lives
    return [
        forward,
        MIRRORED in shown,
        BACKWARD in shown,
        min(since, LONG_AGO),
        min(until, LONG_AGO),
        min(since + until, LONG_AGO),
        on_path,
        hidden[0],
        iou(box[None], others)[0].max() if len(others) else 0.0,
        in_front[0],
        height / tall,
        (width / height) / (wide / tall),
        min(box[0], written.right - box[2], box[1]) / tall,
        *run,
        len(others),
        ((lives[:, 0] <= frame) & (frame <= lives[:, 1])).sum(),
        iou(box[None], shown[MIRRORED][0][None])[0, 0] if forward and MIRRORED in shown else -1,
        written.hidden[before] if place else -1,
        written.hidden[after] if after is not None else -1,
        away,
        np.mean([both for _, both in shown.values()]) if shown else -1,
        min(since, until),
        height,
    ]


def _detected(detections: Detections, frame, box, others, path):
    """The features of a candidate that the detector decides."""
    here = detections.at(frame)
    boxes, scores = detections.boxes[here], detections.scores[here]
    if not len(boxes):
        return [0, 0, 0, 0, 0], 0
    overlap = iou(box[None], boxes)[0]
    taken = iou(boxes, others).max(1) if len(others) else np.zeros(len(boxes))
    free = ((taken < 0.5) & (scores >= 0.3)).sum()
    if overlap.max() < 0.5:
        return [0, 0, 0, 0, free], 0
    best = np.argmax(np.where(overlap >= 0.5, scores * overlap, -1))
    on_path = iou(path[0][None], boxes[[best]])[0, 0] if path is not None else -1
    rank = (scores > scores[best]).sum() - len(others)
    return [scores[best], on_path, overlap[best], taken[best], free], rank


def candidates(frames, person, boxes, passes, detections: Detections, masks) -> Candidates:
    """person: one per row. passes: frames, objects and boxes of each of `PASSES`. masks: of each
    of `masks.PASSES`, see `masks.read_masks`."""
    written = Written(frames, person, boxes)
    path = written.path()
    claims = Claims(frames, person, boxes, masks)
    shown = _shown_by_passes(written, passes)
    for one, rows in written.rows.items():
        time = frames[rows]
        for i in np.flatnonzero(np.diff(time) > 1):
            if time[i + 1] - time[i] <= SHORT_ABSENCE + 1:
                for frame in range(time[i] + 1, time[i + 1]):
                    shown.setdefault((frame, one), {})
    found = [(key, None, SHOWN) for key in sorted(shown)]
    runs = _runs(shown)

    free = {}
    for (frame, one), (expected, _) in path.items():
        if (frame, one) in shown:
            continue
        if frame not in free:
            here = detections.at(frame)
            near, score = detections.boxes[here], detections.scores[here]
            if len(near) and len(others := boxes[written.at(frame)]):
                kept = iou(near, others).max(1) < 0.75
                near, score = near[kept], score[kept]
            free[frame] = near, score
        near, score = free[frame]
        overlap = iou(expected[None], near)[0]
        if len(near) and overlap.max() >= 0.3:
            best = np.argmax(np.where(overlap >= 0.3, score * overlap, -1))
            found.append(((frame, one), near[best], SHOWN))

    known = {key for key, _, _ in found}
    open_places = set(known)
    for frame in range(1, written.last + 1):
        for one, count in claims.absent(frame, written.persons_at(frame)).items():
            if count >= LEAST_PASSES:
                open_places.add((frame, one))
    masked = []
    for frame, one in sorted(open_places):
        own, _ = claims.of(frame, one)
        if len(own):
            rows = written.rows[one]
            place = np.searchsorted(frames[rows], frame)
            near = rows[max(0, place - 12) : place + 12]
            near = near[np.argsort(np.abs(frames[near] - frame), kind="stable")[:9]]
            size = (
                np.median(boxes[near, 3] - boxes[near, 1]),
                np.median(boxes[near, 2] - boxes[near, 0]),
            )
            body = whole_body(own[:, 7:11], *size, boxes[written.at(frame)])
            found.append(((frame, one), body, MASK))
            masked.append((frame, one))
        if (frame, one) not in known and path.get((frame, one), (None, 1))[1] == 0:
            found.append(((frame, one), path[frame, one][0], PATH))
    mask_runs = _runs(masked)

    n = len(found)
    out = Candidates(
        np.array([key[0] for key, _, _ in found], int),
        np.array([key[1] for key, _, _ in found], int),
        np.zeros((n, 4)),
        np.zeros((n, len(FEATURES)), "f4"),
        np.array([source for _, _, source in found], int),
    )
    for k, ((frame, one), box, source) in enumerate(found):
        by_pass, run = {}, (1, 0)
        if box is None:
            by_pass, run = shown[frame, one], runs[frame, one]
            order = [*FORWARD, MIRRORED, BACKWARD]
            box = next((by_pass[p][0] for p in order if p in by_pass), None)
            box = path[frame, one][0] if box is None else box
        elif source != SHOWN:
            run = mask_runs.get((frame, one), run)
        expected = path.get((frame, one))
        others = boxes[written.at(frame)]
        detected, rank = _detected(detections, frame, box, others, expected)
        out.boxes[k] = box
        out.features[k] = [
            *_describe(written, frame, one, box, by_pass, run),
            *detected,
            *(0, 0, 0),
            expected[1] if expected is not None else -1,
            rank,
            *claims.describe(frame, one, box),
            source,
            *mask_runs.get((frame, one), (0, 0)),
        ]
    first = FEATURES.index("score")
    absence = FEATURES.index("mean score of the absence")
    for source in (SHOWN, MASK, PATH):
        for one in np.unique(out.person[out.source == source]):
            own = np.flatnonzero((out.source == source) & (out.person == one))
            own = own[np.argsort(out.frame[own], kind="stable")]
            time, score = out.frame[own], out.features[own, first]
            low, high = np.searchsorted(time, time - 7), np.searchsorted(time, time + 8)
            for k, a, b in zip(own, low, high):
                near = score[a:b]
                out.features[k, absence : absence + 3] = (
                    near.mean(),
                    near.max(),
                    (near >= 0.3).mean(),
                )
    return out


def choose(found: Candidates, gain, least=LEAST_GAIN):
    """The candidates to write: the best one of each absent person, and the best one of the
    persons expected at the same place."""
    taken, places, out = set(), {}, []
    for k in np.argsort(-gain, kind="stable"):
        if gain[k] <= least:
            break
        key = int(found.frame[k]), int(found.person[k])
        if key in taken:
            continue
        here = places.setdefault(key[0], [])
        if here and iou(found.boxes[[k]], np.array(here))[0].max() >= SAME_PLACE:
            continue
        taken.add(key)
        here.append(found.boxes[k])
        out.append(k)
    return np.array(sorted(out), int)


def add_rows(frames, person, boxes, new_frames, new_person, new_boxes):
    """The rows and the new ones, sorted by frame and person."""
    frames = np.r_[frames, new_frames].astype(int)
    person = np.r_[person, new_person].astype(int)
    boxes = np.concatenate((boxes, np.reshape(new_boxes, (-1, 4))))
    order = np.lexsort((person, frames))
    return frames[order], person[order], boxes[order]


def worth(overlap, accuracy):
    """What a written box brings. overlap: its IoU with the missed person, 0 if there is none.
    accuracy: detection accuracy of the tracker at the thresholds 0.05 to 0.95."""
    thresholds = np.arange(0.05, 0.99, 0.05)
    return np.where(overlap[:, None] >= thresholds - 1e-9, 1.0, -accuracy).mean(1)


class MissedModel:
    """The average of a few boosted trees."""

    def __init__(self, trees=()):
        self.trees = list(trees)

    def fit(self, features, gain, members=3):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.trees = [
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=60,
                l2_regularization=5.0,
                max_features=0.6,
                random_state=seed,
            ).fit(features, gain)
            for seed in range(members)
        ]
        return self

    def score(self, features):
        return np.mean([tree.predict(features) for tree in self.trees], 0)


def write(frames, person, boxes, passes, detections, masks, model):
    """The rows with the missed persons."""
    found = candidates(frames, person, boxes, passes, detections, masks)
    if not len(found.frame):
        return frames, person, boxes
    kept = choose(found, model.score(found.features))
    return add_rows(frames, person, boxes, found.frame[kept], found.person[kept], found.boxes[kept])
