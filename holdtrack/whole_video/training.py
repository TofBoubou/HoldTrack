"""Learn the models of `whole_video` from annotated videos.

The annotated videos are split in groups, and a video is always decided by models that did not
learn from its group. A video without annotation is decided by models learned on all of them.

The annotated person of a box is the one that `video.attach` gives it: in each frame, boxes and
annotated boxes are matched one to one at an IoU of at least 0.5.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

from . import contact, missed, unclaimed
from .identities import KINDS, Weights, ends, link_terms, name_rows
from .pieces import Pieces
from .readings import Groups
from .search import Assignment, Cue
from .successions import SuccessionModel, Successions
from .video import Video, iou, most, pair

STRENGTH = 0.3  # inverse of the penalty on the weights
STEEPER = 2.0  # factor on the steepness of the votes learned on the true lives
FLOOR = 0.02
LEAST_SHOWN = 0.05


def groups(videos: Sequence[str], count=8):
    """The group of each annotated video."""
    order = np.random.default_rng(1).permutation(len(videos))
    return dict(zip(videos, (order % count).tolist()))


def persons_of_pieces(pieces: Pieces, person):
    """The annotated person that each long piece shows most, -1 if there is none."""
    return np.array([most(person[pieces.of_row == k]) for k in pieces.long], int)


def lives(pieces: Pieces, persons):
    """The pieces of each annotated person in the order of time. A piece that ends before the
    previous one is left out."""
    long, out = pieces.long, {}
    for k in np.argsort(pieces.start[long], kind="stable").tolist():
        if persons[k] >= 0:
            life = out.setdefault(int(persons[k]), [])
            if not life or pieces.end[long[k]] > pieces.end[long[life[-1]]]:
                life.append(k)
    return list(out.values())


def succession_examples(pieces: Pieces, successions: Successions, persons):
    """Features, answer and weight of the pairs whose two pieces show an annotated person. The
    answer is whether the second piece is the next one of the person."""
    following, last = np.full(len(persons), -1), {}
    for k in np.argsort(pieces.start[pieces.long], kind="stable").tolist():
        if persons[k] >= 0:
            if persons[k] in last:
                following[last[persons[k]]] = k
            last[persons[k]] = k
    x, y = successions.pairs.T
    kept = (persons[x] >= 0) & (persons[y] >= 0)
    length = pieces.length[pieces.long]
    weight = np.sqrt(np.clip(np.minimum(length[x], length[y]), 5, 300))
    return successions.features[kept], (following[x] == y)[kept], weight[kept]


def succession_model(examples) -> SuccessionModel:
    return SuccessionModel().fit(*(np.concatenate(part) for part in zip(*examples)))


# The weights of the score. The true history of a video must score higher than the histories one
# change away from it: a life cut in two, two lives joined, the end of one life given to another,
# or two ends exchanged.


@dataclass
class Scene:
    """What the score of a video reads. lives: the true ones. link: (pairs, 2). cues: one per
    kind of portrait, None if the video shows none."""

    lives: list[list[int]]
    pieces: Pieces
    successions: Successions
    link: np.ndarray
    leave: np.ndarray
    appear: np.ndarray
    cues: dict[str, Cue | None]


def scene(last_frame, pieces, successions, persons, likelihood, cues) -> Scene:
    """likelihood: score of the successions, by a model that did not learn from the video."""
    leave, appear = ends(successions, pieces, last_frame)
    link = link_terms(successions, likelihood)
    return Scene(lives(pieces, persons), pieces, successions, link, leave, appear, cues)


def _alternatives(scene: Scene):
    """The changes (i, j, u, v, t, w) of `search` that lead from the true history to its
    neighbors, and the number of rows that each one misplaces."""
    possible = set(map(tuple, scene.successions.pairs.tolist()))
    starts, finishes = scene.successions.starts, scene.successions.ends
    length = scene.pieces.length[scene.pieces.long]

    def size(life):
        return int(length[life].sum())

    for i, a in enumerate(scene.lives):
        for u in range(1, len(a)):
            smaller = min(size(a[:u]), size(a[u:]))
            yield (i, -1, u, len(a), 0, 0), smaller
            for j, b in enumerate(scene.lives):
                if j == i:
                    continue
                if (b[-1], a[u]) in possible and not finishes[b[-1]]:
                    yield (i, j, u, len(a), len(b), len(b)), smaller
                if (a[u - 1], b[0]) in possible and not starts[b[0]]:
                    yield (i, j, u, len(a), 0, len(b)), smaller
                for t in range(1, len(b) if j > i else 1):
                    if (a[u - 1], b[t]) in possible and (b[t - 1], a[u]) in possible:
                        kept = size(a[:u]) + size(b[:t]), size(a[u:]) + size(b[t:])
                        yield (i, j, u, len(a), t, len(b)), min(kept)
        for j, b in enumerate(scene.lives):
            if j != i and (a[-1], b[0]) in possible:
                yield (i, j, len(a), len(a), 0, len(b)), min(size(a), size(b))


def _terms(scene: Scene, position, history):
    """Sum of the terms of the successions and of the ends, None if a succession is impossible."""
    total = np.zeros(10)
    for life in history:
        if life:
            for step in zip(life[:-1], life[1:]):
                if step not in position:
                    return None
                total[:2] += scene.link[position[step]]
            total[2:6] += scene.leave[life[-1]]
            total[6:] += scene.appear[life[0]]
    return total


def _true_assignment(scene: Scene, cues, steepness):
    """The true history, among the pieces that it holds."""
    kept = np.array(sorted(k for life in scene.lives for k in life))
    place = np.full(len(scene.pieces.long), -1)
    place[kept] = np.arange(len(kept))
    reduced = []
    for kind, cue in cues.items():
        shown = place[cue.piece] >= 0
        reduced.append(
            replace(
                cue,
                piece=place[cue.piece[shown]],
                weight=cue.weight[shown],
                offer=cue.offer[kept][:, shown],
                amount=cue.amount[kept],
                steepness=np.array(steepness[kind], float),
                importance=np.ones(3),
                floor=FLOOR,
            )
        )
    zero = np.zeros(len(kept))
    link = np.zeros((len(kept), len(kept)))
    start = scene.pieces.start[scene.pieces.long[kept]]
    persons = [place[life].tolist() for life in scene.lives]
    return Assignment(persons, reduced, link, zero, zero, start)


def _shown(scene: Scene):
    return {k: cue for k, cue in scene.cues.items() if cue is not None and len(cue.piece)}


def margins(scene: Scene):
    """Kind of portrait -> (3, pieces): how much better each piece matches its true person than
    the others, 0 where the person shows nothing apart from the piece."""
    cues = _shown(scene)
    if sum(map(len, scene.lives)) < 2:
        return {}
    truth = _true_assignment(scene, cues, {kind: np.ones(3) for kind in cues})
    out = {}
    for kind, cue, margin in zip(cues, truth.cues, truth.margins()):
        amount = np.array([cue.amount[person.pieces].sum() for person in truth.persons])
        others = amount[truth.owner[cue.shown]] - cue.amount[cue.shown]
        margin = np.where(np.isfinite(margin), margin, 0.0)
        margin[:, others < LEAST_SHOWN] = 0
        out[kind] = margin
    return out


def steepness(scenes: Sequence[Scene], kinds=KINDS):
    """Kind of portrait -> steepness of the votes for each reading. The probability that a piece
    belongs to its person is a logistic function of the margin, with a floor. Each video counts
    as much as the others."""
    found = [margins(s) for s in scenes]
    out = {}
    for kind in kinds:
        out[kind] = []
        for reading in range(3):
            values = [m[kind][reading] for m in found if kind in m]
            values = [v[np.abs(v) > 1e-6] for v in values]
            values = [v for v in values if len(v)]
            weight = np.concatenate([np.full(len(v), 1 / len(v)) for v in values])
            margin, weight = np.concatenate(values), weight / weight.sum()

            def loss(p, margin=margin, weight=weight):
                turn, floor = np.clip(np.exp(p[0]) * margin, -40, 40), 1 / (1 + np.exp(-p[1]))
                return -(weight * np.log((1 - floor) / (1 + np.exp(-turn)) + floor / 2)).sum()

            options = {"maxiter": 400, "xatol": 0.01, "fatol": 1e-5}
            fits = [
                minimize(loss, [start, -3.0], method="Nelder-Mead", options=options)
                for start in (-1.0, 0.0, 1.0)
            ]
            best = min(fits, key=lambda fit: fit.fun)
            out[kind].append(STEEPER * float(np.exp(best.x[0])))
    return {kind: tuple(values) for kind, values in out.items()}


def weight_examples(scene: Scene, steepness, kinds=KINDS):
    """What the true history has more than each of its neighbors, and the weight of each
    comparison: the 10 terms of the successions and of the ends, then for each kind of portrait
    the votes of the whole reading, then those of the readings before and after together."""
    cues = _shown(scene)
    empty = np.zeros((0, 10 + 2 * len(kinds))), np.zeros(0)
    if sum(map(len, scene.lives)) < 2:
        return empty
    truth = _true_assignment(scene, cues, steepness)
    position = {tuple(p): k for k, p in enumerate(scene.successions.pairs.tolist())}
    rows, weights = [], []
    for (i, j, *bounds), size in _alternatives(scene):
        u, v, t, w = bounds
        a, b = scene.lives[i], scene.lives[j] if j >= 0 else []
        now = _terms(scene, position, [a, b])
        after = _terms(scene, position, [a[:u] + b[t:w] + a[v:], b[:t] + a[u:v] + b[w:]])
        if now is None or after is None:
            continue
        votes = np.zeros((len(kinds), 3))
        changed = truth.votes_after(i, j, np.array([bounds]))
        for kind, before, other in zip(cues, truth.votes, changed):
            votes[kinds.index(kind)] = before - other[0]
        rows.append(np.r_[now - after, votes[:, 0], votes[:, 1] + votes[:, 2]])
        weights.append(np.sqrt(np.clip(size, 5, 600)))
    return (np.array(rows), np.array(weights)) if rows else empty


def fit_weights(examples, steepness, curves, kinds=KINDS) -> Weights:
    """A logistic regression without a constant. The likelihood of the successions and the votes
    can only count in favor of a history."""
    differences, weight = (np.concatenate(part) for part in zip(*examples))
    scale = differences.std(0) + 1e-6
    z, weight = differences / scale, weight / weight.sum()
    penalty = 1 / (STRENGTH * len(z))

    def loss(w):
        score = z @ w
        value = (weight * np.logaddexp(0, -score)).sum() + penalty * (w @ w) / 2
        return value, penalty * w - z.T @ (weight / (1 + np.exp(score)))

    bounds = [(0, None) if k == 0 or k >= 10 else (None, None) for k in range(z.shape[1])]
    start = np.full(z.shape[1], 0.1)
    w = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=bounds).x / scale
    whole, sides = w[10 : 10 + len(kinds)], w[10 + len(kinds) :]
    votes = {kind: (whole[k], sides[k], sides[k]) for k, kind in enumerate(kinds)}
    return Weights(w[:2], w[2:6], w[6:10], votes, steepness, curves, FLOOR)


# The curves that turn a resemblance into a match, see `search.Cue.match`.


def curve_examples(scene: Scene, persons, kind):
    """One row per piece and life: is it the life of the piece, the resemblance, what the piece
    shows and what the life shows. A piece that is in no true life is a life of its own."""
    cue = scene.cues.get(kind)
    if cue is None or not len(cue.piece):
        return np.zeros((0, 4))
    offer, amount, weight = (np.asarray(a, float) for a in (cue.offer, cue.amount, cue.weight))
    inside = {k for life in scene.lives for k in life}
    alone = [[k] for k in range(len(scene.pieces.long)) if k not in inside]
    every = [*scene.lives, *alone]
    owner = {k: i for i, life in enumerate(every) for k in life}
    offers = np.array([offer[life].sum(0) for life in every])
    amounts = np.array([amount[life].sum() for life in every])
    rows = []
    for piece in range(len(scene.pieces.long)):
        own = np.flatnonzero(cue.piece == piece)
        if persons[piece] < 0 or not len(own):
            continue
        offered, shown = offers[:, own].copy(), amounts.copy()
        offered[owner[piece]] -= offer[piece][own]
        shown[owner[piece]] -= amount[piece]
        level = (weight[own] * np.log(np.maximum(offered + cue.prior, 1e-9))).sum(1)
        level = level / weight[own].sum() - np.log(shown + cue.prior)
        same = np.arange(len(every)) == owner[piece]
        kept = (shown > LEAST_SHOWN) & ~(same & np.array([len(life) == 1 for life in every]))
        columns = same, level, np.full(len(every), weight[own].sum()), shown
        rows.append(np.column_stack(columns)[kept])
    return np.concatenate(rows) if rows else np.zeros((0, 4))


def curve(examples):
    """a, b, c, d and threshold of `search.Cue.match`: the log likelihood ratio of the same
    person against another one, with as much weight on both."""
    same, level, own, other = np.concatenate(examples).T
    same = same == 1

    def loss(p):
        slope = np.exp(p[0]) / (
            np.exp(p[1])
            + np.exp(p[2]) / np.maximum(own, 0.02)
            + np.exp(p[3]) / np.maximum(other, 0.02)
            + 1e-3
        )
        ratio = np.clip(slope * (level - p[4]), -40, 40)
        value = np.logaddexp(0, -ratio[same]).mean() + np.logaddexp(0, ratio[~same]).mean()
        return value + 1e-3 * (p**2).sum()

    options = {"maxiter": 900, "xatol": 0.01, "fatol": 1e-5}
    fits = [
        minimize(loss, [first, 0.0, 0.0, 0.0, last], method="Nelder-Mead", options=options)
        for first in (0.0, 1.0)
        for last in (0.0, 1.0)
    ]
    p = min(fits, key=lambda fit: fit.fun).x
    return tuple(map(float, (np.exp(p[0]), np.exp(p[1]) + 1e-3, np.exp(p[2]), np.exp(p[3]), p[4])))


# The three stages that work on the rows.


def person_of_identities(identities, count, person):
    """The annotated person that each identity shows most, -9 if there is none."""
    out = np.full(count, -9)
    for k in range(count):
        shown = person[(identities == k) & (person >= 0)]
        if len(shown):
            out[k] = np.bincount(shown).argmax()
    return out


def contact_examples(video: Video, pieces: Pieces, person, evidence, models=()):
    """Features and answer of the pairs of a box and a person around the contacts, from the true
    lives. models: those of the decisions made before this one."""
    true = lives(pieces, persons_of_pieces(pieces, person))
    identities = name_rows(video, pieces, true)
    known = person_of_identities(identities, len(true), person)
    identities = contact.decide(video, identities, len(true), pieces.of_row, evidence, models)
    rows, who, features = contact.describe(video, identities, len(true), pieces.of_row, evidence)
    shown = person[rows] >= 0
    return features[shown], (known[who] == person[rows])[shown]


def detection_counts(frames, boxes, annotation):
    """(3, thresholds) annotated boxes found, boxes that show nobody and annotated boxes missed, at
    the IoU thresholds of HOTA."""
    at, _, where = annotation
    thresholds = np.arange(0.05, 0.99, 0.05)
    found = np.zeros(len(thresholds))
    for frame in np.intersect1d(frames, at):
        ours, true = boxes[frames == frame], where[at == frame]
        i, j = pair(ours, true, thresholds[0])
        overlap = iou(ours, true)[i, j]
        found += (overlap[:, None] >= thresholds - 1e-9).sum(0)
    return np.array([found, len(frames) - found, len(at) - found])


def missed_examples(found: missed.Candidates, frames, person, annotated, annotation):
    """The IoU of each candidate with the person that it stands for, 0 if a row shows the person
    already. annotated: the annotated person of each row. annotation: frames, persons and boxes.

    The person is the one that the closest row of the same identity shows."""
    at, who, where = annotation
    known = set(zip(frames[annotated >= 0].tolist(), annotated[annotated >= 0].tolist()))
    place = {(int(t), int(p)): k for k, (t, p) in enumerate(zip(at, who))}
    rows = {}
    for k in np.unique(found.person):
        own = np.flatnonzero((person == k) & (annotated >= 0))
        rows[int(k)] = own[np.argsort(frames[own], kind="stable")]
    out = np.zeros(len(found.frame))
    for n, (frame, one) in enumerate(zip(found.frame.tolist(), found.person.tolist())):
        own = rows[one]
        if not len(own):
            continue
        key = frame, int(annotated[own[np.argmin(np.abs(frames[own] - frame))]])
        if key in place and key not in known:
            out[n] = iou(found.boxes[[n]], where[[place[key]]])[0, 0]
    return out


def unclaimed_examples(
    found: unclaimed.Sequences, every: Groups, pairs, frames, person, annotated, annotation
):
    """For each sequence, does it show an annotated person that no row shows? For each pair of a
    sequence and a person, is it this one? every: all the detections that lie on no row."""
    at, who, where = annotation
    known = set(zip(frames[annotated >= 0].tolist(), annotated[annotated >= 0].tolist()))
    free = np.array([key not in known for key in zip(at.tolist(), who.tolist())], bool)
    shows = np.full(len(every.frames), -1)
    for frame in np.unique(every.frames):
        here, missing = every.at(frame), np.flatnonzero(free & (at == frame))
        if len(missing):
            i, j = pair(every.boxes[here], where[missing], 0.5)
            shows[here.start + i] = who[missing[j]]
    shows = shows[found.kept]
    written = {
        int(p): int(np.bincount(person[annotated == p]).argmax())
        for p in np.unique(annotated[annotated >= 0])
    }
    somebody, right = np.zeros(len(found.members), bool), np.full(len(found.members), -1)
    for k, members in enumerate(found.members):
        here = shows[members]
        somebody[k] = (here >= 0).mean() >= 0.5
        if somebody[k]:
            right[k] = written.get(most(here), -7)
    return somebody, right[pairs[:, 0]] == pairs[:, 1]


def unclaimed_model(examples) -> unclaimed.UnclaimedModel:
    """examples: for each video, the pairs, their features and `unclaimed_examples`. The second
    question is learned on the sequences that show somebody."""
    sequence, person = [], []
    for pairs, features, somebody, right in examples:
        numbers, x = unclaimed.about_sequences(pairs, features)
        sequence.append((x, somebody[numbers], np.sqrt(x[:, 0])))
        kept = somebody[pairs[:, 0]]
        person.append((features[kept], right[kept], np.sqrt(features[kept, 12])))
    return unclaimed.UnclaimedModel(
        *(
            unclaimed.YesNo().fit(*(np.concatenate(part) for part in zip(*rows)))
            for rows in (sequence, person)
        )
    )


def cues_of(offers: Mapping[str, tuple], curves, kinds=KINDS) -> dict[str, Cue | None]:
    """offers: kind of portrait -> piece and weight of the portraits, then `similarity.offers`."""
    ones = np.ones(3)
    return {
        kind: Cue(*offers[kind], curves[kind], ones, ones, floor=FLOOR) if kind in offers else None
        for kind in kinds
    }
