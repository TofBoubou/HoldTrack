"""Decide the identities of a video at once, from all its pieces.

The identities of the readers are the starting point. The pieces that they join stay together
unless another assignment scores higher over the whole video, see `search`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .pieces import Pieces, cut
from .search import FORBIDDEN, Assignment, Cue
from .similarity import Portraits, offers
from .successions import Successions, describe, plausible
from .video import Video, most

KINDS = ("upper_body", "legs", "face")  # of portraits
SIDE = 12  # boxes read on each side to attach a short piece
UNATTACHED = 10**6


@dataclass
class Weights:
    """What each term of the score weighs. Learned by `training.weights`.

    link: likelihood of the succession, and next piece of the identity. last and first: a person
    leaves or appears, for how long, at an edge of the image, covered. votes, steepness: kind of
    portrait -> weight and steepness of the whole reading, and of the readings before and after.
    curves: kind of portrait -> a, b, c, d and threshold, see `Cue.match`.
    """

    link: np.ndarray
    last: np.ndarray
    first: np.ndarray
    votes: dict[str, tuple[float, float, float]]
    steepness: dict[str, tuple[float, float, float]]
    curves: dict[str, tuple[float, ...]]
    floor: float = 0.02

    @classmethod
    def from_json(cls, values: Mapping):
        fields = {k: np.array(values[k], float) for k in ("link", "last", "first")}
        kinds = {
            k: {n: tuple(v) for n, v in values[k].items()} for k in ("votes", "steepness", "curves")
        }
        return cls(**fields, **kinds, floor=float(values["floor"]))

    def to_json(self):
        fields = {k: np.asarray(getattr(self, k)).tolist() for k in ("link", "last", "first")}
        kinds = {
            k: {n: [float(x) for x in v] for n, v in getattr(self, k).items()}
            for k in ("votes", "steepness", "curves")
        }
        return {**fields, **kinds, "floor": self.floor}


def ends(successions: Successions, pieces: Pieces, last_frame):
    """How a person leaves after each piece and appears before it: (pieces, 4) each, 0 at the
    start and at the end of the video."""
    long = pieces.long
    leave, appear = np.zeros((len(long), 4)), np.zeros((len(long), 4))
    f = successions.features
    x, y = successions.pairs.T
    edge_after = dict(zip(x.tolist(), f[:, [14, 16]].tolist()))
    edge_before = dict(zip(y.tolist(), f[:, [15, 17]].tolist()))
    for k, piece in enumerate(long):
        if not successions.ends[k]:
            edge, covered = edge_after.get(k, (1.0, 0.0))
            left = max(0, last_frame - pieces.end[piece])
            leave[k] = 1, np.log1p(left) / 5, edge < 0.15, covered
        if not successions.starts[k]:
            edge, covered = edge_before.get(k, (1.0, 0.0))
            passed = max(0, pieces.start[piece])
            appear[k] = 1, np.log1p(passed) / 5, edge < 0.15, covered
    return leave, appear


def link_terms(successions: Successions, likelihood):
    """Likelihood of each succession, and whether it is the next piece of the identity."""
    return np.c_[plausible(successions, likelihood), successions.features[:, 6]]


def cues(portraits: Mapping[str, Portraits], weights: Weights, pieces: int):
    out = []
    for kind in KINDS:
        if kind not in portraits or not len(portraits[kind].piece):
            continue
        order, offer, amount = offers(portraits[kind], pieces)
        out.append(
            Cue(
                portraits[kind].piece[order],
                portraits[kind].weight[order],
                offer,
                amount,
                weights.curves[kind],
                np.array(weights.steepness[kind], float),
                np.array(weights.votes[kind], float),
                floor=weights.floor,
            )
        )
    return out


def readers_persons(pieces: Pieces, successions: Successions):
    """The identities as lists of pieces, cut where no succession is possible."""
    long = pieces.long
    possible = set(map(tuple, successions.pairs.tolist()))
    named = {}
    for k in np.argsort(pieces.start[long], kind="stable").tolist():
        named.setdefault(int(pieces.identity[long[k]]), []).append(k)
    persons = []
    for own in named.values():
        person = [own[0]]
        for k in own[1:]:
            if (person[-1], k) in possible:
                person.append(k)
            else:
                persons.append(person)
                person = [k]
        persons.append(person)
    return persons


def _same_object(video: Video, first, second):
    """Share of the families of passes that carry the same object from one piece to the other."""
    before = np.array([most(c) for c in video.objects[first[-SIDE:]].T])
    after = np.array([most(c) for c in video.objects[second[:SIDE]].T])
    known = (before >= 0) & (after >= 0)
    same = known & (before == after)
    shares = [
        same[f & known].mean() if (f & known).any() else 0.0 for f in video.families if f.any()
    ]
    return float(np.mean(shares))


def name_rows(video: Video, pieces: Pieces, persons):
    """The person of each row. A short piece follows the nearest long piece of its identity, the
    one the passes link it with if there is one on each side. A box that cannot be given to a
    person who already has one in the frame receives an identity of its own."""
    number = np.full(len(pieces.length), -1)
    for person, members in enumerate(persons):
        number[pieces.long[members]] = person
    following = len(persons)
    rows = {}

    def rows_of(k):
        if k not in rows:
            own = np.flatnonzero(pieces.of_row == k)
            rows[k] = own[np.argsort(video.frames[own])]
        return rows[k]

    for identity in np.unique(pieces.identity):
        own = np.flatnonzero(pieces.identity == identity)
        own = own[np.argsort(pieces.start[own])]
        long = [k for k in own if number[k] >= 0]
        if not long:
            number[own] = following
            following += 1
            continue
        for k in own:
            if number[k] >= 0:
                continue
            before = [q for q in long if pieces.start[q] < pieces.start[k]]
            after = [q for q in long if pieces.start[q] > pieces.start[k]]
            if before and after and number[before[-1]] != number[after[0]]:
                x, y = before[-1], after[0]
                left = _same_object(video, rows_of(x), rows_of(k))
                right = _same_object(video, rows_of(k), rows_of(y))
                left -= 0.004 * max(0, pieces.start[k] - pieces.end[x])
                right -= 0.004 * max(0, pieces.start[y] - pieces.end[k])
                number[k] = number[x] if left >= right else number[y]
            else:
                number[k] = number[before[-1]] if before else number[after[0]]
    out = number[pieces.of_row].astype(int)
    order = np.lexsort((-pieces.length[pieces.of_row], out, video.frames))
    again = (np.diff(video.frames[order]) == 0) & (np.diff(out[order]) == 0)
    twice = order[1:][again]
    out[twice] = UNATTACHED + pieces.of_row[twice]
    return out


@dataclass
class Decision:
    """identities: one per row. persons: pieces of each person, as positions in `pieces.long`;
    None if the video has nothing to decide and keeps the identities of the readers."""

    identities: np.ndarray
    pieces: Pieces
    persons: list | None
    changes: int = 0


def decide(video: Video, portraits, model, weights: Weights, pieces=None, successions=None):
    """portraits: kind -> `Portraits`. model: a `successions.SuccessionModel`."""
    pieces = cut(video) if pieces is None else pieces
    successions = describe(video, pieces) if successions is None else successions
    if successions is None:
        return Decision(video.identities.copy(), pieces, None)
    n = len(pieces.long)
    likelihood = link_terms(successions, model.score(successions.features)) @ weights.link
    link = np.full((n, n), FORBIDDEN)
    link[successions.pairs[:, 0], successions.pairs[:, 1]] = likelihood
    leave, appear = ends(successions, pieces, int(video.frames.max()))
    search = Assignment(
        readers_persons(pieces, successions),
        cues(portraits, weights, n),
        link,
        appear @ weights.first,
        leave @ weights.last,
        pieces.start[pieces.long],
    )
    changes = search.climb()
    persons = search.result()
    return Decision(name_rows(video, pieces, persons), pieces, persons, changes)
