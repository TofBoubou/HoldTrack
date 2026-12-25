"""Give each piece to one person, over the whole video.

A partition of the pieces is scored by the association accuracy that the predicted probabilities
lead us to expect. From the current identities, the change that raises the score most is applied
until no change raises it.
"""

from __future__ import annotations

import numpy as np

from .pieces import Pairs
from .scene import Scene, iou

LEAST = 0.15  # probability from which two pieces of different identities are tried together
MOST_CHANGES = 600
SAME_PLACE = 0.45  # IoU of two boxes that one person cannot both have
APART = 9 * 10**7  # identities of the boxes set apart


class Partition:
    """probability: of each pair of `Pairs`. The groups are kept in the order of their pieces."""

    def __init__(self, found: Pairs, probability):
        self.count = np.array([len(p.rows) for p in found.pieces], float)
        self.start = np.array([p.start for p in found.pieces])
        end = np.array([p.end for p in found.pieces])
        n = len(self.count)
        self.known = np.full((n, n), -1.0)
        same_boxes = np.zeros((n, n), bool)
        i, j = found.pairs.T
        self.known[i, j] = self.known[j, i] = probability
        same_boxes[i, j] = same_boxes[j, i] = found.same_boxes > 0
        shared = np.minimum(end[:, None], end) - np.maximum(self.start[:, None], self.start) + 1
        allowed = np.maximum(2, 0.1 * np.minimum(self.count[:, None], self.count))
        self.apart = (shared > allowed) & ~np.eye(n, dtype=bool) & ~same_boxes
        self.expected = self.count + (np.maximum(self.known, 0) * self.count).sum(1)
        self.tried = [
            tuple(pair) for pair, p in zip(found.pairs.tolist(), probability) if p > LEAST
        ]
        self.scores = {}
        groups = {}
        for k, piece in enumerate(found.pieces):
            groups.setdefault(int(piece.identity), []).append(k)
        self.groups = {one: self.in_order(group) for one, group in groups.items()}
        self.owner = {k: one for one, group in self.groups.items() for k in group}

    def in_order(self, group):
        return sorted(group, key=lambda k: (self.start[k], k))

    def possible(self, group):
        return len(group) < 2 or not self.apart[np.ix_(group, group)].any()

    def score(self, group):
        """Expected association accuracy of a group times its number of boxes. Two pieces are as
        likely to be one person as the least that the pieces between them allow."""
        if not len(group):
            return 0.0
        key = tuple(self.in_order(group))
        if key in self.scores:
            return self.scores[key]
        group = np.array(key)
        n, same = len(group), self.known[np.ix_(group, group)].copy()
        links = [max(same[k, k + 1], 0.0) for k in range(n - 1)]
        for i in range(n):
            through = 1.0
            for j in range(i + 1, n):
                through *= links[j - 1]
                same[i, j] = same[j, i] = through if same[i, j] < 0 else max(same[i, j], through)
        same[same < 0] = 0
        np.fill_diagonal(same, 0.0)
        count, total = self.count[group], self.count[group].sum()
        shared = np.minimum(count + same @ count, total)
        union = np.maximum(self.expected[group], shared) + total - shared
        self.scores[key] = value = float((count * shared / union).sum())
        return value

    def changes(self):
        """Every change tried: the identities it touches and the groups it leaves."""
        for one, group in self.groups.items():
            for k in range(1, len(group)):
                yield [one], [group[:k], group[k:]]
            for k in range(1, len(group) - 1):
                yield [one], [group[:k] + group[k + 1 :], [group[k]]]
        for i, j in self.tried:
            one, other = self.owner[i], self.owner[j]
            if one == other:
                continue
            a, b = self.groups[one], self.groups[other]
            at, to = a.index(i) + 1, b.index(j)
            start, rest, before, end = a[:at], a[at:], b[:to], b[to:]
            joined = self.in_order(start + end)
            yield [one, other], [joined, *([rest] if rest else []), *([before] if before else [])]
            if rest and before:
                yield [one, other], [joined, self.in_order(before + rest)]
            if rest or before:
                yield [one, other], [self.in_order(a + b)]
            if len(b) > 1:
                yield [one, other], [self.in_order([*a, j]), [k for k in b if k != j]]
            if len(a) > 1:
                yield [one, other], [self.in_order([*b, i]), [k for k in a if k != i]]

    def climb(self, most=MOST_CHANGES):
        """Apply the best change until none raises the score. Returns the number of changes."""
        value = {one: self.score(group) for one, group in self.groups.items()}
        following = max(self.groups) + 1
        for done in range(most):
            best, chosen = 1e-6, None
            for touched, groups in self.changes():
                gain = sum(map(self.score, groups)) - sum(value[one] for one in touched)
                if gain > best and all(map(self.possible, groups)):
                    best, chosen = gain, (touched, groups)
            if chosen is None:
                return done
            touched, groups = chosen
            for one in touched:
                del self.groups[one], value[one]
            free = list(touched)
            for group in sorted(groups, key=lambda group: -self.count[group].sum()):
                one = free.pop(0) if free else following
                following += one == following
                self.groups[one] = self.in_order(group)
                value[one] = self.score(group)
                self.owner.update(dict.fromkeys(group, one))
        return most

    def identities(self):
        return np.array([self.owner[k] for k in range(len(self.count))])


def name_rows(scene: Scene, found: Pairs, identities):
    """The identity of each row. Of two boxes of one person in a frame, the longer piece keeps the
    name; the other box is dropped (-1) if it lies on the first, and set apart otherwise."""
    out = identities[found.of_row]
    length = np.array([len(p.rows) for p in found.pieces], float)[found.of_row]
    key = scene.frames * 10**8 + out
    order = np.lexsort((-length, key))
    again = np.r_[False, key[order][1:] == key[order][:-1]]
    first = dict(zip(key[order[~again]].tolist(), order[~again].tolist()))
    for row in order[again]:
        kept = first[int(key[row])]
        close = iou(scene.boxes[row : row + 1], scene.boxes[kept : kept + 1])[0, 0] >= SAME_PLACE
        out[row] = -1 if close else APART + found.of_row[row]
    return out


def decide(scene: Scene, found: Pairs, probability):
    """Frames, identities and boxes of the rows, decided again, and the number of changes."""
    partition = Partition(found, probability)
    changes = partition.climb()
    identity = name_rows(scene, found, partition.identities())
    kept = identity >= 0
    return scene.frames[kept], identity[kept], scene.boxes[kept], changes
