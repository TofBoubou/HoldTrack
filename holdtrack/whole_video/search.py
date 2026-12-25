"""Search for the assignment of the pieces to persons that has the highest score.

A person is a list of pieces in the order of time. The score of an assignment is a weighted sum
of three kinds of terms: how likely each piece is to follow the previous piece of its person, how
likely a person is to appear and to leave where the first and the last pieces are, and how much
better each piece matches its person than any other person. The match is read three times, over
the whole video, before the piece and after it.

The search changes one or two persons at a time: it exchanges their pieces from a given time on
or over an interval, cuts a person or merges two. It applies the change that raises the score
most, and stops when no change raises it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

READINGS = ("whole", "before", "after")
FORBIDDEN = -1e6
WORST_LINK = 30.0  # changes that lose more than this on the first two kinds of terms are not tried
INTERVALS = 12  # ends of an interval tried after each start
MOST_CHANGES = 400
LEAST_GAIN = 1e-3
TOGETHER = 256  # changes evaluated at once


@dataclass
class Cue:
    """What the pieces of a video offer to the portraits of one kind.

    piece: the piece of each portrait, in increasing order. weight: one value per portrait.
    offer: (pieces, portraits), how much each piece resembles each portrait, 0 for its own.
    amount: per piece, how much it shows. curve: a, b, c, d and threshold, see `_match`.
    steepness: of the vote, one value per reading.
    """

    piece: np.ndarray
    weight: np.ndarray
    offer: np.ndarray
    amount: np.ndarray
    curve: tuple[float, ...]
    steepness: np.ndarray
    importance: np.ndarray
    prior: float = 0.5
    floor: float = 0.02

    def __post_init__(self):
        self.weight = np.asarray(self.weight, "f4")
        self.offer = np.asarray(self.offer, "f4")
        self.amount = np.asarray(self.amount, "f4")
        self.shown, self.first = np.unique(self.piece, return_index=True)
        self.total = np.add.reduceat(self.weight, self.first)
        self.portraits = np.arange(len(self.piece))

    def match(self, whole, before, amount_whole, amount_before):
        """Similarity of every piece shown to a person, from the offers of that person.

        whole, before: (changes, portraits), the offers of all the pieces of the person and of
        those before the piece of the portrait. amount_*: (changes, pieces shown). Returns
        (changes, 3, pieces shown). It is 0 when the person shows nothing.
        """
        a, b, c, d, threshold = self.curve
        out = np.empty((len(whole), 3, len(self.shown)), "f4")
        own = b + c / np.maximum(self.amount[self.shown], 0.02)
        for k, (offers, amount) in enumerate(
            (
                (whole, amount_whole),
                (before, amount_before),
                (whole - before, amount_whole - amount_before),
            )
        ):
            logs = np.log(np.maximum(offers + np.float32(self.prior), 1e-9)) * self.weight
            level = np.add.reduceat(logs, self.first, axis=1) / self.total
            amount = np.maximum(amount, 0)
            slope = a / (own + d / np.maximum(amount, 1e-9))
            value = slope * (level - np.log(amount + self.prior) - threshold)
            out[:, k] = np.where(amount < 0.02, 0.0, value)
        return out

    def votes(self, margin):
        """Votes of the pieces for each reading: the logarithm of a logistic function of the
        margin, with a floor."""
        turn = np.clip(self.steepness[:, None] * margin, -30, 30)
        value = np.log(2 * (1 - self.floor) / (1 + np.exp(-turn)) + self.floor)
        return np.where(np.isfinite(margin), value, 0.0).sum(-1)


@dataclass
class _Person:
    pieces: list
    link: float  # score of the successions and of both ends
    before: list  # per cue: number of pieces of the person before each portrait
    offers: list  # per cue: cumulative offers of the pieces, (pieces + 1, portraits)
    amounts: list  # per cue: cumulative amounts


class Assignment:
    """persons: lists of pieces. link: (pieces, pieces), score of each succession, `FORBIDDEN` if
    impossible. first, last: score of each piece as the first and the last of a person. start: the
    first frame of each piece."""

    def __init__(self, persons, cues, link, first, last, start):
        self.cues, self.link = cues, np.asarray(link, "f4")
        self.first, self.last = np.asarray(first, "f4"), np.asarray(last, "f4")
        n = len(start)
        self.rank = np.empty(n, int)
        self.rank[np.lexsort((np.arange(n), start))] = np.arange(n)
        self.owner = np.empty(n, int)
        self.persons: list[_Person] = []
        self.matches = [np.empty((0, 3, len(cue.shown)), "f4") for cue in cues]
        for pieces in persons:
            self._set(len(self.persons), list(pieces))
        self._rivals()

    def _link(self, pieces):
        if not pieces:
            return 0.0
        score = float(self.first[pieces[0]] + self.last[pieces[-1]])
        return score + float(self.link[pieces[:-1], pieces[1:]].sum(dtype=float))

    def _set(self, k, pieces):
        """Give the pieces to person k and compute what the person shows."""
        order = np.sort(self.rank[pieces]) if pieces else np.zeros(0, int)
        person = _Person(pieces, self._link(pieces), [], [], [])
        for cue in self.cues:
            person.before.append(np.searchsorted(order, self.rank[cue.piece]))
            zero = np.zeros((1, len(cue.piece)), "f4")
            person.offers.append(np.cumsum(np.concatenate((zero, cue.offer[pieces])), 0))
            person.amounts.append(np.cumsum(np.r_[np.float32(0), cue.amount[pieces]]))
        if k == len(self.persons):
            self.persons.append(person)
            self.matches = [
                np.concatenate((m, np.full((1, *m.shape[1:]), -np.inf, "f4"))) for m in self.matches
            ]
        self.persons[k] = person
        self.owner[pieces] = k
        for c, cue in enumerate(self.cues):
            self.matches[c][k] = -np.inf
            if pieces:
                whole = [(k, np.zeros(1, int), np.full(1, len(pieces)))]
                inside = np.isin(cue.shown, pieces)[None]
                self.matches[c][k] = self._read(c, whole, inside)[0]

    def _rivals(self):
        """Per cue: the match of each piece with its person, and with the others."""
        self.own, self.others = [], []
        for cue, match in zip(self.cues, self.matches):
            columns = np.arange(len(cue.shown))
            owner = self.owner[cue.shown]
            self.own.append(match[owner, :, columns].T)
            others = match.copy()
            others[owner, :, columns] = -np.inf
            self.others.append(others)
        self.votes = [cue.votes(margin) for cue, margin in zip(self.cues, self.margins())]
        self.total = sum(float(v @ cue.importance) for v, cue in zip(self.votes, self.cues))

    def margins(self):
        """Per cue, (3, pieces shown): how much better each piece matches its person."""
        return [own - others.max(0) for own, others in zip(self.own, self.others)]

    def _read(self, c, segments, inside):
        """Match of the pieces shown with persons made of segments of the present ones.

        segments: (person, from, to), one bound per change. inside: (changes, pieces shown), is
        the piece one of the pieces of the new person?
        """
        cue = self.cues[c]
        whole = before = 0
        amount_whole = np.where(inside, -cue.amount[cue.shown], np.float32(0))
        amount_before = np.zeros(1, "f4")
        for k, low, high in segments:
            person = self.persons[k]
            offers, amounts = person.offers[c], person.amounts[c]
            middle = np.clip(person.before[c], low[:, None], high[:, None])
            whole = whole + (offers[high] - offers[low])
            before = before + (offers[middle, cue.portraits] - offers[low])
            amount_whole = amount_whole + (amounts[high] - amounts[low])[:, None]
            amount_before = amount_before + (amounts[middle[:, cue.first]] - amounts[low][:, None])
        return cue.match(whole, before, amount_whole, amount_before)

    def score(self):
        return self.total + sum(person.link for person in self.persons)

    def _after(self, i, j, u, v, t, w):
        """The pieces of persons i and j after the exchange of i[u:v] and j[t:w]."""
        a, b = self.persons[i].pieces, self.persons[j].pieces if j >= 0 else []
        return a[:u] + b[t:w] + a[v:], b[:t] + a[u:v] + b[w:]

    def _gains(self, i, j, bounds):
        """Change of the weighted votes for each exchange, see `votes_after`."""
        after = self.votes_after(i, j, bounds)
        return sum(v @ cue.importance for v, cue in zip(after, self.cues)) - self.total

    def votes_after(self, i, j, bounds):
        """Per cue, (changes, 3): the votes after the exchange of i[u:v] and j[t:w], for each row
        (u, v, t, w) of `bounds`. With j = -1, i[u:v] becomes a new person."""
        if len(bounds) > TOGETHER:
            parts = np.split(bounds, range(TOGETHER, len(bounds), TOGETHER))
            parts = [self.votes_after(i, j, part) for part in parts]
            return [np.concatenate(cue) for cue in zip(*parts)]
        u, v, t, w = bounds.T
        zero = np.zeros_like(u)
        first = self.persons[i]
        size_i = np.full_like(u, len(first.pieces))
        one, two = [(i, zero, u), (i, v, size_i)], [(i, u, v)]
        place = np.full(len(self.owner), -1)
        place[first.pieces] = np.arange(len(first.pieces))
        size_j = zero
        if j >= 0:
            second = self.persons[j]
            size_j = np.full_like(u, len(second.pieces))
            one.insert(1, (j, t, w))
            two = [(j, zero, t), (i, u, v), (j, w, size_j)]
        empty_one = (size_i - (v - u) + (w - t) == 0)[:, None, None]
        empty_two = (size_j - (w - t) + (v - u) == 0)[:, None, None]
        out = []
        for c, cue in enumerate(self.cues):
            owner = self.owner[cue.shown]
            of_i, of_j = owner == i, (owner == j) & (j >= 0)
            at = place[cue.shown]
            moved = of_i & (at >= u[:, None]) & (at < v[:, None])
            in_one, in_two = of_i & ~moved, moved
            if j >= 0:
                position = np.zeros(len(self.owner), int)
                position[second.pieces] = np.arange(len(second.pieces))
                at = position[cue.shown]
                moved = of_j & (at >= t[:, None]) & (at < w[:, None])
                in_one, in_two = in_one | moved, in_two | (of_j & ~moved)
            new_one = np.where(empty_one, -np.inf, self._read(c, one, in_one))
            new_two = np.where(empty_two, -np.inf, self._read(c, two, in_two))
            keep = np.ones(len(self.persons), bool)
            keep[[i, j] if j >= 0 else [i]] = False
            rival = self.others[c][keep].max(0, initial=-np.inf)
            in_one, in_two = in_one[:, None], in_two[:, None]
            own = np.where(in_one, new_one, np.where(in_two, new_two, self.own[c]))
            best = np.maximum(rival, np.where(in_one, -np.inf, new_one))
            best = np.maximum(best, np.where(in_two, -np.inf, new_two))
            out.append(cue.votes(own - best))
        return out

    def _exchanges(self, i, j):
        """The changes between persons i and j that the first two kinds of terms allow."""
        a, b = self.persons[i].pieces, self.persons[j].pieces
        link = self.link
        joints = [
            (u, s - u)
            for s in range(len(a) + len(b) + 1)
            for u in range(max(0, s - len(b)), min(len(a), s) + 1)
            if not (u > 0 and s - u < len(b) and link[a[u - 1], b[s - u]] < FORBIDDEN / 10)
            and not (s - u > 0 and u < len(a) and link[b[s - u - 1], a[u]] < FORBIDDEN / 10)
        ]
        end = (len(a), len(b))
        out = []
        for x, (u, t) in enumerate(joints):
            if (u, t) == (0, 0):
                continue
            if (u, t) != end:
                out.append((u, end[0], t, end[1]))
            tried = 0
            for v, w in joints[x + 1 :]:
                if tried == INTERVALS:
                    break
                if v < u or w < t or (v, w) == end:
                    continue
                tried += 1
                out.append((u, v, t, w))
        return out

    def _changes(self, touched):
        """Every change of the persons in `touched`, all if None: i, j, u, v, t, w, link gain."""
        present = [k for k, person in enumerate(self.persons) if person.pieces]
        out = []
        for a, i in enumerate(present):
            alone = touched is None or i in touched
            size = len(self.persons[i].pieces)
            groups = [(-1, [(u, size, 0, 0) for u in range(1, size)])] if alone else []
            groups += [
                (j, self._exchanges(i, j)) for j in present[a + 1 :] if alone or j in touched
            ]
            for j, bounds in groups:
                now = self.persons[i].link + (self.persons[j].link if j >= 0 else 0.0)
                kept = []
                for bound in bounds:
                    one, two = self._after(i, j, *bound)
                    gain = self._link(one) + self._link(two) - now
                    if gain > -WORST_LINK:
                        kept.append((*bound, gain))
                if kept:
                    kept = np.array(kept)
                    bounds = kept[:, :4].astype(int)
                    gains = kept[:, 4] + self._gains(i, j, bounds)
                    out += [
                        (gain, link, i, j, *bound)
                        for gain, link, bound in zip(gains, kept[:, 4], bounds.tolist())
                    ]
        return out

    def _apply(self, i, j, u, v, t, w):
        one, two = self._after(i, j, u, v, t, w)
        if j < 0:
            empty = [k for k, person in enumerate(self.persons) if not person.pieces]
            j = empty[0] if empty else len(self.persons)
        self._set(i, one)
        self._set(j, two)
        self._rivals()
        return {i, j}

    def climb(self, most=MOST_CHANGES):
        """Apply the best change until none raises the score. Returns the number of changes.

        A change is evaluated again only if one of its persons has changed or if it is the best
        one left. Before the search stops, all the changes are evaluated again.
        """
        applied, touched, complete, changes = 0, None, True, []
        while True:
            changes = [
                (*c[:8], False)
                for c in changes
                if touched and c[2] not in touched and c[3] not in touched
            ]
            changes += [(*c, True) for c in self._changes(touched)]
            changes.sort(key=lambda c: -c[0])
            if applied == most:
                return applied
            best, chosen = LEAST_GAIN, None
            for k, change in enumerate(changes):
                if (chosen is not None and change[0] <= best) or change[0] <= LEAST_GAIN - 1:
                    break
                gain, link, i, j, *bound, fresh = change
                if not fresh:
                    gain = link + self._gains(i, j, np.array([bound]))[0]
                    changes[k] = (gain, link, i, j, *bound, True)
                if gain > best:
                    best, chosen = gain, (i, j, *bound)
            if chosen is None:
                if complete:
                    return applied
                touched, complete, changes = None, True, []
                continue
            touched, complete = self._apply(*chosen), False
            applied += 1

    def result(self):
        return [list(person.pieces) for person in self.persons if person.pieces]
