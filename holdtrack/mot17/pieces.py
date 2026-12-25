"""The tracks cut at every doubt, and how much two pieces look like one person."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import doubts
from .doubts import Doubts
from .motion import Camera, Looks, between, center, edge, height, mean_look, velocity, whiten, zoom
from .scene import PASSES, Scene, carry, covered

FARTHEST = 20  # seconds between two pieces that are compared
SAME_BOXES = 0.55  # median IoU of two pieces written on one person at the same time

FEATURES = (
    "same identity",
    "next piece",
    "doubts between",
    "gap",
    "distance",
    "error of the motion before",
    "error if the person turned back",
    "distance per second",
    "change of size",
    "resemblance",
    "resemblance at the ends",
    "resemblance in the space of the video",
    "resemblance at the ends in the space of the video",
    "lead of the second",
    "lead of the first",
    "lead of the second in the space of the video",
    "lead of the first in the space of the video",
    "passes on one object",
    "passes on two objects",
    "silent passes",
    "share of common objects",
    "other pieces that end",
    "other pieces that start",
    "length before",
    "length after",
    "edge before",
    "edge after",
    "usual camera speed",
    "fps",
    "height",
    "speed before",
    "speed after",
    "better paths after",
    "better paths before",
    "covered before",
    "covered after",
    "same boxes",
    *(f"doubt: {name}" for name in doubts.FEATURES),
)


@dataclass
class Piece:
    """rows: of the scene. rank: its place in the identity. doubt: the one it starts at, or -1.
    first, last: its first and its last box. size, speed: at each end. looks: mean features, in the
    space of the network and in the space of the video, of the whole piece and of each end."""

    identity: int
    rank: int
    doubt: int
    rows: np.ndarray
    start: int
    end: int
    sizes: tuple[float, float]
    speeds: tuple[np.ndarray, np.ndarray]
    boxes: tuple[np.ndarray, np.ndarray]
    covered: tuple[float, float]
    looks: list[tuple]
    objects: list[dict]


@dataclass
class Pairs:
    """of_row: piece of each row of the scene. pairs: positions of two pieces compared, the first
    one starting first. same_boxes: they are written on the same boxes at the same time."""

    pieces: list[Piece]
    of_row: np.ndarray
    pairs: np.ndarray
    same_boxes: np.ndarray
    features: np.ndarray


def cut(scene: Scene, found: Doubts):
    """Identity, rank, doubt and rows of each piece, and the piece of each row."""
    of_row, out = np.full(len(scene.frames), -1), []
    for one, rows in scene.rows_of.items():
        own = np.flatnonzero(found.identity == one)
        own = own[np.argsort(found.start[own])]
        middle = (found.start[own] + found.end[own]) / 2
        rank = np.searchsorted(middle, scene.frames[rows], "right")
        for k in np.unique(rank):
            of_row[rows[rank == k]] = len(out)
            out.append((one, int(k), int(own[k - 1]) if k else -1, rows[rank == k]))
    return out, of_row


def describe_piece(scene: Scene, identity, rank, doubt, rows, crops, spaces, objects) -> Piece:
    """crops: frame and number of each crop of the piece."""
    fps, frames = scene.clip.fps, scene.frames[rows]
    start, end = int(frames[0]), int(frames[-1])
    late = rows[frames >= end - 0.7 * fps]
    early = rows[frames <= start + 0.7 * fps]
    speed = -velocity(scene, early[::-1]) if len(early) >= 3 else np.zeros(2)
    time, number = np.array(sorted(crops), int).reshape(-1, 2).T
    looks = [
        (
            mean_look(space, number),
            mean_look(space, number[time <= start + 2 * fps]),
            mean_look(space, number[time >= end - 2 * fps]),
        )
        for space in spaces
    ]
    hidden = []
    for frame, box in ((start, scene.boxes[rows[0]]), (end, scene.boxes[rows[-1]])):
        others = scene.boxes[scene.rows(frame)]
        hidden.append(covered(box[None], others[(others != box).any(1)])[1][0])
    counts = []
    for k in range(len(PASSES)):
        own = objects[rows, k]
        counts.append(dict(zip(*np.unique(own[own >= 0], return_counts=True))))
    return Piece(
        identity,
        rank,
        doubt,
        rows,
        start,
        end,
        tuple(np.median(height(scene.boxes[side])) for side in (early, late)),
        (speed, velocity(scene, late)),
        (scene.boxes[rows[0]], scene.boxes[rows[-1]]),
        tuple(hidden),
        looks,
        counts,
    )


def common_boxes(scene: Scene, first, second):
    """Median IoU of two pieces over the frames that they share."""
    frames, i, j = np.intersect1d(scene.frames[first], scene.frames[second], return_indices=True)
    if not len(frames):
        return 0.0
    a, b = scene.boxes[first[i]], scene.boxes[second[j]]
    width = np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0])
    tall = np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1])
    both = width.clip(0) * tall.clip(0)
    size = [(x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]) for x in (a, b)]
    return float(np.median(both / (size[0] + size[1] - both)))


def path(scene: Scene, a: Piece, b: Piece, gap):
    """Distance between the end of `a` and the start of `b`, what remains of it when `a` keeps its
    speed and when `b` is followed back, and the change of size. In heights of the person."""
    motion = scene.clip.motion
    matrix = between(motion, a.end, b.start)
    scale = zoom(matrix)
    unit = (a.sizes[1] * scale + b.sizes[0]) / 2
    step = center(b.boxes[0]) - center(carry(motion, a.end, b.start, a.boxes[1]))
    time = max(gap, 0)
    return (
        np.hypot(*step) / unit,
        np.hypot(*(step - matrix[:2, :2] @ a.speeds[1] * time)) / unit,
        np.hypot(*(step - b.speeds[0] * time)) / unit,
        abs(np.log(b.sizes[0] / (a.sizes[1] * scale))),
    )


def reachable(distance, change, gap, fps):
    """Two identities are compared only if a person can go from one to the other."""
    seconds = min(max(0, gap) / fps, 8 if gap <= 8 * fps else 0.3)
    return distance <= 1.2 + 1.6 * seconds and change <= 0.6


def alike(a, b):
    return float(a @ b) if a is not None and b is not None else np.nan


def lead(value, others):
    others = [v for v in others if v == v]
    return value - max(others) if others else np.nan


def compare(scene: Scene, found: Doubts) -> Pairs:
    clip, fps = scene.clip, scene.clip.fps
    looks, objects = Looks(scene), scene.object_of_rows()
    parts, of_row = cut(scene, found)
    spaces = looks.features, whiten(looks.features, of_row[looks.rows])
    crops = [[] for _ in parts]
    for k, row in enumerate(looks.rows):
        crops[of_row[row]].append((int(scene.frames[row]), k))
    pieces = [describe_piece(scene, *p, c, spaces, objects) for p, c in zip(parts, crops)]
    count = [len(p.rows) for p in pieces]

    paths, same_boxes = {}, {}
    for i, a in enumerate(pieces):
        for j, b in enumerate(pieces):
            if i == j or b.start <= a.start or b.end <= a.end:
                continue
            gap, twice = b.start - a.end, 0.0
            if 1 - gap > max(2, 0.1 * min(count[i], count[j])):
                twice = common_boxes(scene, a.rows, b.rows)
                if twice < SAME_BOXES:
                    continue
            if gap > FARTHEST * fps:
                continue
            values = path(scene, a, b, gap)
            if a.identity != b.identity and not reachable(values[0], values[3], gap, fps):
                continue
            paths[i, j], same_boxes[i, j] = values, twice
    after, before = {}, {}
    for i, j in paths:
        after.setdefault(i, []).append(j)
        before.setdefault(j, []).append(i)

    def alive(first, last, pair):
        return [
            p
            for k, p in enumerate(pieces)
            if k not in pair and p.start <= last and p.end >= first and count[k] >= 5
        ]

    usual, features = Camera(scene).usual, np.full((len(paths), len(FEATURES)), np.nan)
    for row, ((i, j), (distance, forward, backward, change)) in zip(features, paths.items()):
        a, b = pieces[i], pieces[j]
        gap, same = b.start - a.end, a.identity == b.identity
        following = same and b.rank == a.rank + 1
        whole = [alike(a.looks[k][0], b.looks[k][0]) for k in (0, 1)]
        ends = [alike(a.looks[k][2], b.looks[k][1]) for k in (0, 1)]
        at_start = alive(b.start, b.start + int(fps), (i, j))
        at_end = alive(a.end - int(fps), a.end, (i, j))
        leads = []
        for k in (0, 1):
            leads.append(lead(whole[k], [alike(a.looks[k][0], p.looks[k][0]) for p in at_start]))
            leads.append(lead(whole[k], [alike(p.looks[k][0], b.looks[k][0]) for p in at_end]))
        agree = differ = silent = 0
        common = 0.0
        for ours, theirs in zip(a.objects, b.objects):
            if not ours or not theirs:
                silent += 1
                continue
            one = max(ours, key=ours.get) == max(theirs, key=theirs.get)
            agree, differ = agree + one, differ + (not one)
            n, m = sum(ours.values()), sum(theirs.values())
            common += sum(min(ours[k] / n, theirs[k] / m) for k in ours if k in theirs)
        error = min(forward, backward)
        row[: len(FEATURES) - len(doubts.FEATURES)] = (
            same,
            following,
            b.rank - a.rank if same else 99,
            gap / fps,
            distance,
            forward,
            backward,
            distance / max(gap, 1) * fps,
            change,
            whole[0],
            ends[0],
            whole[1],
            ends[1],
            *leads,
            agree,
            differ,
            silent,
            common,
            sum(abs(pieces[k].end - a.end) < 1.5 * fps for k in before[j] if k != i),
            sum(abs(pieces[k].start - b.start) < 1.5 * fps for k in after[i] if k != j),
            count[i] / fps,
            count[j] / fps,
            edge(scene, a.boxes[1], a.sizes[1]),
            edge(scene, b.boxes[0], b.sizes[0]),
            usual,
            fps,
            a.sizes[1] / clip.height,
            np.hypot(*a.speeds[1]) * fps / a.sizes[1],
            np.hypot(*b.speeds[0]) * fps / b.sizes[0],
            sum(min(paths[i, k][1:3]) < error for k in after[i] if k != j),
            sum(min(paths[k, j][1:3]) < error for k in before[j] if k != i),
            a.covered[1],
            b.covered[0],
            same_boxes[i, j],
        )
        if following and b.doubt >= 0:
            row[-len(doubts.FEATURES) :] = found.features[b.doubt]
    pairs = np.array(list(paths), int).reshape(-1, 2)
    return Pairs(pieces, of_row, pairs, np.array(list(same_boxes.values())), features)
