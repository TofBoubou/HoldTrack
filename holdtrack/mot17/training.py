"""Learn the trees of the stages over the whole video from annotated videos of MOT17.

    python -m holdtrack.mot17.training VIDEO [VIDEO ...] --out weights/mot17/whole_video.pkl

Each VIDEO is a folder that `run` reads, with the annotation of MOT17 in `gt.txt` and, in
`video.json`, the name of the video. A video can be given several times, with the readings of
detectors trained on different frames: all its folders are held out together.

The value of a box is learned twice. The first trees read the identities given at the returns and
describe the doubts. The second ones read the identities decided over the whole video, by models
that did not learn from the video.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import doubts, persons, pieces, values
from .candidates import TRACK, UNNAMED, Candidates, propose
from .run import Models, of_folder, valued
from .scene import Clip, Scene, iou

SHOWN = 0.5  # IoU of a box with the person that it shows
SEVERAL_FRAMES = 20_000  # candidates from which a video counts less than its number
LONG = 300  # boxes, a longer piece does not count more
PEDESTRIAN, NOT_SCORED = 1, (2, 7, 8, 12)  # classes of MOT17


@dataclass
class Truth:
    """The annotation of a video, sorted by frame. scored: the pedestrians that count. ignored: the
    persons and the objects on which a box is not scored."""

    frames: np.ndarray
    identity: np.ndarray
    boxes: np.ndarray
    scored: np.ndarray
    ignored: np.ndarray

    @classmethod
    def read(cls, path):
        rows = np.loadtxt(path, delimiter=",", ndmin=2)
        rows = rows[np.argsort(rows[:, 0], kind="stable")]
        kind = rows[:, 7].astype(int)
        return cls(
            rows[:, 0].astype(int),
            rows[:, 1].astype(int),
            np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]],
            (kind == PEDESTRIAN) & (rows[:, 6] != 0),
            np.isin(kind, NOT_SCORED),
        )

    def at(self, frame):
        return np.arange(*np.searchsorted(self.frames, [frame, frame + 1]))


@dataclass
class Example:
    """An annotated video. video: its name, shared by the folders of one video."""

    video: str
    clip: Clip
    truth: Truth


def persons_of_rows(scene: Scene, truth: Truth):
    """The annotated person of each row, or -1, and which annotated boxes have a row."""
    person, shown = np.full(len(scene.frames), -1), np.zeros(len(truth.frames), bool)
    for frame in range(scene.clip.first, scene.clip.last + 1):
        here, true = scene.rows(frame), truth.at(frame)
        true = true[truth.scored[true]]
        if here.stop == here.start or not len(true):
            continue
        overlap = iou(truth.boxes[true], scene.boxes[here])
        i, j = linear_sum_assignment(-np.where(overlap >= SHOWN, overlap, 0))
        kept = overlap[i, j] >= SHOWN
        person[here.start + j[kept]] = truth.identity[true[i[kept]]]
        shown[true[i[kept]]] = True
    return person, shown


def overlaps(scene: Scene, found: Candidates, truth: Truth):
    """What `values.value_of` reads: the IoU of each candidate with the person that it stands for.

    A row stands for its person. A box proposed for an identity stands for the person that its
    closest row shows, if nothing shows this person in the frame. A box without identity stands for
    any person who has no row."""
    person, shown = persons_of_rows(scene, truth)
    known = {}
    for one, rows in scene.rows_of.items():
        rows = rows[person[rows] >= 0]
        known[one] = scene.frames[rows], person[rows]
    out = np.zeros(len(found.frames))
    for n, (frame, source) in enumerate(zip(found.frames, found.source)):
        every, box = truth.at(frame), found.boxes[[n]]
        free = every[truth.scored[every] & ~shown[every]]
        if source == UNNAMED:
            near = free
        elif source == TRACK:
            own = person[found.row[n]]
            near = every[truth.identity[every] == own] if own >= 0 else free[:0]
        else:
            frames, own = known[int(found.identity[n])]
            closest = own[np.argmin(np.abs(frames - frame))] if len(frames) else -1
            near = free[truth.identity[free] == closest]
        if len(near):
            out[n] = iou(box, truth.boxes[near]).max()
        ignored = every[truth.ignored[every]]
        if out[n] < SHOWN and len(ignored) and iou(box, truth.boxes[ignored]).max() >= SHOWN:
            out[n] = -1
    return out


def same_person(scene: Scene, compared: pieces.Pairs, truth: Truth):
    """For each pair of pieces, 1 if they show the same person, 0 if they do not, -1 if one of them
    shows nobody clearly. Then the weight of the pair."""
    person, _ = persons_of_rows(scene, truth)
    own = np.full(len(compared.pieces), -1)
    for k, piece in enumerate(compared.pieces):
        shown = person[piece.rows]
        shown = shown[shown >= 0]
        if len(shown) >= 0.5 * len(piece.rows):
            count = np.bincount(shown)
            if count.max() >= 0.6 * len(shown):
                own[k] = count.argmax()
    a, b = own[compared.pairs.T]
    size = np.minimum([len(piece.rows) for piece in compared.pieces], LONG)[compared.pairs]
    return np.where((a < 0) | (b < 0), -1, a == b), np.sqrt(size.min(1))


def value_trees(examples, members):
    """examples: features and overlaps of the candidates of each folder."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    features = np.concatenate([x for x, _ in examples])
    value = np.concatenate([values.value_of(overlap) for _, overlap in examples])
    weight = [np.full(len(x), (len(x) / SEVERAL_FRAMES) ** -0.5) for x, _ in examples]
    return [
        HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=24,
            min_samples_leaf=80,
            l2_regularization=5.0,
            max_features=0.5,
            random_state=seed,
        ).fit(features, value, sample_weight=np.concatenate(weight))
        for seed in range(members)
    ]


def pair_classifiers(examples, members):
    """The classifiers of `Models.pairs` and the medians that fill the missing features. examples:
    features, answers and weights of the pairs of each folder."""
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

    features, answer, weight = (np.concatenate(part) for part in zip(*examples))
    medians = np.nan_to_num(np.nanmedian(features, 0))
    kept = answer >= 0
    features, answer, weight = features[kept], answer[kept], weight[kept]
    filled = np.where(np.isfinite(features), features, medians)
    out = []
    for seed in range(members):
        boosted = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=10,
            min_samples_leaf=25,
            l2_regularization=5.0,
            max_features=0.4,
            random_state=seed,
        )
        forest = ExtraTreesClassifier(
            500,
            min_samples_leaf=3,
            max_features=0.35,
            bootstrap=True,
            random_state=seed,
            n_jobs=-1,
        )
        out.append((boosted.fit(features, answer, sample_weight=weight), False))
        out.append((forest.fit(filled, answer, sample_weight=weight), True))
    return out, medians


def _value_examples(example: Example):
    scene = Scene(example.clip)
    found = propose(scene)
    return values.describe(scene, found), overlaps(scene, found, example.truth)


def _pair_examples(task):
    example, trees = task
    scene, found, value = valued(example.clip, trees)
    compared = pieces.compare(scene, doubts.find(scene, values.best_values(found, value)))
    return scene, compared, *same_person(scene, compared, example.truth)


def learn(examples: Mapping[str, Example], workers=4) -> Models:
    names, videos = list(examples), sorted({e.video for e in examples.values()})

    def others(found, video):
        return [found[name] for name in names if examples[name].video != video]

    with ProcessPoolExecutor(workers) as pool:
        first = dict(zip(names, pool.map(_value_examples, examples.values())))
        doubt = value_trees(first.values(), members=4)
        print("doubts: learned", flush=True)
        held_out = {video: value_trees(others(first, video), members=2) for video in videos}
        tasks = [(examples[name], held_out[examples[name].video]) for name in names]
        compared = dict(zip(names, pool.map(_pair_examples, tasks)))
        answers = {name: (c.features, y, w) for name, (_, c, y, w) in compared.items()}
        pairs, medians = pair_classifiers(answers.values(), members=4)
        print("pieces: learned", flush=True)
        decided = []
        for video in videos:
            judge = Models([], *pair_classifiers(others(answers, video), members=2), [])
            for name in names:
                example, (scene, found, _, _) = examples[name], compared[name]
                if example.video == video:
                    *tracks, _ = persons.decide(scene, found, judge.same_person(found.features))
                    clip = example.clip.with_tracks(*tracks)
                    decided.append(Example(video, clip, example.truth))
        value = value_trees(list(pool.map(_value_examples, decided)), members=8)
        print("missed persons: learned", flush=True)
    return Models(doubt, pairs, medians, value)


def read(folder: Path) -> Example:
    name = json.loads((folder / "video.json").read_text()).get("name", folder.name)
    return Example(name, of_folder(folder), Truth.read(folder / "gt.txt"))


def main():
    parser = argparse.ArgumentParser(
        prog="python -m holdtrack.mot17.training", description=__doc__.split("\n")[0]
    )
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("weights/mot17/whole_video.pkl"))
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    learned = learn({str(folder): read(folder) for folder in options.videos}, options.workers)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    learned.save(options.out)
    print(options.out)


if __name__ == "__main__":
    main()
