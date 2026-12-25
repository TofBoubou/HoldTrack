"""Learn the decisions of `run` from annotated videos.

    python -m holdtrack.sportsmot.training VIDEO [VIDEO ...] --work work --out whole_video.pkl

VIDEO is a sequence of the benchmark with its annotation in gt/gt.txt, already read by
`run --read-only`. The networks that read a video must not have learned from its match, so the
training matches are split in two halves, and each half is read with networks trained on the other
one.

The links are scored on each match by a model that did not learn from it, and the weights of the
search are learned from these scores.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..whole_video import training
from ..whole_video.identities import Weights
from ..whole_video.pieces import Pieces
from ..whole_video.successions import Successions
from ..whole_video.video import attach, most
from .finishing import player_scores
from .identities import KIND, LEAST_LIKELY
from .links import LinkModel
from .run import Decisions, Readings, Scene, Store, read
from .video import Clip

KINDS = (KIND,)
FLAT = {KIND: (1.0, 1.0, 1.0, 1.0, 0.0)}  # curve of the votes before it is learned
GROUPS = 4  # of matches
LOST = 0.025  # share of the boxes of the players under the threshold of `finishing.remove_others`


def match_of(name):
    """The match of a sequence: v_ and the 11 characters of its broadcast."""
    return name[:13]


class _Pieces(Pieces):
    """Every piece is decided."""

    @property
    def long(self):
        return np.arange(len(self.length))


@dataclass
class Annotated:
    """shown: the annotated player of each strong detection, -1 if there is none."""

    scene: Scene
    readings: Readings
    shown: np.ndarray

    @classmethod
    def of_folder(cls, folder: Path, work: Path):
        clip = Clip.of_folder(folder)
        readings = read(clip, {}, Store(work / clip.name))
        scene, rows = Scene.of_readings(clip, readings), read_annotation(folder)
        found = scene.detections
        return cls(scene, readings, attach(found.frames, found.boxes, rows))

    @property
    def match(self):
        return match_of(self.scene.clip.name)

    @property
    def pieces(self):
        own = self.scene.pieces
        return _Pieces(own.of_row, np.arange(len(own)), own.start, own.end, own.length)

    @property
    def successions(self):
        links, last = self.scene.links, self.scene.clip.last
        starts, ends = self.scene.pieces.start <= 5, self.scene.pieces.end >= last - 5
        return Successions(np.c_[links.first, links.second], links.features, starts, ends)

    @property
    def players(self):
        """The annotated player that each piece shows in more than half of its boxes, or -1."""
        shown = [self.shown[rows] for rows in self.scene.pieces.rows]
        return np.array([most(s) if (s >= 0).mean() > 0.5 else -1 for s in shown], int)

    def score(self, likelihood, curves):
        """What the score of the search reads on the true players."""
        leave, appear = self.scene.ends
        link = np.c_[np.maximum(likelihood, LEAST_LIKELY), np.zeros(len(likelihood))]
        cues = training.cues_of({KIND: self.scene.portraits}, curves, KINDS)
        lives = training.lives(self.pieces, self.players)
        return training.Scene(lives, self.pieces, self.successions, link, leave, appear, cues)


def read_annotation(folder: Path):
    """Frames, players and boxes."""
    rows = np.loadtxt(folder / "gt/gt.txt", delimiter=",", usecols=range(6), ndmin=2)
    boxes = np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]]
    return rows[:, 0].astype(int), rows[:, 1].astype(int), boxes


def learn_links(videos: list[Annotated]):
    """The model of the links, and the scores of each video by a model of the other groups."""
    examples = [training.succession_examples(v.pieces, v.successions, v.players) for v in videos]

    def fit(kept):
        return LinkModel.fit(*(np.concatenate(part) for part in zip(*kept)))

    matches = sorted({video.match for video in videos})
    group = [matches.index(video.match) % GROUPS for video in videos]
    models = {k: fit([e for e, g in zip(examples, group) if g != k]) for k in sorted(set(group))}
    scores = [models[k].likelihood(v.scene.links.features) for v, k in zip(videos, group)]
    return fit(examples), scores


def learn_weights(videos: list[Annotated], scores) -> Weights:
    """The weights of the search, the curve and the steepness of the portraits."""
    seen = [video.score(score, FLAT) for video, score in zip(videos, scores)]
    rows = [training.curve_examples(s, video.players, KIND) for s, video in zip(seen, videos)]
    curves = {KIND: training.curve(rows)}
    seen = [video.score(score, curves) for video, score in zip(videos, scores)]
    steepness = training.steepness(seen, KINDS)
    examples = [training.weight_examples(s, steepness, KINDS) for s in seen]
    return training.fit_weights(examples, steepness, curves, KINDS)


def learn_threshold(videos: list[Annotated], decided):
    """The score of `finishing.player_scores` that the players of the annotation almost always
    reach. decided: the player of each strong detection of each video."""
    scores, sizes = [], []
    for video, player in zip(videos, decided):
        found, score = player_scores(player, video.readings.views)
        for one, value in zip(found, score):
            own = player == one
            if (video.shown[own] >= 0).mean() >= 0.5:
                scores.append(value)
                sizes.append(own.sum())
    order = np.argsort(scores)
    below = np.cumsum(np.array(sizes)[order])
    return float(np.array(scores)[order][np.searchsorted(below, LOST * below[-1])])


def learn(videos: list[Annotated]) -> Decisions:
    model, scores = learn_links(videos)
    weights = learn_weights(videos, scores)
    decided = [v.scene.players(score, weights) for v, score in zip(videos, scores)]
    return Decisions(model, weights, learn_threshold(videos, decided))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("whole_video.pkl"))
    parser.add_argument("--processes", type=int, default=4)
    options = parser.parse_args()
    folders = sorted(options.videos, key=lambda folder: folder.name)
    with ProcessPoolExecutor(options.processes) as pool:
        videos = list(pool.map(Annotated.of_folder, folders, [options.work] * len(folders)))
    decisions = learn(videos)
    decisions.save(options.out)
    print(f"{len(videos)} videos, threshold {decisions.player_threshold:.3f}, {options.out}")


if __name__ == "__main__":
    main()
