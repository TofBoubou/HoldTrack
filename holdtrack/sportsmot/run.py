"""Track the players of a video of SportsMOT, from the images to the MOT rows.

    python -m holdtrack.sportsmot.run VIDEO [VIDEO ...] --weights weights

VIDEO is a sequence of the benchmark, or a folder of images. The tracks are written to
OUTPUT/VIDEO.txt, one MOT row per box. The readings of the networks are kept in WORK/VIDEO, so a run
that is stopped starts again where it was. `python -m holdtrack.fetch_models --sportsmot` downloads
the weights. With `--read-only`, only the readings that `training` needs are made.
"""

from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ..steps.finishing import mot_lines
from ..whole_video.identities import Weights
from . import boxes, finishing, identities, links, motion, pieces, portraits, trackers
from .video import STRONG, WEAK, Clip, Detections


@dataclass
class Decisions:
    """What `training` learns. player_threshold: score under which a person does not play."""

    links: links.LinkModel
    weights: Weights
    player_threshold: float

    @classmethod
    def load(cls, path: str | Path):
        with open(path, "rb") as stream:
            saved = pickle.load(stream)
        if tuple(saved["features"]) != links.FEATURES:
            raise ValueError(f"{path}: learned with other features")
        model = links.LinkModel(saved["trees"], saved["logistic"])
        return cls(model, Weights.from_json(saved["weights"]), saved["player_threshold"])

    def save(self, path: str | Path):
        saved = dict(
            features=list(links.FEATURES),
            trees=self.links.trees,
            logistic=self.links.logistic,
            weights=self.weights.to_json(),
            player_threshold=self.player_threshold,
        )
        with open(path, "wb") as stream:
            pickle.dump(saved, stream, protocol=4)


@dataclass
class Readings:
    """What the identities read in a video. detections: from the score `WEAK`. motion: of
    `motion.follow_camera`. run: of `pieces.link`, on the strong detections. views: of
    `portraits.read`."""

    detections: Detections
    motion: np.ndarray
    run: np.ndarray
    views: portraits.Views


@dataclass
class Scene:
    """What the decision over the whole video reads. detections: the strong ones. ends: of
    `links.ends`. portraits: of `portraits.compare`."""

    clip: Clip
    detections: Detections
    motion: np.ndarray
    pieces: pieces.Pieces
    links: links.Links
    ends: tuple[np.ndarray, np.ndarray]
    portraits: tuple

    @classmethod
    def of_readings(cls, clip: Clip, readings: Readings):
        found, motion = readings.detections.above(STRONG), readings.motion
        cut = pieces.cut(found, readings.run)
        opinions = trackers.opinions(readings.detections, motion)
        linked = links.describe(clip, found, motion, cut, opinions)
        compared = portraits.compare(found, cut, readings.views)
        ends = links.ends(clip, found, cut)
        return cls(clip, found, motion, cut, linked, ends, compared)

    def players(self, likelihood, weights: Weights):
        """The player of each strong detection, -1 if there is none. likelihood: of each link."""
        player = identities.decide(
            self.pieces, self.links, likelihood, self.ends, self.portraits, weights
        )
        return identities.name_boxes(self.clip, self.detections, self.motion, self.pieces, player)


def track(clip: Clip, readings: Readings, box, decisions: Decisions):
    """The tracks: frames, players and boxes, sorted by frame then by player. box: the decided box
    of each detection, of `decide_boxes`."""
    detections = readings.detections
    if not len(pieces.cut(detections.above(STRONG), readings.run)):
        return inside(clip, np.zeros(0, int), np.zeros(0, int), np.zeros((0, 4)))
    scene = Scene.of_readings(clip, readings)
    player = scene.players(decisions.links.likelihood(scene.links.features), decisions.weights)
    player = finishing.remove_others(player, readings.views, decisions.player_threshold)
    strong, kept = detections.scores >= STRONG, player >= 0
    tracks = scene.detections.frames[kept], player[kept], box[strong][kept]
    weak = Detections(detections.frames[~strong], box[~strong], detections.scores[~strong])
    added = finishing.fill(*tracks, weak, readings.motion)
    return inside(clip, *(np.concatenate(both) for both in zip(tracks, added)))


def inside(clip: Clip, frames, player, box):
    """The boxes cut at the border of the image, and the players numbered from 1."""
    last = [clip.width - 1, clip.height - 1, clip.width, clip.height]
    box = np.clip(box, [0, 0, 1, 1], last)
    kept = (box[:, 2:] - box[:, :2] > 1).all(1)
    frames, player, box = frames[kept], player[kept], box[kept]
    player = np.unique(player, return_inverse=True)[1] + 1
    order = np.lexsort((player, frames))
    return frames[order], player[order], box[order]


class Store:
    """The readings of a video, kept in a folder. A file is written whole or not at all."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def get(self, name, make):
        """The arrays of a file, made first if it is missing."""
        path = self.folder / f"{name}.npz"
        if not path.exists():
            partial = self.folder / f"{name}.part.npz"
            np.savez(partial, **make())
            partial.replace(path)
        with np.load(path) as saved:
            return dict(saved)


def _arrays(value):
    return {field.name: getattr(value, field.name) for field in fields(value)}


class Networks:
    """The networks, each loaded when it is first needed."""

    def __init__(self, weights: Path, detector: Path | None = None, device="cuda"):
        self.paths = {
            k: weights / "sportsmot" / f"{k}.pt" for k in ("portraits", "boxes", "players")
        }
        self.paths["detector"] = detector or weights / "sportsmot" / "yolox_x.pt"
        self.device, self.loaded = device, {}

    def __getitem__(self, name):
        if name not in self.loaded:
            from . import detector, networks

            path = self.paths[name]
            self.loaded[name] = (
                detector.load(path, self.device)
                if name == "detector"
                else networks.load(name, path, self.device)
            )
        return self.loaded[name]


def read(clip: Clip, networks: Networks, store: Store) -> Readings:
    from . import detector

    found = store.get("detections", lambda: _arrays(detector.detect(clip, networks["detector"])))
    found = Detections(**found).above(WEAK)
    camera = store.get("motion", lambda: dict(motion=motion.follow_camera(clip, found)))["motion"]
    strong = found.above(STRONG)
    run = pieces.link(strong, camera)

    def views():
        both = networks["portraits"], networks["players"]
        return _arrays(portraits.read(clip, strong, run, *both))

    return Readings(found, camera, run, portraits.Views(**store.get("views", views)))


def decide_boxes(clip: Clip, found: Detections, networks: Networks, store: Store):
    """The decided box of each detection."""
    from . import detector

    def average():
        return dict(boxes=detector.average_views(clip, found, networks["detector"]))

    def refined():
        return dict(boxes=boxes.refine(clip, found, networks["boxes"]))

    both = store.get("average", average)["boxes"], store.get("refined", refined)["boxes"]
    return boxes.average(*both)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--detector", type=Path, help="other weights of YOLOX-X")
    parser.add_argument("--decisions", type=Path, help="other learned decisions")
    parser.add_argument("--output", type=Path, default=Path("tracks"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--read-only", action="store_true", help="no decision, for the training")
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    networks = Networks(options.weights, options.detector, options.device)
    if options.read_only:
        for folder in options.videos:
            clip = Clip.of_folder(folder)
            read(clip, networks, Store(options.work / clip.name))
        return
    decisions = Decisions.load(options.decisions or options.weights / "sportsmot/whole_video.pkl")
    options.output.mkdir(parents=True, exist_ok=True)
    for folder in options.videos:
        clip = Clip.of_folder(folder)
        store = Store(options.work / clip.name)
        readings = read(clip, networks, store)
        box = decide_boxes(clip, readings.detections, networks, store)
        frames, player, box = track(clip, readings, box, decisions)
        path = options.output / f"{clip.name}.txt"
        path.write_text("".join(line + "\n" for line in mot_lines(frames, player, box)))
        print(f"{clip.name}: {len(np.unique(player))} players, {len(frames)} boxes, {path}")


if __name__ == "__main__":
    main()
