"""The stages over the whole video on MOT17, from the corrected boxes to the final tracks.

    python -m holdtrack.mot17.run VIDEO --weights weights/mot17/whole_video.pkl

VIDEO is a folder with, for one video, `video.json` (fps, frames, width, height), `corrected.txt`
(the tracks after the box corrector), `identities.npy` (the identity of each of its rows after the
decision at the returns), `camera.npz`, `passes/NAME.txt` for the passes of `scene.PASSES`,
`readings/NAME.npz` (frames from 0, boxes, scores) for the detectors of `scene.READINGS`, and
`crops.npz` (frames, boxes, features). The tracks are written to `tracks.txt`.
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..steps.camera_motion import load_motion
from ..steps.finishing import finish, mot_lines
from . import doubts, persons, pieces, values
from .candidates import propose
from .scene import PASSES, READINGS, Clip, Scene, merge

ROUNDS = (
    (0.0, 0.0),
    (0.1, None),
)  # value from which a box is added, and under which one is removed


@dataclass
class Models:
    """doubt: values of the candidates that describe a doubt. pairs: classifiers of two pieces, each
    with whether it needs the missing features filled by `medians`. value: values of the candidates."""

    doubt: list
    pairs: list
    medians: np.ndarray
    value: list

    @classmethod
    def load(cls, path):
        with open(path, "rb") as stream:
            return cls(**pickle.load(stream))

    def save(self, path):
        with open(path, "wb") as stream:
            pickle.dump(self.__dict__, stream, protocol=4)

    def same_person(self, features):
        filled = np.where(np.isfinite(features), features, self.medians)
        votes = [m.predict_proba(filled if fill else features)[:, 1] for m, fill in self.pairs]
        return np.mean(votes, 0)


def valued(clip: Clip, trees):
    """The boxes proposed for the absent persons, those of the tracks, and the value of each."""
    scene = Scene(clip)
    found = propose(scene)
    features = values.describe(scene, found)
    return scene, found, np.mean([tree.predict(features) for tree in trees], 0)


def decide_identities(clip: Clip, models: Models) -> tuple[Clip, int]:
    """Cut the tracks at every doubt and share the pieces between persons, over the whole video."""
    scene, found, value = valued(clip, models.doubt)
    compared = pieces.compare(scene, doubts.find(scene, values.best_values(found, value)))
    same = models.same_person(compared.features)
    *tracks, changes = persons.decide(scene, compared, same)
    return clip.with_tracks(*tracks), changes


def add_missed(clip: Clip, models: Models) -> tuple[Clip, list[int]]:
    """Add the missed persons in two rounds. Gaps are filled after each, edges smoothed at the end."""
    counts = []
    for k, (least, remove) in enumerate(ROUNDS):
        _, found, value = valued(clip, models.value)
        *tracks, added = values.apply(found, value, least, remove)
        window = 0.2 if k + 1 == len(ROUNDS) else 0
        clip = clip.with_tracks(*finish(*tracks, clip.fps, clip.motion, window=window))
        counts.append(added)
    return clip, counts


def decide(clip: Clip, models: Models) -> tuple[Clip, dict]:
    clip, changes = decide_identities(clip, models)
    clip, added = add_missed(clip, models)
    return clip, {"changes of identity": changes, "boxes added": added}


def read_pass(path, first, last):
    """Boxes around the masks of a pass: frames, objects and boxes, sorted by frame."""
    rows = np.loadtxt(path, delimiter=",", usecols=range(6), ndmin=2)
    rows = rows[(rows[:, 4] > 1) & (rows[:, 5] > 1) & (rows[:, 0] >= first) & (rows[:, 0] <= last)]
    rows = rows[np.argsort(rows[:, 0], kind="stable")]
    boxes = np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]]
    return rows[:, 0].astype(int), rows[:, 1].astype(int), boxes


def make_clip(info, corrected, identities, camera, passes, readings, crops) -> Clip:
    """info: fps, frames, width, height. corrected: MOT file. identities: one per row. camera: file
    of `steps.camera_motion`. passes: name -> file. readings: name -> frames from 1, boxes, scores.
    crops: frames, boxes and features."""
    rows, last = np.loadtxt(corrected, delimiter=",", ndmin=2), info["frames"]
    if len(identities) != len(rows):
        raise ValueError("one identity per row is required")
    return Clip(
        rows[:, 0].astype(int),
        np.asarray(identities).astype(int),
        np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]],
        info["fps"],
        1,
        last,
        info["width"],
        info["height"],
        load_motion(camera),
        {name: read_pass(passes[name], 1, last) for name in PASSES},
        merge(readings, 1, last),
        crops,
    )


def of_folder(folder: Path) -> Clip:
    readings = {}
    for name in READINGS:
        with np.load(folder / "readings" / f"{name}.npz") as z:
            readings[name] = z["frames"] + 1, z["boxes"], z["scores"]
    with np.load(folder / "crops.npz") as z:
        crops = z["frames"], z["boxes"], z["features"]
    return make_clip(
        json.loads((folder / "video.json").read_text()),
        folder / "corrected.txt",
        np.load(folder / "identities.npy"),
        folder / "camera.npz",
        {name: folder / "passes" / f"{name}.txt" for name in PASSES},
        readings,
        crops,
    )


def track_lines(clip: Clip):
    """The tracks as MOT rows, the identities numbered from 1."""
    identities = np.unique(clip.identities, return_inverse=True)[1] + 1
    order = np.lexsort((identities, clip.frames))
    return mot_lines(clip.frames[order], identities[order], clip.boxes[order])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("weights/mot17/whole_video.pkl"))
    options = parser.parse_args()
    clip, counts = decide(of_folder(options.video), Models.load(options.weights))
    (options.video / "tracks.txt").write_text("\n".join(track_lines(clip)) + "\n")
    print(f"{len(clip.frames)} boxes, {len(np.unique(clip.identities))} identities, {counts}")


if __name__ == "__main__":
    main()
