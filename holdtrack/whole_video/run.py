"""Decide the identities of a video over its whole length, then write the persons who were missed.

    python -m holdtrack.whole_video.run FOLDER --weights weights

FOLDER is a video as the chain leaves it:

    frames/                       the images, in order
    chain.txt                     the tracks to decide again
    passes/NAME.txt               the tracks of the seven passes of SAM 3
    masks/NAME.txt                the boxes around their masks
    reads/NAME.npz                the four detector readings
    tracks.txt, pose133.npz,      the base tracks, the whole-body pose of each of their rows and
    reference_boxes.npy           the box around which it was estimated
    faces/                        the aligned faces and their embeddings, optional

The portraits are compared on the GPU and kept in FOLDER/whole_video, the rest runs on the CPU. The
result is FOLDER/whole_video/tracks.txt.
"""

from __future__ import annotations

import argparse
import pickle
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import contact, identities, masks, missed, portraits, unclaimed
from .pieces import Pieces, cut
from .readings import LEAST_SCORE, READINGS, Detections
from .similarity import Portraits
from .successions import SuccessionModel
from .video import PASSES, Video, attach, iou, read_tracks

SAME_POSE = 0.5  # IoU of a box with the one around which a pose was estimated
SAME_ROW = 0.7  # IoU of a portrait with the row that carries it in the end


@dataclass
class Models:
    """What is learned by `training`."""

    weights: identities.Weights
    successions: SuccessionModel
    contact: list[contact.ContactModel]
    missed: missed.MissedModel
    unclaimed: unclaimed.UnclaimedModel

    @classmethod
    def load(cls, path: str | Path):
        with open(path, "rb") as file:
            saved = pickle.load(file)
        return cls(
            identities.Weights.from_json(saved["weights"]),
            SuccessionModel(*saved["successions"]),
            [contact.ContactModel(trees) for trees in saved["contact"]],
            missed.MissedModel(saved["missed"]),
            unclaimed.UnclaimedModel(
                *(unclaimed.YesNo(*saved["unclaimed"][name]) for name in ("somebody", "person"))
            ),
        )

    def save(self, path: str | Path):
        somebody, person = self.unclaimed.somebody, self.unclaimed.this_person
        saved = dict(
            weights=self.weights.to_json(),
            successions=(self.successions.trees, self.successions.linear),
            contact=[model.trees for model in self.contact],
            missed=self.missed.trees,
            unclaimed=dict(
                somebody=(somebody.trees, somebody.linear), person=(person.trees, person.linear)
            ),
        )
        with open(path, "wb") as file:
            pickle.dump(saved, file, protocol=4)


@dataclass
class Evidence:
    """What the stages read. passes: name -> frames, objects and boxes of the tracks of a pass.
    masks: name -> boxes around its masks, see `masks.read_masks`. readings: see `readings`."""

    passes: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    masks: dict[str, np.ndarray]
    readings: list[Detections]
    portraits: dict[str, Portraits] = field(default_factory=dict)

    @classmethod
    def of_folder(cls, folder: Path):
        def reading(name):
            with np.load(folder / "reads" / f"{name}.npz") as saved:
                parts = (saved["frames"].astype(int) + 1, saved["boxes"], saved["scores"])
            return Detections.sorted(*parts, least=LEAST_SCORE[name])

        passes = {p.stem: read_tracks(p) for p in (folder / "passes").glob("*.txt")}
        return cls(
            {name: passes[name] for name in PASSES if name in passes},
            {name: masks.read_masks(folder / "masks" / f"{name}.txt") for name in masks.PASSES},
            [reading(name) for name in READINGS],
        )

    def video(self, frames, person, boxes) -> Video:
        """The rows of a video, and the object of each pass on each of them."""
        order = np.lexsort((person, frames))
        frames, person, boxes = frames[order], person[order], boxes[order]
        objects = [attach(frames, boxes, tracks) for tracks in self.passes.values()]
        return Video(frames, person, boxes, tuple(self.passes), np.stack(objects, 1))

    def claims(self):
        """What shows the missed persons: the tracks of the passes, the detections, the masks."""
        return (
            [self.passes[name] for name in missed.PASSES],
            self.readings[0],
            [self.masks[name] for name in masks.PASSES],
        )


def objects_at_contact(video: Video, evidence: Evidence):
    """The objects of each row by their tracks, then by their masks."""
    laid = [
        masks.objects_of_rows(video.frames, video.boxes, evidence.masks[name])
        for name in masks.PASSES
    ]
    return [
        contact.Objects(np.c_[video.objects, video.identities], video.families),
        contact.Objects(np.c_[np.stack(laid, 1), video.identities], np.eye(len(laid), dtype=bool)),
    ]


def decide(video: Video, evidence: Evidence, models: Models, pieces: Pieces | None = None):
    """The person of each row: over the whole video, then frame by frame at contact."""
    found = identities.decide(video, evidence.portraits, models.successions, models.weights, pieces)
    if found.persons is None:
        return found.identities
    objects = objects_at_contact(video, evidence)
    return contact.decide(
        video, found.identities, len(found.persons), found.pieces.of_row, objects, models.contact
    )


def added(video: Video, person, evidence: Evidence, model: missed.MissedModel):
    """The rows with the persons who were missed, and what was written before."""
    rows = missed.write(video.frames, person, video.boxes, *evidence.claims(), model)
    return rows, missed.Written(video.frames, person, video.boxes)


def nobody_claims(written: missed.Written, before: missed.Written, evidence: Evidence, looks):
    """The sequences of detections that nobody claims, their pairs with a person and the features
    of each pair. There is no pair when `looks` returns None: it has not read these sequences."""
    passes = evidence.claims()[0]
    found = unclaimed.sequences(written, evidence.readings, passes, before)
    seen = looks(found, written)
    if seen is None:
        return found, np.zeros((0, 2), int), np.zeros((0, 0))
    return found, *unclaimed.describe(found, *seen, written, passes)


def refine(
    video: Video, evidence: Evidence, models: Models, looks: Callable | None = None, pieces=None
):
    """Frames, persons and boxes of the rows after all the stages.

    looks: gives the resemblance of the sequences that nobody claims to the portraits of the
    persons, see `Looks`. Without it these detections are left out."""
    person = decide(video, evidence, models, pieces)
    rows, before = added(video, person, evidence, models.missed)
    if looks is None:
        return rows
    written = missed.Written(*rows)
    found, pairs, features = nobody_claims(written, before, evidence, looks)
    if not len(pairs):
        return rows
    return unclaimed.assign(written, found, pairs, models.unclaimed.gain(pairs, features))


def write_tracks(path: str | Path, frames, person, boxes):
    """MOT rows. The persons are numbered from 1."""
    number = np.unique(person, return_inverse=True)[1] + 1
    with open(path, "w") as file:
        for k in np.lexsort((number, frames)):
            x0, y0, x1, y1 = boxes[k]
            box = f"{x0:.3f},{y0:.3f},{x1 - x0:.3f},{y1 - y0:.3f}"
            file.write(f"{frames[k]},{number[k]},{box},1,-1,-1,-1\n")


class Poses:
    """The whole-body poses of the base tracks, found by frame and box."""

    def __init__(self, folder: Path):
        self.frames = read_tracks(folder / "tracks.txt")[0]
        self.boxes = np.load(folder / "reference_boxes.npy").astype(float)
        with np.load(folder / "pose133.npz") as saved:
            self.keypoints = saved["kp"]

    def near(self, frame, box):
        """The pose estimated around the box that overlaps this one most, or None."""
        here = np.flatnonzero(self.frames == frame)
        overlap = iou(box[None], self.boxes[here])[0]
        if not len(here) or overlap.max() <= SAME_POSE:
            return None
        return self.keypoints[here[overlap.argmax()]]


def read_portraits(folder: Path, video: Video, pieces: Pieces, poses: Poses, weights: Path, device):
    """The portraits of each kind, and the rows of those of the upper body."""
    from . import cells, comparison, faces

    position = np.full(len(pieces.length), -1)
    position[pieces.long] = np.arange(len(pieces.long))
    piece = position[pieces.of_row]
    images = sorted((folder / "frames").iterdir())
    pose = portraits.poses_of_rows(video.frames, video.boxes, poses.frames, poses.boxes)
    keypoints = portraits.keypoints_of_rows(pose, poses.keypoints)
    own = weights / "whole_video"
    reader = cells.CellReader(
        weights / "dinov2_vitb14.pth", weights / "yolo26x-seg.pt", own / "projection.npz", device
    )
    out, shown = {}, None
    for kind in portraits.REGIONS:
        view = portraits.views(video.frames, video.boxes, keypoints, kind)
        rows, owner = portraits.choose(video.frames, piece, view.score, len(pieces.long))
        shown = rows if shown is None else shown
        jpeg, boxes = portraits.crop(images, video.frames, video.boxes, view, rows)
        network = comparison.load_network(own / f"{kind}.pt", device)
        out[kind] = comparison.compare(
            network, reader.read(jpeg, boxes), owner, video.frames[rows], view.score[rows]
        )
    if (folder / "faces" / "adaface_clean.npz").exists():
        tuned = own / "faces.pt"
        network = faces.load_network(tuned, device) if tuned.exists() else None
        found = faces.read_folder(folder, network, video, piece, pose, poses.keypoints)
        if found is not None:
            out["face"] = found
    return out, shown


def save_portraits(path: Path, found: dict[str, Portraits], shown):
    parts = {
        f"{kind}_{name}": value for kind, p in found.items() for name, value in vars(p).items()
    }
    np.savez(path, upper_body_rows=shown, **parts)


def load_portraits(saved):
    """saved: what `save_portraits` wrote."""
    found = {}
    for kind in identities.KINDS:
        if f"{kind}_piece" in saved:
            values = {name: saved[f"{kind}_{name}"] for name in Portraits.__dataclass_fields__}
            for name in ("sharpness", "power"):
                values[name] = float(values[name])
            found[kind] = Portraits(**values)
    return found, saved.get("upper_body_rows")


def carriers(written: missed.Written, frames, boxes):
    """The person who carries each portrait in the end, or -1."""
    person = np.full(len(frames), -1)
    for k, (frame, box) in enumerate(zip(frames, boxes)):
        here = written.at(frame)
        overlap = iou(box[None], written.boxes[here])[0]
        if len(overlap) and overlap.max() >= SAME_ROW:
            person[k] = written.person[here.start + overlap.argmax()]
    return person


class Looks:
    """The resemblance of the sequences that nobody claims to the persons, by SapiensID.

    A person is known by the portraits of the upper body: the whole box of each of them is read
    again. rows: of these portraits in `video`."""

    def __init__(self, folder: Path, video: Video, rows, poses: Poses, reader, pose133: Path):
        self.images = sorted((folder / "frames").iterdir())
        self.frames, self.boxes = video.frames[rows], video.boxes[rows]
        self.reader, self.pose133 = reader, pose133
        near = [poses.near(frame, box) for frame, box in zip(self.frames, self.boxes)]
        self.known = self._read(self.frames, self.boxes, near)

    def _read(self, frames, boxes, keypoints):
        import cv2

        from .signatures import portrait

        out, current, image = [None] * len(frames), None, None
        for k in np.argsort(frames, kind="stable"):
            if frames[k] != current:
                current = frames[k]
                image = cv2.imread(str(self.images[current - 1]))
            out[k] = portrait(image, boxes[k], keypoints[k])
        return self.reader.read(out)

    def __call__(self, found: unclaimed.Sequences, written: missed.Written):
        """One matrix per sequence, (views, portraits), and the person of each portrait."""
        from ..boxes.pose import keypoints133

        person = carriers(written, self.frames, self.boxes)
        kept = person >= 0
        known = self.known[kept].T
        views = [unclaimed.clearest(found, members) for members in found.members]
        if not views:
            return [], person[kept]
        at = np.concatenate(views)
        frames, boxes = found.groups.frames[at], found.groups.boxes[at]
        seen = self._read(frames, boxes, keypoints133(self.images, frames, boxes, self.pose133))
        alike = np.split(seen @ known, np.cumsum([len(v) for v in views])[:-1])
        return alike, person[kept]


def _release():
    """Gives back the memory of the networks that have been read."""
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def run(
    folder: str | Path, weights: str | Path, device="cuda", sapiensid: str | Path | None = None
):
    """sapiensid: the folder `tasks/sapiensID/src` of the official repository of SapiensID."""
    folder, weights = Path(folder), Path(weights)
    work = folder / "whole_video"
    out = work / "tracks.txt"
    if out.exists():
        return out
    work.mkdir(exist_ok=True)
    evidence = Evidence.of_folder(folder)
    video = evidence.video(*read_tracks(folder / "chain.txt"))
    pieces, poses, stored = cut(video), Poses(folder), work / "portraits.npz"
    if not stored.exists():
        save_portraits(stored, *read_portraits(folder, video, pieces, poses, weights, device))
        _release()
    with np.load(stored) as saved:
        evidence.portraits, shown = load_portraits({name: saved[name] for name in saved.files})
    looks = None
    if sapiensid:
        from .signatures import SignatureReader

        reader = SignatureReader(sapiensid, weights / "sapiensid", device)
        looks = Looks(folder, video, shown, poses, reader, weights / "pose133.onnx")
    models = Models.load(weights / "whole_video" / "models.pkl")
    rows = refine(video, evidence, models, looks, pieces)
    write_tracks(out.with_suffix(".partial"), *rows)
    out.with_suffix(".partial").replace(out)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m holdtrack.whole_video.run", description=__doc__.split("\n")[0]
    )
    parser.add_argument("folder", help="a video as the chain leaves it")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--sapiensid", help="tasks/sapiensID/src of the official repository")
    parser.add_argument("--device", default="cuda")
    print(run(**vars(parser.parse_args(argv))))


if __name__ == "__main__":
    main()
