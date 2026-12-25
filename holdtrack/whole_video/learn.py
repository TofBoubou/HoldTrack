"""Learn the decisions over the whole video from annotated videos.

    python -m holdtrack.whole_video.learn FOLDER [FOLDER ...] --out models

Each FOLDER is an annotated video that `run` has read: it holds whole_video/portraits.npz, and the
annotation in gt.txt, in the format of DanceTrack. The networks that compared the portraits must
not have learned from the video, see `networks`.

The videos are split in groups. `models/group_K.pkl` decides the videos of group K and learned from
the other groups only, `models/groups.json` gives the group of each video, and `models/models.pkl`
learned from all of them. Each stage learns from the decisions of the stage before, made on each
video by models that did not learn from it.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import contact, missed, readings, similarity, training, unclaimed
from .identities import KINDS
from .pieces import Pieces, cut
from .run import (
    Evidence,
    Looks,
    Models,
    Poses,
    added,
    decide,
    load_portraits,
    nobody_claims,
    objects_at_contact,
)
from .successions import Successions, describe
from .video import Video, attach, read_tracks

FLAT = (1.0, 1.0, 1.0, 1.0, 0.0)  # curve of the votes before it is learned
CONTACT_PASSES = 2


@dataclass
class Annotated:
    """annotation: frames, persons and boxes."""

    video: Video
    evidence: Evidence
    annotation: tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass
class _Read:
    """What the identities over the whole video read. persons: annotated person of each piece."""

    pieces: Pieces
    successions: Successions | None
    persons: np.ndarray
    offers: dict[str, tuple]
    last_frame: int


def _read(task):
    load, name = task
    found = load(name)
    video, pieces = found.video, cut(found.video)
    person = attach(video.frames, video.boxes, found.annotation)
    offers = {}
    for kind, shown in found.evidence.portraits.items():
        kept, offer, amount = similarity.offers(shown, len(pieces.long))
        offers[kind] = shown.piece[kept], shown.weight[kept], offer, amount
    persons = training.persons_of_pieces(pieces, person)
    return _Read(pieces, describe(video, pieces), persons, offers, int(video.frames.max()))


def _curve_examples(task):
    scene, persons = task
    return {kind: training.curve_examples(scene, persons, kind) for kind in KINDS}


def _weight_examples(task):
    return training.weight_examples(*task)


def _contact_examples(task):
    load, name, pieces, models = task
    found = load(name)
    person = attach(found.video.frames, found.video.boxes, found.annotation)
    objects = objects_at_contact(found.video, found.evidence)
    return training.contact_examples(found.video, pieces, person, objects, models)


def _missed_examples(task):
    """The persons of the rows, then the features and the IoU of the candidates, and how many
    persons the rows find."""
    load, name, pieces, models = task
    found = load(name)
    video = found.video
    person = decide(video, found.evidence, models, pieces)
    candidates = missed.candidates(video.frames, person, video.boxes, *found.evidence.claims())
    annotated = attach(video.frames, video.boxes, found.annotation)
    overlap = training.missed_examples(
        candidates, video.frames, person, annotated, found.annotation
    )
    counts = training.detection_counts(video.frames, video.boxes, found.annotation)
    return person, candidates.features, overlap, counts


def identities(names, load, group, left_out, workers):
    """For each group, the weights of the score and the model of the successions; for each video,
    its pieces."""
    with ProcessPoolExecutor(workers) as pool:
        read = dict(zip(names, pool.map(_read, [(load, name) for name in names])))
        linked = [name for name in names if read[name].successions is not None]
        examples = {
            name: training.succession_examples(
                read[name].pieces, read[name].successions, read[name].persons
            )
            for name in linked
        }
        successions = {
            g: training.succession_model([examples[name] for name in linked if group[name] != g])
            for g in (*set(group.values()), None)
        }
        scenes = {}
        for name in linked:
            r = read[name]
            likelihood = successions[group[name]].score(r.successions.features)
            cues = training.cues_of(r.offers, {kind: FLAT for kind in KINDS})
            scenes[name] = training.scene(
                r.last_frame, r.pieces, r.successions, r.persons, likelihood, cues
            )
        kept = [name for name in linked if name not in left_out]
        found = list(pool.map(_curve_examples, [(scenes[n], read[n].persons) for n in kept]))
        curves = {kind: training.curve([one[kind] for one in found]) for kind in KINDS}
        for name in kept:
            cues = {
                kind: cue and replace(cue, curve=curves[kind])
                for kind, cue in scenes[name].cues.items()
            }
            scenes[name] = replace(scenes[name], cues=cues)
        steepness = training.steepness([scenes[name] for name in kept])
        found = pool.map(_weight_examples, [(scenes[name], steepness) for name in kept])
        examples = dict(zip(kept, found))
    weights = {
        g: training.fit_weights(
            [examples[name] for name in kept if group[name] != g], steepness, curves
        )
        for g in successions
    }
    return weights, successions, {name: r.pieces for name, r in read.items()}


def at_contact(names, load, group, pieces, workers):
    """For each group, one model per pass. Two groups share the same models."""
    halves = {name: g // 2 for name, g in group.items()}
    models = {half: [] for half in (*set(halves.values()), None)}
    for _ in range(CONTACT_PASSES):
        tasks = [(load, name, pieces[name], models[halves[name]]) for name in names]
        with ProcessPoolExecutor(workers) as pool:
            examples = dict(zip(names, pool.map(_contact_examples, tasks)))
        for half, before in models.items():
            others = [examples[name] for name in names if halves[name] != half]
            learned = contact.ContactModel().fit(*map(np.concatenate, zip(*others)))
            models[half] = [*before, learned]
    return {g: models[None if g is None else g // 2] for g in (*set(group.values()), None)}


def missed_persons(names, load, group, pieces, models, left_out, workers):
    """For each group, its model; for each video, the persons of its rows."""
    tasks = [(load, name, pieces[name], models[group[name]]) for name in names]
    with ProcessPoolExecutor(workers) as pool:
        examples = dict(zip(names, pool.map(_missed_examples, tasks)))
    found, wrong, absent = sum(e[3] for e in examples.values())
    accuracy = found / (found + wrong + absent)
    out = {}
    for g in models:
        others = [
            examples[name][1:3]
            for name in names
            if group[name] != g and name not in left_out and len(examples[name][2])
        ]
        features, overlap = map(np.concatenate, zip(*others))
        out[g] = missed.MissedModel().fit(features, missed.worth(overlap, accuracy))
    return out, {name: example[0] for name, example in examples.items()}


def unclaimed_persons(names, load, looks, group, person, models, left_out):
    """For each group, its model. looks: gives the `Looks` of a video, see `run.refine`."""
    examples = {}
    for name in names:
        found = load(name)
        rows, before = added(found.video, person[name], found.evidence, models[group[name]].missed)
        written = missed.Written(*rows)
        sequences, pairs, features = nobody_claims(
            written, before, found.evidence, looks(name, found)
        )
        if len(pairs):
            every = readings.unclaimed(found.evidence.readings, rows[0], rows[2])
            annotated = attach(rows[0], rows[2], found.annotation)
            answers = training.unclaimed_examples(
                sequences, every, pairs, rows[0], rows[1], annotated, found.annotation
            )
            examples[name] = pairs, features, *answers
    return {
        g: training.unclaimed_model(
            [e for name, e in examples.items() if group[name] != g and name not in left_out]
        )
        for g in models
    }


def learn(
    names: Sequence[str],
    load: Callable[[str], Annotated],
    looks: Callable | None = None,
    left_out: Sequence[str] = (),
    count=8,
    workers=4,
) -> tuple[dict[int | None, Models], Mapping[str, int]]:
    """Group -> its models, None for those learned from all the videos, and the group of each video.

    load: reads a video; it is called in other processes. looks: see `unclaimed_persons`; without
    it, the detections that nobody claims are left out. left_out: videos from which only the model
    of the successions learns."""
    group = training.groups(names, count)
    weights, successions, pieces = identities(names, load, group, left_out, workers)
    print("identities: learned", flush=True)
    seen = [name for name in names if name not in left_out]
    near = at_contact(seen, load, group, pieces, workers)
    models = {
        g: Models(weights[g], successions[g], near[g], missed.MissedModel(), None) for g in weights
    }
    print("at contact: learned", flush=True)
    found, person = missed_persons(names, load, group, pieces, models, left_out, workers)
    models = {g: replace(m, missed=found[g]) for g, m in models.items()}
    print("missed persons: learned", flush=True)
    if looks is not None:
        nobody = unclaimed_persons(names, load, looks, group, person, models, left_out)
        models = {g: replace(m, unclaimed=nobody[g]) for g, m in models.items()}
        print("detections without a person: learned", flush=True)
    else:
        empty = unclaimed.UnclaimedModel(unclaimed.YesNo(), unclaimed.YesNo())
        models = {g: replace(m, unclaimed=empty) for g, m in models.items()}
    return models, group


def save(models: Mapping, group: Mapping[str, int], out: str | Path):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for g, one in models.items():
        one.save(out / ("models.pkl" if g is None else f"group_{g}.pkl"))
    (out / "groups.json").write_text(json.dumps(group, indent=1) + "\n")


def of_folder(folder: str) -> Annotated:
    folder = Path(folder)
    evidence = Evidence.of_folder(folder)
    video = evidence.video(*read_tracks(folder / "chain.txt"))
    with np.load(folder / "whole_video" / "portraits.npz") as saved:
        evidence.portraits, _ = load_portraits({name: saved[name] for name in saved.files})
    return Annotated(video, evidence, read_tracks(folder / "gt.txt"))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m holdtrack.whole_video.learn", description=__doc__.split("\n")[0]
    )
    parser.add_argument("folders", nargs="+", help="annotated videos that `run` has read")
    parser.add_argument("--out", required=True, help="folder of the models")
    parser.add_argument("--left-out", nargs="*", default=[], metavar="FOLDER")
    parser.add_argument("--weights", default="weights")
    parser.add_argument("--sapiensid", help="tasks/sapiensID/src of the official repository")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(argv)
    looks = None
    if options.sapiensid:
        from .signatures import SignatureReader

        weights = Path(options.weights)
        reader = SignatureReader(options.sapiensid, weights / "sapiensid", options.device)

        def looks(name, found):
            with np.load(Path(name) / "whole_video" / "portraits.npz") as saved:
                shown = saved["upper_body_rows"]
            pose133 = weights / "pose133.onnx"
            return Looks(Path(name), found.video, shown, Poses(Path(name)), reader, pose133)

    learned = learn(options.folders, of_folder, looks, options.left_out, workers=options.workers)
    save(*learned, options.out)


if __name__ == "__main__":
    main()
