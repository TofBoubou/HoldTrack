"""Replay of the steps after the box corrector on the seven videos of the MOT17 test set.

From the stored outputs of the models (tracks of the base system, the same tracks after the box
corrector, appearance features, camera motion, mask boxes of the four SAM 3 passes, detections of
the five readings) to the files of the submission: identity at the return of a person, identity
over the whole video, missed persons, gaps filled under camera motion, smoothing of the edges.
The server lists 42 files, the 14 videos under three detector names; the seven training videos
are filled with stored public tracks. Each file must be byte-identical to the submission.
CPU only. The replay data are described in docs/MOT17.md.

    python mot17_test.py <replay data> <work folder> <weights>/mot17/whole_video.pkl

The environment variable WORKERS sets the number of videos run at a time (3 by default).
"""

import hashlib
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from holdtrack.identity.returns import ReturnVideo, cut_returns, link_returns
from holdtrack.mot17.run import Models, decide, make_clip, track_lines
from holdtrack.mot17.scene import PASSES, READINGS
from holdtrack.steps.camera_motion import load_motion
from holdtrack.steps.finishing import mot_lines

DATA = os.path.abspath(sys.argv[1]) + "/mot17"
WORK = os.path.abspath(sys.argv[2])
MODELS = os.path.abspath(sys.argv[3])
TEST = DATA + "/test"
SEQUENCES = json.load(open(DATA + "/sequences.json"))
VIDEOS = sorted(name for name, info in SEQUENCES.items() if info["split"] == "test")
TRAINING = sorted(name for name, info in SEQUENCES.items() if info["split"] == "train")
SUFFIXES = ("DPM", "FRCNN", "SDP")
MASKS = dict(zip(PASSES, ("masks_forward", "masks_exclusive", "masks_guarded", "masks_backward")))


def rows_of(path):
    """Frames, identities and boxes (x1, y1, x2, y2) of a MOT file."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    boxes = np.c_[rows[:, 2:4], rows[:, 2:4] + rows[:, 4:6]]
    return rows[:, 0].astype(np.int64), rows[:, 1].astype(np.int64), boxes


def returns():
    """Identity at the return of a person: cut, then link. One identity per row of the tracks."""
    videos = {}
    for video in VIDEOS:
        info = SEQUENCES[video]
        frames, identities, boxes = rows_of(f"{TEST}/tracks/{video}.txt")
        motion = load_motion(f"{TEST}/camera/{video}.npz")
        cut, cuts = cut_returns(frames, identities, boxes, info["fps"], motion)
        videos[video] = ReturnVideo(
            frames,
            cut,
            boxes,
            info["fps"],
            info["width"],
            info["height"],
            motion,
            np.load(f"{TEST}/crops/{video}.npy"),
            np.load(f"{TEST}/features/{video}.npz")["features"],
        )
        print(f"{video}: {len(frames)} rows, {cuts} cuts", flush=True)
    identities, links = link_returns(videos)
    for video in VIDEOS:
        np.save(f"{WORK}/identities/{video}.npy", identities[video])
        print(f"{video}: {len(links[video])} links", flush=True)


def whole_video(video):
    """The stages over the whole video, on the tracks after the box corrector."""
    frames, _, boxes = rows_of(f"{TEST}/tracks/{video}.txt")
    crops = np.load(f"{TEST}/crops/{video}.npy")
    readings = {}
    with np.load(f"{TEST}/readings/{video}.npz") as z:
        for name in READINGS:
            seen = [z[f"{name}_{what}"] for what in ("frames", "boxes", "scores")]
            readings[name] = seen[0].astype(int) + 1, *seen[1:]
    clip = make_clip(
        SEQUENCES[video],
        f"{TEST}/corrected/{video}.txt",
        np.load(f"{WORK}/identities/{video}.npy"),
        f"{TEST}/camera/{video}.npz",
        {name: f"{TEST}/{folder}/{video}.txt" for name, folder in MASKS.items()},
        readings,
        (frames[crops], boxes[crops], np.load(f"{TEST}/features/{video}.npz")["features"]),
    )
    clip, counts = decide(clip, Models.load(MODELS))
    return "\n".join(track_lines(clip)) + "\n", counts


def normalized(path, frame_count):
    """A MOT file, sorted and written with two decimals."""
    frames, identities, boxes = rows_of(path)
    order = np.lexsort((identities, frames))
    assert frames.min() >= 1 and frames.max() <= frame_count, path
    assert len(set(zip(frames.tolist(), identities.tolist()))) == len(frames), path
    return "\n".join(mot_lines(frames[order], identities[order], boxes[order])) + "\n"


def main():
    os.makedirs(WORK + "/identities", exist_ok=True)
    os.makedirs(WORK + "/submission", exist_ok=True)
    returns()
    files = {
        video: normalized(f"{DATA}/train/public/{video}.txt", SEQUENCES[video]["frames"])
        for video in TRAINING
    }
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 3))) as pool:
        for video, (text, counts) in zip(VIDEOS, pool.map(whole_video, VIDEOS)):
            files[video] = text
            print(f"{video}: {text.count(chr(10))} rows, {counts}", flush=True)

    # The 42 files of the submission, and their comparison with the stored digests.
    lines = open(DATA + "/submission.sha256").read().splitlines()
    expected = dict(line.split()[::-1] for line in lines if line)
    names, identical = [], 0
    for video, text in sorted(files.items()):
        digest = hashlib.sha256(text.encode()).hexdigest()
        same = expected.get(video + ".txt") == digest
        identical += same
        print(f"{video}: {'identical' if same else 'DIFFERENT'} {digest}", flush=True)
        for suffix in SUFFIXES:
            name = f"{video[:-6]}-{suffix}.txt"
            open(f"{WORK}/submission/{name}", "w").write(text)
            names.append(name)
    with zipfile.ZipFile(WORK + "/submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(names):
            entry = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(entry, open(f"{WORK}/submission/{name}", "rb").read())
    print(f"{identical} of {len(files)} files identical to the submission; {len(names)} zipped")
    return 0 if identical == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())
