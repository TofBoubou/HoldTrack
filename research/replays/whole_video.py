"""Replay of the stages over the whole video, from stored outputs of the models to the final tracks.

Reads the tracks of the learned readers, the objects of the passes of SAM 3, the boxes around their
masks, the four detector readings and the comparisons between portraits, then runs the identities
over the whole video, the decision frame by frame at contact and the persons who were missed. The 35
files of the test set must be byte-identical to the submission of the complete system, and those of
the 57 annotated videos to the stored digests. CPU only. The replay data are described in
docs/REPRODUCE.md.

    python whole_video.py <replay data> <work folder> <weights>/whole_video/models.pkl
    python whole_video.py <replay data> <work folder> annotated57 [<folder of the models>]

On the 57 annotated videos the models are those of the group that does not hold the video. The
folder of the models can be one that `whole_video_training.py` wrote.
"""

import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from holdtrack.whole_video import masks, unclaimed, video
from holdtrack.whole_video.readings import LEAST_SCORE, READINGS, Detections
from holdtrack.whole_video.run import (
    Evidence,
    Models,
    carriers,
    load_portraits,
    refine,
    write_tracks,
)

HERE = Path(__file__).resolve().parent


def boxes_of(path):
    with open(path) as file:
        rows = json.load(file)
    rows = rows if isinstance(rows, list) else rows.get("predictions", rows.get("rows", rows))
    if isinstance(rows[0], dict):
        frames = [r.get("frame", r.get("image_id")) for r in rows]
        boxes = [r.get("box", r.get("bbox", r.get("xyxy"))) for r in rows]
        return frames, boxes, [r["score"] for r in rows]
    return [r[0] + 1 for r in rows], [r[2:6] for r in rows], [r[6] for r in rows]


def detections(folder: Path, name: str, saved):
    """The boxes of a detector on a video, from the inputs of the chain or from `saved`."""
    if f"read_{name}_frames" in saved:
        found = [saved[f"read_{name}_{part}"] for part in ("frames", "boxes", "scores")]
        return Detections(found[0].astype(int), *found[1:])
    path = folder / {"yolo_mirrored": "yolo_mirror"}.get(name, name)
    if name == "dfine":
        found = boxes_of(path / f"{saved['name']}.json")
    else:
        with np.load(path / f"{saved['name']}.npz", allow_pickle=True) as z:
            frames = z["frame"] if "frame" in z.files else z["frames"]
            scores = z["score"] if "score" in z.files else z["scores"]
            found = frames.astype(int) + 1, z["boxes"], scores
    return Detections.sorted(*map(np.asarray, found), least=LEAST_SCORE[name])


def read(root: Path, name: str):
    """The rows of a video, the evidence, and what the reader of whole persons found."""
    with np.load(root / "whole_video" / f"{name}.npz") as z:
        saved = {key: z[key] for key in z.files}
    saved["name"] = name
    stored = (
        root / "passes" / name if (root / "passes").exists() else root / "videos" / name / "passes"
    )
    passes = {}
    for one in video.PASSES:
        if f"pass_{one}_frames" in saved:
            parts = (saved[f"pass_{one}_{part}"] for part in ("frames", "objects", "boxes"))
            frames, objects, boxes = parts
            passes[one] = frames.astype(int), objects.astype(int), boxes
        elif (stored / f"{one}.txt").exists():
            passes[one] = video.read_tracks(stored / f"{one}.txt")
    around = {
        one: saved[f"mask_{one}"].astype(float)
        if f"mask_{one}" in saved
        else masks.read_masks(root / "masks" / name / f"{one}.txt")
        for one in masks.PASSES
    }
    readings = [detections(root / "detectors", one, saved) for one in READINGS]
    evidence = Evidence(passes, around, readings, load_portraits(saved)[0])
    rows = evidence.video(
        saved["frames"].astype(int), saved["identities"].astype(int), saved["boxes"]
    )

    def looks(found, written):
        views = [len(unclaimed.clearest(found, members)) for members in found.members]
        if "views" not in saved or views != saved["views"].tolist():
            return None
        known = saved["upper_body_rows"]
        person = carriers(written, rows.frames[known], rows.boxes[known])
        parts = np.split(saved["resemblance"][:, person >= 0], np.cumsum(views)[:-1])
        return parts, person[person >= 0]

    return rows, evidence, looks


def replay(task):
    root, name, models = task
    rows, evidence, looks = read(root, name)
    return name, refine(rows, evidence, Models.load(models), looks)


def main():
    data, work, models, *learned = sys.argv[1:]
    annotated = models == "annotated57"
    root = Path(data) / ("annotated57" if annotated else "test35")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    names = sorted(path.stem for path in (root / "whole_video").glob("*.npz"))
    if annotated:
        folder = Path(learned[0]) if learned else root / "whole_video_models"
        group = json.loads((folder / "groups.json").read_text())
        tasks = [(root, name, folder / f"group_{group[name]}.pkl") for name in names]
    else:
        tasks = [(root, name, models) for name in names]
    digests = (HERE / f"whole_video_{root.name}.sha256").read_text().splitlines()
    expected = dict(line.split()[::-1] for line in digests)
    same = 0
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "4"))) as pool:
        for name, rows in pool.map(replay, tasks):
            path = work / f"{name}.txt"
            write_tracks(path, *rows)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            identical = expected.get(path.name) == digest
            same += identical
            verdict = "identical" if identical else "DIFFERENT"
            print(f"{name}: {len(rows[0])} rows {verdict}", flush=True)
    print(f"{same} of {len(names)} files identical to the stored digests")
    sys.exit(same != len(names))


if __name__ == "__main__":
    main()
