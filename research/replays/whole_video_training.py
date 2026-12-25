"""Learn the decisions over the whole video again, from the stored outputs of the models.

Reads what `whole_video.py` reads on the 57 annotated videos, and the annotations of DanceTrack.
Writes one file of models per group of videos, and one learned from all of them. CPU only.

    python whole_video_training.py <replay data> <DanceTrack> <folder of the models>

<DanceTrack> is the folder of the dataset, with train/ and val/. Then

    python whole_video.py <replay data> <work folder> annotated57 <folder of the models>

decides the 57 videos with these models.
"""

import os
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from whole_video import read  # noqa: E402

from holdtrack.whole_video.learn import Annotated, learn, save  # noqa: E402
from holdtrack.whole_video.video import read_tracks  # noqa: E402

LEFT_OUT = ["dancetrack0008"]


def load(root, dataset, name):
    rows, evidence, _ = read(root, name)
    split = next(s for s in ("train", "val") if (dataset / s / name).exists())
    return Annotated(rows, evidence, read_tracks(dataset / split / name / "gt" / "gt.txt"))


def main():
    root, dataset, out = map(Path, sys.argv[1:4])
    root = root / "annotated57"
    names = sorted(path.stem for path in (root / "whole_video").glob("*.npz"))
    names.sort(key=lambda name: not (dataset / "val" / name).exists())  # the validation set first
    learned = learn(
        names,
        partial(load, root, dataset),
        lambda name, _: read(root, name)[2],
        LEFT_OUT,
        workers=int(os.environ.get("WORKERS", "4")),
    )
    save(*learned, out)


if __name__ == "__main__":
    main()
