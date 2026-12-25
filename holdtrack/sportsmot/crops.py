"""Cut the crops on which the networks learn, from annotated videos.

A crop holds the box with a margin around it, so that `network_training` can move the box. The
crops of a video are kept in one file: the JPEGs, and one row per crop with its frame, its label,
the share of the box that nobody covers, and the box inside the crop.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..whole_video.video import iou
from .training import read_annotation
from .video import Clip, covered, rows_by_frame

PERSONS = "yolo26x.pt"  # public detector of persons, fetched by `ultralytics`
PERSON_SCORE = 0.35
SAME_PERSON = 0.2  # IoU with a player over which a person is that player
ON_PLAYER = 0.3  # share of a person covered by a player over which it is left out
HEIGHTS = 0.45, 2.2  # of a person who does not play, as a share of the height of the players


@dataclass(frozen=True)
class Kind:
    """first, every: the frames. margin: around the box. quality: of the JPEG. smallest: side in
    pixels under which a crop is left out."""

    first: int
    every: int
    margin: float
    quality: int
    smallest: int


KINDS = {
    "portraits": Kind(1, 6, 0.15, 94, 8),
    "boxes": Kind(1, 4, 0.45, 95, 6),
    "players": Kind(4, 12, 0.3, 92, 8),
}


@dataclass
class Crops:
    """data: the JPEGs one after the other. ends: where each one starts, and the end of the last.
    label: the annotated player, or for `players` 1 for a player and 0 for another person."""

    data: np.ndarray
    ends: np.ndarray
    frame: np.ndarray
    label: np.ndarray
    shown: np.ndarray
    box: np.ndarray

    def __len__(self):
        return len(self.frame)

    def image(self, k):
        """RGB."""
        import cv2

        jpeg = np.asarray(self.data[self.ends[k] : self.ends[k + 1]])
        return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1]

    @classmethod
    def load(cls, folder: Path):
        rows = np.load(folder / "rows.npz")
        return cls(np.memmap(folder / "crops.bin", "u1", "r"), **rows)


def _around(box, kind, name):
    size = box[2:] - box[:2]
    if name == "boxes":  # the window of the box network follows the longest side
        size = size.max() * np.array([0.8, 1])
    margin = kind.margin * size
    return np.round(np.r_[box[:2] - margin, box[2:] + margin]).astype(int)


def others(found, players):
    """The persons, among those that a detector finds, who are none of the players."""
    if not len(players) or not len(found):
        return found[:0]
    low = np.maximum(found[:, None, :2], players[None, :, :2])
    high = np.minimum(found[:, None, 2:], players[None, :, 2:])
    under = np.clip(high - low, 0, None).prod(2).max(1)
    under = under / np.maximum((found[:, 2:] - found[:, :2]).prod(1), 1)
    height = (found[:, 3] - found[:, 1]) / np.median(players[:, 3] - players[:, 1])
    apart = (iou(found, players).max(1) < SAME_PERSON) & (under < ON_PLAYER)
    return found[apart & (height > HEIGHTS[0]) & (height < HEIGHTS[1])]


def cut(folder: Path, name, out: Path, persons=None):
    """name: portraits, boxes or players. persons: detector of `PERSONS`, for the players."""
    import cv2

    kind, clip = KINDS[name], Clip.of_folder(folder)
    frames, player, boxes = read_annotation(folder)
    by_frame, shown = rows_by_frame(frames), 1 - covered(frames, boxes)
    limit = np.array([clip.width, clip.height])
    out.mkdir(parents=True, exist_ok=True)
    rows, ends = [], [0]
    with open(out / "crops.bin", "wb") as stream:
        for frame in range(kind.first, clip.last + 1, kind.every):
            own = by_frame.get(frame, np.zeros(0, int))
            if not len(own):
                continue
            image = clip.read(frame)
            wanted = [(boxes[k], player[k], shown[k]) for k in own]
            if name == "players":
                options = dict(imgsz=1280, conf=PERSON_SCORE, classes=[0], half=True)
                found = persons.predict(image, verbose=False, **options)[0].boxes
                found = others(found.xyxy.cpu().numpy(), boxes[own])
                wanted = [(box, 1, 1) for box, *_ in wanted] + [(box, 0, 1) for box in found]
            for box, label, share in wanted:
                around = _around(box, kind, name)
                low, high = around[:2].clip(0), np.minimum(around[2:], limit)
                side = box[2:] - box[:2] if name == "boxes" else high - low
                if (side < kind.smallest).any():
                    continue
                part = image[low[1] : high[1], low[0] : high[0]]
                jpeg = cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, kind.quality])[1]
                stream.write(jpeg.tobytes())
                ends.append(ends[-1] + len(jpeg))
                rows.append(np.r_[frame, label, share, box - np.tile(low, 2)])
    rows = np.array(rows, "f4").reshape(-1, 7)
    columns = dict(zip(("frame", "label", "shown"), rows[:, :3].T), box=rows[:, 3:])
    np.savez(out / "rows.npz", ends=np.array(ends), **columns)
    return len(rows)
