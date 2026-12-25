"""A video, its detections, and the geometry that the steps share."""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STRONG = 0.4  # score of a detection that makes the tracks
WEAK = 0.1  # score of a detection that only fills a gap or supports a tracker


@dataclass
class Clip:
    """images: the frames in order, numbered from 1."""

    name: str
    images: list[Path]
    fps: float
    width: int
    height: int

    @classmethod
    def of_folder(cls, folder: str | Path):
        """folder: a sequence of the benchmark, with its images in img1/, or a folder of images."""
        import cv2

        folder = Path(folder)
        inside = folder / "img1" if (folder / "img1").is_dir() else folder
        images = sorted(p for p in inside.iterdir() if p.suffix.lower() in (".jpg", ".png"))
        if not images:
            raise ValueError(f"no image in {inside}")
        height, width = cv2.imread(str(images[0])).shape[:2]
        fps, info = 25.0, configparser.ConfigParser()
        if info.read(folder / "seqinfo.ini"):
            fps = float(info["Sequence"]["frameRate"])
        return cls(folder.name, images, fps, width, height)

    @property
    def last(self):
        return len(self.images)

    def read(self, frame, flags=None):
        """The image of a frame, BGR."""
        import cv2

        path = str(self.images[frame - 1])
        return cv2.imread(path) if flags is None else cv2.imread(path, flags)

    def border(self, boxes):
        """Distance in pixels from each box to the closest border of the image."""
        x1, y1, x2, y2 = np.asarray(boxes).T
        return np.minimum.reduce([x1, y1, self.width - x2, self.height - y2])


@dataclass
class Detections:
    """Sorted by frame. frames: from 1. boxes: x1, y1, x2, y2."""

    frames: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray

    def above(self, score):
        kept = self.scores >= score
        return Detections(self.frames[kept], self.boxes[kept], self.scores[kept])


def rows_by_frame(frames):
    """Frame -> its rows, in the order of the rows."""
    if not len(frames):
        return {}
    order = np.argsort(frames, kind="stable")
    parts = np.split(order, np.flatnonzero(np.diff(frames[order])) + 1)
    return {int(frames[rows[0]]): rows for rows in parts}


def covered(frames, boxes):
    """Share of each box that lies under the other box of its frame that covers it most."""
    out = np.zeros(len(frames))
    for rows in rows_by_frame(frames).values():
        box = boxes[rows]
        low = np.maximum(box[:, None, :2], box[None, :, :2])
        high = np.minimum(box[:, None, 2:], box[None, :, 2:])
        both = np.clip(high - low, 0, None).prod(2)
        np.fill_diagonal(both, 0)
        out[rows] = (both / np.maximum((box[:, 2:] - box[:, :2]).prod(1), 1)[:, None]).max(1)
    return out


def carry(boxes, matrix):
    """Boxes carried by a homography: the center moves with it, and the size changes with its scale
    at the center."""
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    moved = np.c_[center, np.ones(len(boxes))] @ matrix.T
    area = np.abs(np.linalg.det(matrix)) / np.abs(moved[:, 2]) ** 3
    half = (boxes[:, 2:] - boxes[:, :2]) / 2 * np.sqrt(area)[:, None]
    center = moved[:, :2] / moved[:, 2:]
    return np.c_[center - half, center + half]


def between(motion, source, target):
    """The motion of the background from a frame to another one. motion: (frames, 3, 3), from the
    first frame to each frame."""
    return motion[target - 1] @ np.linalg.inv(motion[source - 1])
