"""How a person moves and what they look like, with the motion of the camera removed."""

from __future__ import annotations

import numpy as np

from .scene import Scene, carry


def center(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def height(boxes):
    return boxes[..., 3] - boxes[..., 1]


def edge(scene: Scene, box, size):
    """Distance to the nearest side of the image, in heights of the person."""
    return min(box[0], scene.clip.width - box[2]) / size


def zoom(matrix):
    return np.sqrt(abs(np.linalg.det(matrix[:2, :2])))


def between(motion, source, target):
    return motion[target] @ np.linalg.inv(motion[source])


def velocity(scene: Scene, rows):
    """Pixels per frame over some rows of one person, in the frame of the last of them."""
    if len(rows) < 3:
        return np.zeros(2)
    frames, last = scene.frames[rows], int(scene.frames[rows[-1]])
    motion = scene.clip.motion
    centers = np.array(
        [center(carry(motion, int(scene.frames[r]), last, scene.boxes[r])) for r in rows]
    )
    time = frames - frames.mean()
    slope = (time[:, None] * (centers - centers.mean(0))).sum(0)
    return slope / max((time**2).sum(), 1e-9)


class Camera:
    """moved: pixels that the center of the image moves at each frame. zoomed: logarithm of the
    change of scale. usual: median speed, in heights of the image per second."""

    def __init__(self, scene: Scene):
        clip = scene.clip
        self.moved, self.zoomed = np.zeros(clip.last + 2), np.zeros(clip.last + 2)
        middle = np.array([clip.width / 2, clip.height / 2, 1.0])
        for frame in range(clip.first + 1, clip.last + 1):
            matrix = between(clip.motion, frame - 1, frame)
            self.moved[frame] = np.hypot(*((matrix @ middle)[:2] - middle[:2]))
            self.zoomed[frame] = np.log(zoom(matrix))
        speed = self.moved / clip.height
        self.usual = float(np.median(speed[clip.first + 1 : clip.last + 1])) * clip.fps
        self.path, self.zoom_path = np.cumsum(speed), np.cumsum(self.zoomed)


class Looks:
    """The appearance of the persons, from the features of their crops."""

    def __init__(self, scene: Scene):
        self.rows, self.features = scene.crops_of_rows()
        self.frames = scene.frames[self.rows]
        self.of = {}
        for k, row in enumerate(self.rows):
            self.of.setdefault(int(scene.identity[row]), []).append((int(self.frames[k]), k))
        self.of = {one: np.array(sorted(crops)) for one, crops in self.of.items()}

    def between(self, identity, first, last):
        """Mean feature of an identity over some frames, or None."""
        if identity not in self.of:
            return None
        frames, crops = self.of[identity].T
        return mean_look(self.features, crops[(frames >= first) & (frames <= last)])


def mean_look(features, crops):
    if not len(crops):
        return None
    mean = features[crops].mean(0)
    return mean / (np.linalg.norm(mean) + 1e-9)


def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def whiten(features, piece, size=48):
    """The features in a space fitted on the video itself: what varies inside a piece is reduced
    and what separates the pieces is kept. No annotation is read."""
    x = features - features.mean(0)
    x = unit(x @ np.linalg.svd(x, full_matrices=False)[2][:192].T)
    pieces = [p for p in np.unique(piece) if (piece == p).sum() >= 4]
    if len(pieces) < 4:
        return x
    rest = np.concatenate([x[piece == p] - x[piece == p].mean(0) for p in pieces])
    spread = rest.T @ rest / len(rest)
    spread = 0.5 * spread + 0.5 * np.trace(spread) / len(spread) * np.eye(len(spread))
    values, vectors = np.linalg.eigh(spread)
    white = x @ ((vectors / np.sqrt(np.maximum(values, 1e-9))) @ vectors.T)
    means = np.array([white[piece == p].mean(0) for p in pieces])
    axes = np.linalg.svd(means - means.mean(0), full_matrices=False)[2]
    return unit(white @ axes[:size].T)
