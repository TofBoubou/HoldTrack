"""Choose the views of each piece, and read them with the portrait and player networks.

A piece has one view for every 12 frames, the least covered one. The portrait network turns it into
a vector and a weight. The player network says whether it shows a player.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from ..whole_video.similarity import Portraits, offers
from .pieces import Pieces, runs_of
from .video import Clip, Detections, covered, rows_by_frame

EVERY = 12  # frames
SHORTEST = 3  # boxes: a shorter run has no view
CUT = 0.3  # what a player cut by the border of the image counts, as a covered share
EDGE = 0.04  # margin of a stored portrait, as a share of the box
QUALITY = 94  # of its JPEG
TOGETHER = 64  # portraits read at once
FRAMES = 16  # images whose players are read at once


@dataclass
class Views:
    """row: the detection of each view, in the order of time. shown: share that nobody covers.
    vector, weight, sharpness: of the portrait network. player: score of the player network."""

    row: np.ndarray
    shown: np.ndarray
    vector: np.ndarray
    weight: np.ndarray
    sharpness: float
    player: np.ndarray


def choose(clip: Clip, detections: Detections, run):
    """The detections taken as views, and the share of each that nobody covers. run: of
    `pieces.link`."""
    boxes = detections.boxes
    outside = (boxes[:, 0] < 3) | (boxes[:, 2] > clip.width - 3) | (boxes[:, 3] > clip.height - 3)
    hidden = covered(detections.frames, boxes) + CUT * outside
    chosen = []
    for rows in runs_of(run, detections.frames):
        if len(rows) < SHORTEST:
            continue
        for part in np.array_split(rows, max(1, round(len(rows) / EVERY))):
            middle = np.abs(np.arange(len(part)) - len(part) / 2)
            chosen.append(part[np.argmin(hidden[part] + 1e-3 * middle)])
    chosen = np.array(chosen, int)
    chosen = chosen[np.argsort(detections.frames[chosen], kind="stable")]
    return chosen, 1 - hidden[chosen]


def store(image, box):
    """The portrait of a player, encoded. image: BGR."""
    import cv2

    margin = EDGE * (box[2:] - box[:2])
    x1, y1, x2, y2 = np.round(np.r_[box[:2] - margin, box[2:] + margin]).astype(int).clip(0)
    return cv2.imencode(".jpg", image[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1]


def _stored_crop(jpeg):
    """What the portrait network reads of a stored portrait."""
    import cv2

    from .networks import portrait_crop

    image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)[..., ::-1]
    height, width = image.shape[:2]
    margin = EDGE / (1 + 2 * EDGE)
    low, high = np.array([width, height]) * margin, np.array([width, height]) * (1 - margin)
    return portrait_crop(image, np.r_[low, high])


def read(clip: Clip, detections: Detections, run, portraits, players) -> Views:
    """portraits, players: the two networks."""
    import torch

    from .networks import as_input, device_of, half_precision, player_crop

    rows, shown = choose(clip, detections, run)
    by_frame = rows_by_frame(detections.frames[rows])
    stored, player = [None] * len(rows), np.zeros(len(rows), "f4")
    device = device_of(portraits)

    def crops(frame):
        image, out = clip.read(frame), []
        for k in by_frame[frame]:
            box = detections.boxes[rows[k]]
            stored[k] = store(image, box)
            out.append((k, player_crop(image[..., ::-1], box)))
        return out

    vector, weight = [], []
    with ThreadPoolExecutor(3) as pool, torch.inference_mode(), half_precision(device):
        frames = sorted(by_frame)
        for first in range(0, len(frames), FRAMES):
            found = [c for part in pool.map(crops, frames[first : first + FRAMES]) for c in part]
            score = players(as_input(np.stack([crop for _, crop in found]), device))
            player[[k for k, _ in found]] = score.float().cpu().numpy()
        for first in range(0, len(rows), TOGETHER):
            x = np.stack(list(pool.map(_stored_crop, stored[first : first + TOGETHER])))
            v, w = portraits(as_input(x, device))
            vector.append(v.cpu().numpy())
            weight.append(w.cpu().numpy())
    sharpness = float(portraits.sharpness.exp())
    vector = np.concatenate(vector).astype("f4") if vector else np.zeros((0, 512), "f4")
    weight = np.concatenate(weight) if weight else np.zeros(0, "f4")
    return Views(rows, shown, vector, weight, sharpness, player)


def compare(detections: Detections, pieces: Pieces, views: Views):
    """The piece and the weight of the portraits, what each piece offers to each of them, and how
    much each piece shows, see `whole_video.similarity.offers`."""
    piece = pieces.of_row[views.row]
    kept = np.flatnonzero(piece >= 0)
    vector = views.vector[kept]
    vector = vector / np.linalg.norm(vector, axis=1, keepdims=True)
    weight = views.weight[kept] * np.clip(views.shown[kept], 0.05, 1)
    found = Portraits(
        piece[kept],
        detections.frames[views.row[kept]],
        weight,
        1 - vector @ vector.T,
        views.sharpness,
        1.0,
    )
    order, offered, amount = offers(found, len(pieces))
    return found.piece[order], weight[order], offered, amount
