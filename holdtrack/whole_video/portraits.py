"""Choose the portraits of each piece: its clearest views of the upper body and of the legs.

A view is a square around the head and the shoulders, or around the legs, placed with the 133
keypoints. It is scored by the share of the square that nobody covers and by the confidence of
the keypoints. A piece keeps the best view of up to six intervals of equal length. A long piece
receives more views, far in time from those it has, and a piece without any clear view keeps its
best one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .video import iou

SIZE = 448  # pixels, side of a stored portrait
QUALITY = 93  # JPEG
INTERVALS = 6
INTERVAL = 8  # frames, the shortest
CLEAR = 0.12  # lowest score of a view
ONLY_VIEW = 0.04  # lowest score of the only view of a piece
MOST_VIEWS = 20
EXTRA_VIEW = 24  # one more view for each 24 frames beyond 48
HEAD, SHOULDERS, HIPS = slice(0, 5), slice(5, 7), slice(11, 13)
LEGS, KNEES_AND_ANKLES = slice(13, 23), slice(13, 17)


@dataclass
class Views:
    """One value per row. center: (rows, 2). side: of the square. score: see above."""

    center: np.ndarray
    side: np.ndarray
    score: np.ndarray


def poses_of_rows(frames, boxes, pose_frames, pose_boxes, same=0.6):
    """The pose of each row: the one estimated around the box that overlaps it most in its frame,
    or -1. A pose is given to one row only."""
    out = np.full(len(frames), -1)
    by_frame = np.argsort(pose_frames, kind="stable")
    known = pose_frames[by_frame]
    for frame in np.unique(frames):
        rows = np.flatnonzero(frames == frame)
        poses = by_frame[slice(*np.searchsorted(known, [frame, frame + 1]))]
        if not len(poses):
            continue
        overlap = iou(boxes[rows], pose_boxes[poses])
        while overlap.max() > same:
            i, j = np.unravel_index(overlap.argmax(), overlap.shape)
            out[rows[i]] = poses[j]
            overlap[i], overlap[:, j] = -1, -1
    return out


def keypoints_of_rows(poses, keypoints):
    """The keypoints of each row. A row without a pose has a confidence of minus infinity."""
    out = np.zeros((len(poses), *keypoints.shape[1:]))
    out[..., 2] = -np.inf
    found = poses >= 0
    out[found] = keypoints[poses[found]]
    return out


def free_share(frames, boxes, regions, points=12):
    """Share of each region that nobody covers. A person whose box ends lower in the image is in
    front and counts fully, the others count for a third."""
    out = np.ones(len(frames))
    grid = (np.arange(points) + 0.5) / points
    for frame in np.unique(frames):
        rows = np.flatnonzero(frames == frame)
        if len(rows) < 2:
            continue
        region, box = regions[rows], boxes[rows]
        x = region[:, 0, None] + grid * (region[:, 2] - region[:, 0])[:, None]
        y = region[:, 1, None] + grid * (region[:, 3] - region[:, 1])[:, None]
        in_x = (x[:, None] > box[None, :, 0, None]) & (x[:, None] < box[None, :, 2, None])
        in_y = (y[:, None] > box[None, :, 1, None]) & (y[:, None] < box[None, :, 3, None])
        cover = np.where(box[None, :, 3] > box[:, None, 3], 1.0, 0.33)
        np.fill_diagonal(cover, 0.0)
        hidden = (in_x[:, :, None, :] & in_y[:, :, :, None]) * cover[:, :, None, None]
        out[rows] = 1 - hidden.max(1).mean((1, 2))
    return out


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _upper_body(boxes, keypoints, seen):
    height = boxes[:, 3] - boxes[:, 1]
    side = 0.52 * height
    center = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1] + 0.5 * side]
    head, shoulders = seen[:, HEAD], seen[:, SHOULDERS]
    placed = (head.max(1) > 0.5) & (shoulders.max(1) > 0.5)

    def mean(part, weight, axis):
        return (keypoints[:, part, axis] * weight).sum(1) / np.maximum(weight.sum(1), 1e-6)

    head_x, head_y = mean(HEAD, head, 0), mean(HEAD, head, 1)
    neck_x, neck_y = mean(SHOULDERS, shoulders, 0), mean(SHOULDERS, shoulders, 1)
    length = np.hypot(neck_x - head_x, neck_y - head_y)
    fitted = np.clip(3.4 * length, 0.42 * height, 0.7 * height)
    middle = np.c_[(head_x + neck_x) / 2, (head_y - 0.6 * length + neck_y) / 2 + 0.12 * fitted]
    center = np.where(placed[:, None], middle, center)
    side = np.where(placed, fitted, side)
    confidence = 0.25 + 0.75 * np.c_[head.max(1), head.mean(1), shoulders].mean(1)
    return center, side, confidence * np.where(placed, 1.0, 0.5)


def _legs(boxes, keypoints, seen):
    height = boxes[:, 3] - boxes[:, 1]
    side = 0.6 * height
    center = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3] - 0.5 * side]
    visible = seen[:, LEGS] > 0.5
    placed = (visible[:, :4].sum(1) >= 2) & (visible.sum(1) >= 3)
    rows = np.flatnonzero(placed)
    if len(rows):
        points = np.where(visible[rows, :, None], keypoints[rows, LEGS, :2], np.nan)
        hips = np.where(seen[rows, HIPS] > 0.5, keypoints[rows, HIPS, 1], 1e9).min(1)
        low, high = np.nanmin(points, 1), np.nanmax(points, 1)
        low[:, 1] = np.minimum(low[:, 1], hips)
        center[rows] = (low + high) / 2
        extent = np.maximum(high[:, 1] - low[:, 1], 0.8 * (high[:, 0] - low[:, 0]))
        side[rows] = np.clip(1.3 * extent, 0.4 * height[rows], 0.75 * height[rows])
    confidence = 0.15 + 0.85 * seen[:, KNEES_AND_ANKLES].mean(1)
    return center, side, confidence * np.where(placed, 1.0, 0.5)


REGIONS = {"upper_body": _upper_body, "legs": _legs}


def views(frames, boxes, keypoints, kind) -> Views:
    seen = sigmoid((keypoints[..., 2] - 2.6) / 0.5)
    center, side, confidence = REGIONS[kind](boxes, keypoints, seen)
    half = side[:, None] / 2
    region = np.c_[np.maximum(center - half, boxes[:, :2]), np.minimum(center + half, boxes[:, 2:])]
    region[:, 2:] = np.maximum(region[:, 2:], region[:, :2] + 2)
    return Views(center, side, free_share(frames, boxes, region) * confidence)


def choose(frames, piece, score, pieces):
    """The rows kept as portraits, as two arrays: rows and their pieces. piece: position of the
    piece of each row in `Pieces.long`, -1 for a row of a short piece."""
    first, more = [], []
    for k in range(pieces):
        rows = np.flatnonzero(piece == k)
        if not len(rows):
            continue
        rows = rows[np.argsort(frames[rows], kind="stable")]
        time = frames[rows]
        length = time[-1] - time[0] + 1
        intervals = min(INTERVALS, max(1, int(np.ceil(length / INTERVAL))))
        bounds = np.linspace(time[0], time[-1] + 1, intervals + 1)
        taken = []
        for low, high in zip(bounds[:-1], bounds[1:]):
            inside = rows[(time >= low) & (time < high)]
            if len(inside) and score[inside].max() > CLEAR:
                taken.append(inside[score[inside].argmax()])
        first += [(row, k) for row in taken]
        in_order = np.sort(rows)
        if not taken:
            best = in_order[score[in_order].argmax()]
            if score[best] > ONLY_VIEW:
                more.append((best, k))
            continue
        clear = in_order[score[in_order] > CLEAR]
        wanted = min(MOST_VIEWS, INTERVALS + max(0, int((length - 48) // EXTRA_VIEW)))
        while len(taken) < wanted and len(clear):
            apart = np.abs(frames[clear][:, None] - frames[taken][None]).min(1)
            value = score[clear] * np.minimum(1, apart / EXTRA_VIEW) * (apart >= INTERVAL)
            if value.max() <= 0.03:
                break
            best = clear[value.argmax()]
            taken.append(best)
            more.append((best, k))
    chosen = [sorted(part, key=lambda view: frames[view[0]]) for part in (first, more)]
    chosen = np.array(chosen[0] + chosen[1], int).reshape(-1, 2)
    return chosen[:, 0], chosen[:, 1]


def crop(images: list[Path], frames, boxes, view: Views, rows):
    """JPEG portraits of the rows, and the box of the person in each portrait."""
    import cv2

    jpeg = [None] * len(rows)
    low = view.center[rows] - view.side[rows, None] / 2
    scale = SIZE / view.side[rows]
    current, image = None, None
    for k in np.argsort(frames[rows], kind="stable"):
        if frames[rows[k]] != current:
            current = frames[rows[k]]
            image = cv2.imread(str(images[current - 1]))
        r = scale[k]
        move = np.float32([[r, 0, -low[k, 0] * r], [0, r, -low[k, 1] * r]])
        kind = cv2.INTER_AREA if r < 1 else cv2.INTER_CUBIC
        portrait = cv2.warpAffine(
            image, move, (SIZE, SIZE), flags=kind, borderMode=cv2.BORDER_CONSTANT
        )
        jpeg[k] = cv2.imencode(".jpg", portrait, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].ravel()
    corner = np.c_[low, low]
    return jpeg, (boxes[rows] - corner) * scale[:, None]
