"""Portraits made of faces: one per piece and per window of 24 frames.

The aligned faces of the face steps are read by AdaFace IR-101, fine-tuned to tell apart the
persons of a video. A face counts more when nobody covers it, when it is sharp and when its
alignment is accurate. The mean of the other persons around the same time is removed.
"""

from __future__ import annotations

import os

import numpy as np

from .portraits import free_share, sigmoid
from .similarity import Portraits

WINDOW = 24  # frames
FEWEST = 10  # faces in a video
SHARPNESS = 8.0
POWER = 1.1
FACE = slice(23, 91)  # keypoints of the face, among 133


def clearness(frames, boxes, rows, keypoints, norm, residual):
    """How clear each face is, from 0 to 1: its share that nobody covers, the norm of its
    embedding and the accuracy of its alignment. rows: row of each face. keypoints: of its pose."""
    points = keypoints[:, FACE, :2]
    region = np.array(boxes, float)
    region[rows] = np.c_[points.min(1), points.max(1)]
    region[:, 2:] = np.maximum(region[:, 2:], region[:, :2] + 2)
    free = free_share(frames, boxes, region)[rows]
    return free * sigmoid((norm - 13) / 2.0) * sigmoid((9 - residual) / 2.0)


def windows(piece, frame, embedding, clear, residual) -> Portraits | None:
    """One portrait per piece and window. piece: -1 for a face outside the pieces."""
    kept = piece >= 0
    if len(piece) < FEWEST or kept.sum() < FEWEST:
        return None
    x = embedding.astype("f4")
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    weight = np.clip(np.sqrt(clear), 0.05, 1) * np.exp(-residual / 4.0)
    weight = np.maximum(weight, 1e-6)[kept]
    keys = piece[kept].astype("i8") * 10000 + frame[kept] // WINDOW
    keys, index = np.unique(keys, return_inverse=True)
    amount = np.bincount(index, weight)
    mean = np.zeros((len(keys), x.shape[1]), "f4")
    np.add.at(mean, index, x[kept] * weight[:, None].astype("f4"))
    mean /= np.maximum(amount, 1e-9)[:, None]
    piece, window = keys // 10000, keys % 10000
    shown = amount / (amount + 1)
    others = np.exp(-np.abs(window[:, None] - window[None]).astype(float)) * shown[None]
    others[piece[:, None] == piece[None]] = 0
    mean = mean - (others @ mean) / np.maximum(others.sum(1), 1e-9)[:, None]
    mean = mean / np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-6)
    return Portraits(
        piece,
        window * WINDOW + WINDOW // 2,
        shown.astype("f4"),
        (1 - mean @ mean.T).astype("f4"),
        SHARPNESS,
        POWER,
    )


def build_network():
    """IR-101, with the layer names of the public checkpoint of AdaFace."""
    from torch import nn

    class Block(nn.Module):
        def __init__(self, before, after, stride):
            super().__init__()
            self.shortcut_layer = (
                nn.MaxPool2d(1, stride)
                if before == after
                else nn.Sequential(
                    nn.Conv2d(before, after, 1, stride, bias=False), nn.BatchNorm2d(after)
                )
            )
            self.res_layer = nn.Sequential(
                nn.BatchNorm2d(before),
                nn.Conv2d(before, after, 3, 1, 1, bias=False),
                nn.BatchNorm2d(after),
                nn.PReLU(after),
                nn.Conv2d(after, after, 3, stride, 1, bias=False),
                nn.BatchNorm2d(after),
            )

        def forward(self, x):
            return self.res_layer(x) + self.shortcut_layer(x)

    class FaceNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layer = nn.Sequential(
                nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64)
            )
            blocks, before = [], 64
            for after, count in ((64, 3), (128, 13), (256, 30), (512, 3)):
                blocks.append(Block(before, after, 2))
                blocks += [Block(after, after, 1) for _ in range(count - 1)]
                before = after
            self.body = nn.Sequential(*blocks)
            self.output_layer = nn.Sequential(
                nn.BatchNorm2d(512),
                nn.Dropout(0.0),
                nn.Flatten(),
                nn.Linear(512 * 49, 512),
                nn.BatchNorm1d(512, affine=False),
            )

        def forward(self, x):
            return self.output_layer(self.body(self.input_layer(x)))

    return FaceNetwork()


def load_network(path, device="cuda"):
    """A fine-tuned checkpoint, or the public one of AdaFace IR-101."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    names = ("input_layer", "body", "output_layer")

    def short(key):
        return next((key[key.index(name) :] for name in names if name in key), key)

    network = build_network()
    network.load_state_dict(
        {short(k): v.float() if v.is_floating_point() else v for k, v in state.items()}
    )
    return network.to(device).eval()


def as_input(images, device):
    """Aligned faces as OpenCV decodes them -> network input."""
    import torch

    x = torch.from_numpy(np.stack(images)).to(device, non_blocking=True)
    return (x[..., [2, 1, 0]].permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.5


def embed(network, jpeg, batch=128):
    """Unit embedding of each face, the mean of the face and of its mirror image, in float16."""
    import cv2
    import torch
    from torch.nn.functional import normalize

    device = next(network.parameters()).device
    out = np.zeros((len(jpeg), 512), "f2")
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        for first in range(0, len(jpeg), batch):
            faces = [cv2.imdecode(j, cv2.IMREAD_COLOR) for j in jpeg[first : first + batch]]
            x = as_input(faces, device)
            both = [normalize(network(y).float(), dim=1) for y in (x, x.flip(3))]
            out[first : first + batch] = normalize(sum(both), dim=1).cpu().numpy()
    return out


def faces_of_rows(folder, video, poses, keypoints):
    """The faces of a video folder whose face tables are written: the row that shows each face, its
    clearness, the residual of its alignment, the stored embedding of the public network and its
    aligned image, still encoded.

    poses: the pose of each row. keypoints: of the poses."""
    tables = os.path.join(folder, "faces")
    with np.load(os.path.join(tables, "adaface_clean.npz")) as saved:
        table = {k: saved[k] for k in ("rows", "embedding", "norm_single", "residual")}
    row_of_pose = np.full(len(keypoints), -1)
    found = np.flatnonzero(poses >= 0)
    row_of_pose[poses[found]] = found
    kept = np.flatnonzero(row_of_pose[table["rows"]] >= 0)
    pose = table["rows"][kept]
    rows, residual = row_of_pose[pose], table["residual"][kept]
    with np.load(os.path.join(tables, "aligned.npz")) as saved:
        place = np.full(len(keypoints), -1)
        place[saved["rows"]] = np.arange(len(saved["rows"]))
        data, offsets = saved["jpeg"], saved["offsets"]
    images = [data[offsets[k] : offsets[k + 1]] for k in place[pose]]
    if len(rows):
        clear = clearness(
            video.frames, video.boxes, rows, keypoints[pose], table["norm_single"][kept], residual
        )
    else:
        clear = np.zeros(0)
    return rows, clear, residual, table["embedding"][kept], images


def read_folder(folder, network, video, piece, poses, keypoints):
    """The face portraits of a video folder, or None. network: a loaded network, or None to read the
    stored embeddings of the public one. piece: position of the piece of each row, -1 outside the
    pieces. poses, keypoints: see `faces_of_rows`."""
    rows, clear, residual, embedding, images = faces_of_rows(folder, video, poses, keypoints)
    if not len(rows):
        return None
    if network is not None:
        embedding = embed(network, images)
    return windows(piece[rows], video.frames[rows], embedding, clear, residual)
