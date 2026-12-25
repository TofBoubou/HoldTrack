"""Signatures of whole persons, by SapiensID.

A box is placed in the middle of a white square of 384 pixels. The network also takes 22 points:
the 17 joints of the body and five points of the face, read on the 133 keypoints of RTMW-L. Two
signatures are compared by their dot product. The code and the weights are those of its authors.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..faces.tables import MIN_EYES, TEMPLATE, five_points

SIZE = 384
LENGTH = 4096
JOINT_SCORE = 2.0  # of RTMW-L
FACE_ERROR = 6.0  # pixels, on a face aligned in 112 pixels


def face_error(keypoints):
    """How far the five points of the face are from those of an aligned face."""
    import cv2

    points = five_points(keypoints)
    eyes = np.hypot(*(points[0] - points[1]))
    if not np.isfinite(eyes) or eyes < MIN_EYES:
        return np.inf
    move, _ = cv2.estimateAffinePartial2D(points, TEMPLATE, method=cv2.LMEDS)
    if move is None:
        return np.inf
    return float(np.abs(points @ move[:, :2].T + move[:, 2] - TEMPLATE).sum(1).mean())


def _facing(points, shown):
    """The network expects every person to face the camera: the left side of the body on the right
    of the image, and the eyes and the nose between the ears and the shoulders."""
    points, shown = points.copy(), shown.copy()
    for left in range(1, 17, 2):
        pair, at = [left, left + 1], points[[left, left + 1], 0]
        if shown[pair].all():
            crossed = at[0] < at[1]
        else:
            crossed = (shown[left] and at[0] < 0.5) or (shown[left + 1] and at[1] > 0.5)
        if crossed:
            points[pair], shown[pair] = points[pair[::-1]], shown[pair[::-1]]
    if shown[3:7].all():
        across = points[3:7, 0]
        shown[:3] &= (across.min() <= points[:3, 0]) & (points[:3, 0] <= across.max())
    return points, shown


def portrait(image, box, keypoints=None):
    """image: the frame, BGR. keypoints: (133, 3) or None. Returns the square in RGB, the part of
    it that holds the box, and the 22 points as shares of its side, -1 where unknown."""
    import cv2

    height, width = image.shape[:2]
    x0, y0 = (int(round(max(0, v))) for v in box[:2])
    x1, y1 = int(round(min(width, box[2]))), int(round(min(height, box[3])))
    crop = image[y0:y1, x0:x1, ::-1]
    h, w = crop.shape[:2]
    side = max(h, w)
    left, top = (side - w) // 2, (side - h) // 2
    square = np.full((side, side, 3), 255, np.uint8)
    square[top : top + h, left : left + w] = crop
    kind = cv2.INTER_AREA if side > SIZE else cv2.INTER_LINEAR
    square = cv2.resize(square, (SIZE, SIZE), interpolation=kind)
    scale = SIZE / side
    inside = np.zeros((SIZE, SIZE), bool)
    rows = slice(int(np.floor(top * scale)), int(np.ceil((top + h) * scale)))
    columns = slice(int(np.floor(left * scale)), int(np.ceil((left + w) * scale)))
    inside[rows, columns] = True

    def place(points):
        return (points.astype(float) - [x0 - left, y0 - top]) / side

    points = np.full((22, 2), -1.0, "f4")
    if keypoints is not None:
        body = place(keypoints[:17, :2])
        shown = (keypoints[:17, 2] >= JOINT_SCORE) & (body >= 0).all(1) & (body <= 1).all(1)
        body, shown = _facing(body, shown)
        points[:17][shown] = body[shown]
        if face_error(keypoints) <= FACE_ERROR:
            face = place(five_points(keypoints))
            if ((face >= 0) & (face <= 1)).all():
                points[17:] = face
    return square, inside, points


class SignatureReader:
    """source: the folder `tasks/sapiensID/src` of the official repository. weights: the folder of
    the checkpoint `sapiensid_wb12m`, with model.yaml and model.pth."""

    def __init__(self, source: str | Path, weights: str | Path, device="cuda"):
        import torch
        import yaml
        from easydict import EasyDict

        sys.path.insert(0, str(source))
        from models.sapiens_id import load_model

        configuration = yaml.safe_load((Path(weights) / "model.yaml").read_text())
        network = load_model(EasyDict(configuration))
        state = torch.load(
            Path(weights) / "model.pth", map_location="cpu", mmap=True, weights_only=True
        )
        network.load_state_dict(state)
        self.network, self.device = network.eval().to(device), device

    def read(self, portraits, batch=6):
        """portraits: results of `portrait`. Returns one unit vector per portrait."""
        import torch

        out = np.zeros((len(portraits), LENGTH), "f4")
        torch.manual_seed(0)  # the network breaks ties between empty patches at random
        for first in range(0, len(portraits), batch):
            part = portraits[first : first + batch]
            again = part * 2 if len(part) == 1 else part  # a batch has two portraits at least
            square, inside, points = (
                torch.from_numpy(np.stack(values)).to(self.device) for values in zip(*again)
            )
            square = square.permute(0, 3, 1, 2).float() / 127.5 - 1
            with (
                torch.inference_mode(),
                torch.autocast(self.device, dtype=torch.bfloat16),
            ):
                found = self.network(square, foreground_masks=inside, ldmks=points).float()
            found = torch.nn.functional.normalize(found, dim=1)
            out[first : first + len(part)] = found[: len(part)].cpu().numpy()
        return out
