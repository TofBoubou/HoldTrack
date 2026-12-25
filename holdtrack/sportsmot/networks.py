"""The three networks of SportsMOT, and the crops that they read.

A `PortraitNetwork` turns a portrait of a player into a vector and a weight, a `BoxNetwork` finds
the four edges of a player in an enlarged crop, and a `PlayerNetwork` separates the players from the
referees, coaches and substitutes. Each one is a DINOv2 trained further by `network_training`.

Images and crops are RGB, uint8. Boxes are x1, y1, x2, y2.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional

GRAY = (114, 114, 114)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PORTRAIT = 280, 140  # height, width
WINDOW = 280, 196
PLAYER = 224, 168
MARGIN = 0.22  # around the box in its window, on each side, as a share of the box
BORDER = MARGIN / (1 + 2 * MARGIN)  # the same, as a share of the window
STEPS, REACH = 65, 0.24  # positions of an edge, as a share of the window


def _backbone(name, size):
    import timm

    return timm.create_model(name, pretrained=False, img_size=size, num_classes=0)


class PortraitNetwork(nn.Module):
    """A portrait gives a unit vector, and a weight that says how much it shows."""

    BACKBONE = "vit_base_patch14_dinov2"

    def __init__(self):
        super().__init__()
        self.backbone = _backbone(self.BACKBONE, PORTRAIT)
        self.attention = nn.Linear(768, 4)
        self.vector = nn.Sequential(nn.LayerNorm(768 * 5), nn.Linear(768 * 5, 512))
        self.weight = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 1))
        self.sharpness = nn.Parameter(torch.tensor(2.7))  # logarithm
        nn.init.zeros_(self.weight[1].weight)
        nn.init.zeros_(self.weight[1].bias)

    def forward(self, x):
        x = self.backbone.forward_features(x)
        whole, cells = x[:, 0], x[:, 1:]
        share = self.attention(cells).float().softmax(1)
        parts = torch.einsum("bnk,bnd->bkd", share, cells.float())
        vector = self.vector(torch.cat([whole.float(), parts.flatten(1)], 1)).float()
        weight = torch.sigmoid(self.weight(whole).float()[:, 0]) + 0.02
        return functional.normalize(vector, dim=1), weight


class BoxNetwork(nn.Module):
    """The displacement of the four edges of a box, as a share of the window, and the score of each
    position."""

    BACKBONE = "vit_base_patch14_dinov2"

    def __init__(self):
        super().__init__()
        self.backbone = _backbone(self.BACKBONE, WINDOW)
        self.edges = nn.Parameter(torch.randn(4, 768) * 0.02)
        self.attention = nn.MultiheadAttention(768, 12, batch_first=True)
        self.norm = nn.LayerNorm(768)
        self.position = nn.Sequential(nn.Linear(768, 512), nn.GELU(), nn.Linear(512, STEPS))
        self.register_buffer("steps", torch.linspace(-REACH, REACH, STEPS))

    def forward(self, x):
        x = self.backbone.forward_features(x)
        edges = self.edges[None].expand(len(x), -1, -1)
        read, _ = self.attention(edges, x, x, need_weights=False)
        score = self.position(self.norm(read + edges)).float()
        return (score.softmax(-1) * self.steps).sum(-1), score


class PlayerNetwork(nn.Module):
    """Positive for a player, negative for somebody who does not play."""

    BACKBONE = "vit_small_patch14_dinov2"

    def __init__(self):
        super().__init__()
        self.backbone = _backbone(self.BACKBONE, PLAYER)
        self.player = nn.Linear(768, 1)

    def forward(self, x):
        x = self.backbone.forward_features(x)
        return self.player(torch.cat([x[:, 0], x[:, 1:].mean(1)], 1).float())[:, 0]


NETWORKS = {"portraits": PortraitNetwork, "boxes": BoxNetwork, "players": PlayerNetwork}


def load(name, path, device="cuda"):
    """name: portraits, boxes or players."""
    network = NETWORKS[name]()
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return network.float().to(device).eval()


def device_of(network):
    return next(network.parameters()).device


def as_input(crops, device):
    x = torch.from_numpy(np.ascontiguousarray(crops)).to(device, non_blocking=True)
    mean, std = (torch.tensor(v, device=x.device) for v in (MEAN, STD))
    return ((x.float() / 255 - mean) / std).permute(0, 3, 1, 2)


def half_precision(device):
    if torch.device(device).type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def _warp(image, matrix, size, small):
    import cv2

    height, width = size
    flags = cv2.INTER_AREA if small else cv2.INTER_LINEAR
    return cv2.warpAffine(image, matrix, (width, height), flags=flags, borderValue=GRAY)


def _centered(image, box, scale, size, small):
    """The box in the middle of the crop, at a given scale."""
    height, width = size
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    matrix = np.array([[scale, 0, width / 2 - scale * x], [0, scale, height / 2 - scale * y]])
    return _warp(image, matrix, size, small)


def portrait_crop(image, box, zoom=1.0):
    """The whole player, with its proportions kept."""
    width, height = box[2] - box[0], box[3] - box[1]
    scale = PORTRAIT[0] / (max(height, 1.6 * width) * 1.06) * zoom
    return _centered(image, box, scale, PORTRAIT, scale <= 0.6)


def player_crop(image, box):
    """The player and what is around."""
    width, height = box[2] - box[0], box[3] - box[1]
    scale = PLAYER[0] / (max(height, width * 1.2) * 1.48)
    return _centered(image, box, scale, PLAYER, scale < 0.7)


def window(box):
    """x, y, width and height of the window that the box network reads."""
    center, (width, height) = (box[:2] + box[2:]) / 2, box[2:] - box[:2]
    height = max(height, width * WINDOW[0] / WINDOW[1] * 0.75)
    width = max(width, 0.45 * height)
    size = np.array([width, height]) * (1 + 2 * MARGIN)
    return np.r_[center - size / 2, size]


def window_crop(image, place):
    """place: of `window`."""
    height, width = WINDOW
    x, y, across, down = place
    sx, sy = width / across, height / down
    matrix = np.array([[sx, 0, -sx * x + sx / 2 - 0.5], [0, sy, -sy * y + sy / 2 - 0.5]])
    return _warp(image, matrix, WINDOW, min(sx, sy) < 0.7)
