"""Compare two portraits, detail by detail.

Each cell of one portrait looks for the cells of the other that resemble it, and the difference
between the cell and what it finds is what counts. The search goes both ways. The mean of the
portraits taken around the same time is removed first, so that the light and the colors common to
everybody do not count. A small network, trained on annotated videos, decides where a cell looks
and which differences matter.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .cells import WIDTH, Cells
from .similarity import Portraits

CELLS = 320  # per portrait
SAME_TIME = 200.0  # frames


class PairNetwork(nn.Module):
    def __init__(self, width=WIDTH, size=96):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.key = nn.Linear(width + 2, size)
        self.value = nn.Linear(width, size)
        self.gain = nn.Sequential(nn.Linear(width + 2, 64), nn.GELU(), nn.Linear(64, 1))
        self.quality = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.temperature = nn.Parameter(torch.tensor(2.5))
        self.stretch = nn.Parameter(torch.ones(size) * 0.5)
        self.common = nn.Parameter(torch.tensor(2.0))
        self.sharpness = nn.Parameter(torch.tensor(1.0))
        self.power = nn.Parameter(torch.tensor(1.0))
        self.scale = nn.Parameter(torch.tensor(0.0))  # of the scores, used by the training only
        for last in (self.gain[2], self.quality[2]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def encode(self, cells, weight, position):
        """Keys, values and gains of the cells of each portrait."""
        x = self.norm(cells)
        placed = torch.cat((x, (position - 0.5) * 2), -1)
        gain = torch.sigmoid(self.gain(placed)[..., 0] + 1) * weight
        return F.normalize(self.key(placed), dim=-1), self.value(x), gain

    def weights(self, description):
        """How much each portrait shows. description: score of the view, cells / 500, contour."""
        return torch.sigmoid(self.quality(description)[..., 0]).float() + 1e-3

    def distance(self, first, second):
        """(batch, q, r) distances between two sets of portraits. Each set: keys, values and gains
        (batch, portraits, cells, ...), and which cells exist."""
        key_a, value_a, gain_a, there_a = first
        key_b, value_b, gain_b, there_b = second
        match = torch.einsum("bqtk,brsk->bqrts", key_a, key_b) * self.temperature.exp()
        to_b = torch.softmax(match.masked_fill(~there_b[:, None, :, None], -1e4), -1)
        to_a = torch.softmax(match.masked_fill(~there_a[:, :, None, :, None], -1e4), -2)

        def norm(x):
            return (x * x).sum(-1)

        found = torch.einsum("bqrts,brsv->bqrtv", to_b, value_b)
        inner = torch.einsum("bqtv,bqrtv->bqrt", value_a, found)
        gap = norm(value_a)[:, :, None] + norm(found) - 2 * inner
        one = (gap * gain_a[:, :, None]).sum(-1) / (gain_a.sum(-1)[:, :, None] + 1e-6)
        found = torch.einsum("bqrts,bqtv->bqrsv", to_a, value_a)
        inner = torch.einsum("brsv,bqrsv->bqrs", value_b, found)
        gap = norm(value_b)[:, None] + norm(found) - 2 * inner
        two = (gap * gain_b[:, None]).sum(-1) / (gain_b.sum(-1)[:, None] + 1e-6)
        return (one + two) / 2


def load_network(path, device="cuda"):
    network = PairNetwork()
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return network.to(device).eval()


@torch.no_grad()
def compare(network, cells: Cells, piece, frame, score, batch=48, block=20) -> Portraits:
    """All the portraits of one kind in a video against each other. piece, frame, score: one value
    per portrait."""
    device = next(network.parameters()).device
    n = len(cells)
    parts = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for first in range(0, n, batch):
            read = [cells.portrait(k, CELLS) for k in range(first, min(first + batch, n))]
            x, w, p = (torch.from_numpy(np.stack(part)).to(device) for part in zip(*read))
            key, value, gain = network.encode(x.float() / 42.0, w, p)
            parts.append(
                (
                    key.to(torch.bfloat16 if device.type == "cpu" else torch.half),
                    value.float(),
                    gain.float(),
                    w > 0,
                )
            )
        key, value, gain, there = (torch.cat(part) for part in zip(*parts))
        # The mean of the moment. The pieces count alike, whatever their number of portraits.
        _, index, count = np.unique(piece, return_inverse=True, return_counts=True)
        alike = torch.from_numpy((1 / np.sqrt(count[index])).astype("f4")).to(device)
        time = torch.from_numpy(np.asarray(frame, "f4")).to(device)
        near = torch.exp(-(time[:, None] - time[None]).abs() / SAME_TIME) * alike[None]
        total, mass = (value * gain[..., None]).sum(1), gain.sum(1)
        moment = (near @ total) / (near @ mass)[:, None]
        value = (value - torch.sigmoid(network.common) * moment[:, None]) * network.stretch
        value, gain = value.to(key.dtype), gain.to(key.dtype)
        out = np.zeros((n, n), "f4")
        for i in range(0, n, block):
            for j in range(i, n, block):
                a, b = slice(i, i + block), slice(j, j + block)
                sides = [
                    tuple(part[None, side] for part in (key, value, gain, there)) for side in (a, b)
                ]
                out[a, b] = network.distance(*sides)[0].float().cpu().numpy()
                out[b, a] = out[a, b].T
        description = np.c_[score, np.diff(cells.bounds) / 500.0, cells.contour].astype("f4")
        weight = network.weights(torch.from_numpy(description).to(device)).cpu().numpy()
    return Portraits(
        np.asarray(piece),
        np.asarray(frame),
        weight,
        out,
        sharpness=network.sharpness.exp().item(),
        power=torch.sigmoid(network.power).item(),
    )
