"""Compare the portraits of a video, relative to the persons who are present.

Two portraits of a person rarely look the same: the light changes, a cap comes off, the camera
moves. What matters is whether a portrait resembles another one more than the portraits taken
around the same time do. The similarity of a portrait to another one is therefore divided by its
average similarity to the portraits taken around the time of that other one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAME_TIME = 250.0  # frames, width of the Gaussian window
WHOLE_VIDEO = 2.0  # weight of the average over the whole video in that average


@dataclass
class Portraits:
    """The portraits of one kind in a video.

    piece: position of the piece in `Pieces.long`. frame: when it was taken. weight: how much it
    shows. distance: (portraits, portraits). sharpness: the similarity is exp(-sharpness x
    distance). power: exponent of the amount of portraits compared with, see `offers`.
    """

    piece: np.ndarray
    frame: np.ndarray
    weight: np.ndarray
    distance: np.ndarray
    sharpness: float
    power: float


def offers(portraits: Portraits, pieces: int, same_time=SAME_TIME, whole_video=WHOLE_VIDEO):
    """What each piece offers to each portrait, and how much each piece shows.

    Returns the order in which the portraits are read, the offers (pieces, portraits), about 1
    per unit of weight for a piece that resembles the portrait as much as anybody does, and the
    amounts (pieces).
    """
    order = np.argsort(portraits.piece, kind="stable")
    order = order[portraits.piece[order] < pieces]
    piece = portraits.piece[order]
    time = portraits.frame[order].astype(float)
    weight = portraits.weight[order].astype("f8")
    distance = portraits.distance[order][:, order].astype("f8")
    others = piece[:, None] != piece[None]
    similarity = np.where(others, np.exp(-portraits.sharpness * distance) * weight[None], 0.0)
    amount = np.bincount(piece, weight, minlength=pieces)
    rest = np.maximum(amount.sum() - amount[piece], 1e-9)
    average = similarity.sum(1) / rest
    near = np.exp(-0.5 * ((time[:, None] - time[None]) / same_time) ** 2)
    present = (similarity @ near.T + whole_video * average[:, None]) / (
        (others * weight[None]) @ near.T + whole_video
    )
    relative = similarity / np.maximum(present, 1e-300) * rest[:, None] ** (portraits.power - 1)
    out = np.zeros((pieces, len(piece)))
    np.add.at(out, piece, relative.T)
    return order, out, amount
