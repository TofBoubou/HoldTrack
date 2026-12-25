"""The box decision: average the four views of the detector with the reading of the box network.

The boxes do not change the identities, which are decided on those of the detector.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .video import Clip, Detections, rows_by_frame

FRAMES = 12  # images read at once
TOGETHER = 48  # windows read at once


def refine(clip: Clip, detections: Detections, network):
    """The box that the network finds around each detection. It reads each window and its mirror
    image."""
    import torch

    from .networks import BORDER, as_input, device_of, half_precision, window, window_crop

    rows, out = rows_by_frame(detections.frames), detections.boxes.copy()
    edges, device = np.array([BORDER, BORDER, 1 - BORDER, 1 - BORDER]), device_of(network)
    frames = sorted(rows)
    with ThreadPoolExecutor(4) as pool, torch.inference_mode(), half_precision(device):
        for first in range(0, len(frames), FRAMES):
            some = frames[first : first + FRAMES]
            images = list(pool.map(lambda frame: clip.read(frame)[..., ::-1], some))
            wanted = [(image, k) for image, frame in zip(images, some) for k in rows[frame]]
            for start in range(0, len(wanted), TOGETHER):
                part = wanted[start : start + TOGETHER]
                own = np.array([k for _, k in part])
                places = np.array([window(detections.boxes[k]) for k in own])
                crops = list(pool.map(lambda a: window_crop(a[0][0], a[1]), zip(part, places)))
                x = as_input(np.stack(crops), device)
                there = network(x)[0].float().cpu().numpy()
                back = network(x.flip(3))[0].float().cpu().numpy()
                moved = (there + back[:, [2, 1, 0, 3]] * [-1, 1, -1, 1]) / 2
                size = np.tile(places[:, 2:], 2)
                out[own] = np.tile(places[:, :2], 2) + (moved + edges) * size
    return out


def average(views, refined):
    """views: of `detector.average_views`. refined: of `refine`."""
    return ((np.asarray(refined, "f4") + np.asarray(views, "f4")) / 2).astype(float)
