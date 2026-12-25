"""Finish the tracks of a video once boxes and identities are decided.

The gaps are filled under the motion of the camera, then the edges are smoothed along each
identity. The two steps read the tracks and the camera motion.
"""

import numpy as np

from holdtrack.steps.camera_motion import fill_gaps
from holdtrack.steps.smoothing import smooth_edges


def finish(frames, identities, boxes, fps, motion, max_gap=1.5, window=0.2):
    """Return the frames, identities and boxes (x1, y1, x2, y2) of the finished tracks.

    motion: {frame: 3x3 matrix from the first frame}, see `camera_motion`. max_gap and window
    are in seconds; a window of 0 skips the smoothing.
    """
    frames = np.asarray(frames).astype(np.int64)
    identities = np.asarray(identities).astype(np.int64)
    boxes = np.asarray(boxes, float)
    if len(set(zip(frames.tolist(), identities.tolist()))) != len(frames):
        raise ValueError("an identity has two boxes in one frame")
    missing = [int(frame) for frame in np.unique(frames) if int(frame) not in motion]
    if missing:
        raise ValueError(f"no camera motion for frame {missing[0]}")
    filled = fill_gaps(frames, identities, boxes, int(round(max_gap * fps)), motion)
    frames, identities, boxes = (
        np.concatenate(parts) for parts in zip((frames, identities, boxes), filled)
    )
    if window > 0:
        smoothed = smooth_edges(frames, identities, boxes, fps, window=window)
        usable = (
            (smoothed[:, 2] > smoothed[:, 0] + 1)
            & (smoothed[:, 3] > smoothed[:, 1] + 1)
            & np.isfinite(smoothed).all(1)
        )
        boxes = np.where(usable[:, None], smoothed, boxes)
    order = np.lexsort((identities, frames))
    return frames[order], identities[order], boxes[order]


def mot_lines(frames, identities, boxes):
    """Format finished tracks as MOT rows: frame, identity, x, y, width, height, 1, -1, -1, -1."""
    return [
        f"{frame:d},{identity:d},{box[0]:.2f},{box[1]:.2f},"
        f"{box[2] - box[0]:.2f},{box[3] - box[1]:.2f},1,-1,-1,-1"
        for frame, identity, box in zip(frames.tolist(), identities.tolist(), boxes.tolist())
    ]
