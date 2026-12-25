"""The motion of the camera, read on the background.

For each pair of consecutive frames, a homography, a similarity and the shift that most players
share are estimated, and the motion of the previous pair is tried again. The one that lays the two
backgrounds best on each other is kept. The players and the graphics of the broadcast, whose edges
never move, are left out. Images are read at half resolution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .video import STRONG, WEAK, Clip, Detections, rows_by_frame

SAMPLES = 30  # images on which the graphics are found
CORNERS = 700
FOLLOWED = 12  # fewest corners for a motion
SAME_SHIFT = 5.0  # pixels
FAST = 4.0  # pixels: from here, the corners are also searched from the shift of the players
LEAST_COMMON = 0.15  # share of the image that two backgrounds must have in common
FITTED = 0.01  # advantage of a motion fitted on corners


def graphics(clip: Clip):
    """1 on the graphics of the broadcast, 0 elsewhere."""
    import cv2

    frames = range(1, clip.last + 1, max(1, clip.last // SAMPLES))
    images = [clip.read(f, cv2.IMREAD_REDUCED_GRAYSCALE_2).astype("f4") for f in frames]
    gradients = [(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)) for x in images]
    fixed = np.hypot(*(np.mean([g[axis] for g in gradients], 0) for axis in (0, 1)))
    usual = np.mean([np.hypot(*g) for g in gradients], 0)
    mask = ((fixed > 0.75 * usual) & (usual > 25)).astype("u1")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((21, 21)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5)))
    mask = cv2.dilate(mask, np.ones((13, 13)))
    return mask if mask.mean() < 0.4 else np.zeros_like(mask)


@dataclass
class _View:
    """gray: the image with its contrast equalized. background: 255 on the background. detail: the
    image without its slow variations. players: boxes of the strong detections."""

    gray: np.ndarray
    background: np.ndarray
    detail: np.ndarray
    players: np.ndarray


def shared_shift(before, after):
    """The shift that most players share from an image to the next one, None if there is none."""
    if len(before) < 4 or len(after) < 4:
        return None
    centers = [(boxes[:, :2] + boxes[:, 2:]) / 2 for boxes in (before, after)]
    shifts = (centers[1][:, None] - centers[0][None]).reshape(-1, 2)
    apart = np.hypot(*(shifts[:, None] - shifts[None]).transpose(2, 0, 1))
    votes = (apart < SAME_SHIFT).sum(1)
    best = votes.argmax()
    if votes[best] < max(4, 0.5 * min(len(before), len(after))):
        return None
    return shifts[np.hypot(*(shifts - shifts[best]).T) < SAME_SHIFT].mean(0)


def agreement(before: _View, after: _View, matrix):
    """Correlation of the details of two backgrounds, the first one carried by the matrix."""
    import cv2

    size = after.gray.shape[1], after.gray.shape[0]
    moved = cv2.warpPerspective(before.detail, matrix, size, flags=cv2.INTER_LINEAR)
    seen = cv2.warpPerspective(before.background, matrix, size, flags=cv2.INTER_NEAREST)
    common = (seen & after.background) > 0
    if common.sum() < LEAST_COMMON * common.size:
        return -1.0
    u, v = moved[common], after.detail[common]
    return float((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-6))


def _follow(before: _View, after: _View, corners, shift):
    """The corners found in both images, there and back. shift: where the search starts."""
    import cv2

    options = dict(winSize=(21, 21), maxLevel=4)
    start = back = None
    if shift is not None:
        options = dict(winSize=(21, 21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        start, back = (corners + shift.astype("f4")).astype("f4"), corners.copy()
    there, found, _ = cv2.calcOpticalFlowPyrLK(before.gray, after.gray, corners, start, **options)
    again, kept, _ = cv2.calcOpticalFlowPyrLK(after.gray, before.gray, there, back, **options)
    good = (found[:, 0] > 0) & (kept[:, 0] > 0) & (np.abs(again - corners).max((1, 2)) < 0.7)
    return corners[good], there[good]


def _candidates(before: _View, after: _View, previous):
    """The motions tried, each with whether it was fitted on corners."""
    import cv2

    shift = shared_shift(before.players, after.players)
    out = []
    if shift is not None:
        out.append((np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1.0]]), False))
    out.append((previous, False))
    corners = cv2.goodFeaturesToTrack(before.gray, CORNERS, 0.003, 6, mask=before.background)
    if corners is None or len(corners) < FOLLOWED:
        return out
    fast = shift is not None and np.hypot(*shift) >= FAST
    for start in (None, shift) if fast else (None,):
        source, target = _follow(before, after, corners, start)
        if len(source) < FOLLOWED:
            continue
        matrix, inside = cv2.findHomography(
            source, target, cv2.USAC_MAGSAC, 1.0, maxIters=2000, confidence=0.999
        )
        if matrix is not None and inside.sum() >= FOLLOWED:
            out.append((matrix, True))
        matrix, inside = cv2.estimateAffinePartial2D(source, target, ransacReprojThreshold=1.5)
        if matrix is not None and inside.sum() >= 8:
            out.append((np.vstack([matrix, [0, 0, 1]]), True))
    return out


def follow_camera(clip: Clip, detections: Detections):
    """(frames, 3, 3): the homography that carries the background of the first frame to each
    frame."""
    import cv2

    found = detections.above(WEAK)
    rows, strong = rows_by_frame(found.frames), found.scores >= STRONG
    fixed, equalize = graphics(clip), cv2.createCLAHE(4.0, (8, 8))

    def view(frame):
        gray = equalize.apply(clip.read(frame, cv2.IMREAD_REDUCED_GRAYSCALE_2))
        own = rows.get(frame, np.zeros(0, int))
        background = np.where(fixed > 0, 0, 255).astype("u1")
        for x1, y1, x2, y2 in found.boxes[own] / 2:
            top, left = max(0, int(y1 - 3)), max(0, int(x1 - 3))
            background[top : int(y2 + 4), left : int(x2 + 4)] = 0
        smooth = cv2.GaussianBlur(gray.astype("f4"), (0, 0), 1.2)
        detail = smooth - cv2.GaussianBlur(smooth, (0, 0), 6)
        return _View(gray, background, detail, found.boxes[own[strong[own]]] / 2)

    scale = np.diag([2.0, 2.0, 1.0])
    out, step, before = [np.eye(3)], np.eye(3), view(1)
    for frame in range(2, clip.last + 1):
        after = view(frame)
        tried = _candidates(before, after, step)
        score = [agreement(before, after, matrix) + FITTED * fitted for matrix, fitted in tried]
        step = tried[int(np.argmax(score))][0]
        total = scale @ step @ np.linalg.inv(scale) @ out[-1]
        out.append(total / total[2, 2])
        before = after
    return np.stack(out)
