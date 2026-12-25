"""What each box would bring to the score, and the boxes that are added or removed.

Trees predict the value of a candidate, and of each box already in the tracks, from what the
detectors and SAM 3 see there. The value follows HOTA, an average over 19 overlap thresholds: a box
that passes a share z of them is worth z - 0.67 (1 - z), a box on nobody -0.67.
"""

from __future__ import annotations

import numpy as np

from .candidates import INTERPOLATED, MASK, SOURCES, TRACK, Candidates
from .motion import between
from .scene import READINGS, Scene, area, covered, inside, iou

COST = 0.67
THRESHOLDS = np.arange(1, 20) / 20
SAME_PLACE = 0.7  # IoU of two added boxes that show one person

FEATURES = (
    *SOURCES,
    "seconds since the last box",
    "seconds to the next box",
    "length of the absence",
    "between two boxes",
    "before the first box",
    "after the last box",
    "length of the identity",
    "strength of the identity",
    "share of the identity detected",
    "length of the path",
    "detections met",
    "strength met",
    "seconds since the start of the path",
    "seconds without a detection",
    "share of the path detected",
    "overlap with the interpolated box",
    *(f"score of {name}" for name in READINGS),
    "strength",
    "overlap with the detection",
    "free detection",
    "readings",
    "rank of the strength",
    "overlap with a track",
    "share inside a track",
    "covered",
    "covered by persons in front",
    "tracks around",
    "height to that of the identity",
    "shape to that of the identity",
    "height to that expected at the feet",
    "feet",
    "edge",
    "share out of the image",
    "masks of the identity",
    "overlap with these masks",
    "share of these masks inside",
    "size of these masks",
    "free masks",
    "masks of the identity on another track",
    "seconds since these masks were on the identity",
    "seconds until they are again",
    "persons",
    "stronger free detections",
    "other sources at the same place",
    "identities on the detection",
    "strength over 0.3 s",
    "strength over 1 s",
    "share detected over 0.3 s",
    "share detected over 1 s",
    "speed of the identity",
    "camera speed",
    "height",
    "strength to that of the video",
    "seconds since the start of the video",
    "seconds to the end of the video",
    "strength of the weaker detector",
    "overlap with a candidate of another identity",
)
AT = {name: i for i, name in enumerate(FEATURES)}
FAR = 10  # seconds after which an object of SAM 3 says nothing about an identity


def value_of(overlap, cost=COST):
    """The value learned: overlap with the person that the box should be on, 0 if there is none,
    -1 for a box on an object that the benchmark does not score, which is worth 0."""
    passed = (overlap[:, None] >= THRESHOLDS - 1e-9).mean(1)
    return np.where(overlap < 0, 0.0, passed - (1 - passed) * cost)


class _Table:
    """The features, filled by group under their names."""

    def __init__(self, scene: Scene, found: Candidates):
        self.scene, self.found, self.fps = scene, found, scene.clip.fps
        self.x = np.full((len(found.frames), len(FEATURES)), np.nan, "f4")
        self.strength = np.zeros(len(found.frames))
        self.identity()
        self.box()
        for frame in range(scene.clip.first, scene.clip.last + 1):
            rows = np.flatnonzero(found.frames == frame)
            if len(rows):
                self.detections(frame, rows)
                self.neighbors(frame, rows)
                self.masks(frame, rows)
                self.candidates(rows)
        self.time()

    def identity(self):
        """The life of each identity, and how the box compares with its other boxes."""
        scene, found, x, fps = self.scene, self.found, self.x, self.fps
        for source in range(len(SOURCES)):
            x[:, source] = found.source == source
        names = "length of the path", "detections met", "seconds since the start of the path"
        for name, column in zip((*names, "seconds without a detection"), (0, 1, 3, 4)):
            x[:, AT[name]] = found.followed[:, column] / fps
        x[:, AT["strength met"]] = found.followed[:, 2]
        x[:, AT["share of the path detected"]] = found.followed[:, 5]
        for one, rows in scene.rows_of.items():
            own = np.flatnonzero(found.identity == one)
            if not len(own):
                continue
            frames, box, detection = scene.frames[rows], scene.boxes[rows], scene.detection[rows]
            tall, wide = box[:, 3] - box[:, 1], box[:, 2] - box[:, 0]
            time, track = found.frames[own], found.source[own] == TRACK
            at = np.searchsorted(frames, time)
            since = np.where(at > 0, time - frames[np.maximum(at - 1, 0)], np.nan)
            at = np.where(track, at + 1, at)
            until = np.where(
                at < len(frames), frames[np.minimum(at, len(frames) - 1)] - time, np.nan
            )
            seen, speed = detection >= 0, 0.0
            if len(rows) > 1:
                feet = np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]]
                step = np.hypot(*np.diff(feet, axis=0).T) / np.maximum(1, np.diff(frames))
                speed = np.median(step / np.maximum(tall[1:], 1)) * fps
            for name, value in {
                "seconds since the last box": since / fps,
                "seconds to the next box": until / fps,
                "length of the absence": (since + until) / fps,
                "between two boxes": np.isfinite(since) & np.isfinite(until),
                "before the first box": ~np.isfinite(since),
                "after the last box": ~np.isfinite(until),
                "length of the identity": len(rows) / fps,
                "strength of the identity": scene.strength[detection[seen]].mean()
                if seen.any()
                else 0,
                "share of the identity detected": seen.mean(),
                "speed of the identity": speed,
            }.items():
                x[own, AT[name]] = value
            for row in own:
                at = np.searchsorted(frames, found.frames[row])
                near = slice(max(0, at - 10), at + 10)
                usual, shape = np.median(tall[near]), np.median(wide[near])
                height = found.boxes[row, 3] - found.boxes[row, 1]
                width = found.boxes[row, 2] - found.boxes[row, 0]
                x[row, AT["height to that of the identity"]] = np.log(max(height, 1) / usual)
                x[row, AT["shape to that of the identity"]] = np.log(
                    max(width, 1) / max(height, 1) * usual / shape
                )

    def box(self):
        scene, clip, box, x = self.scene, self.scene.clip, self.found.boxes, self.x
        self.height = np.maximum(box[:, 3] - box[:, 1], 1)
        self.width = np.maximum(box[:, 2] - box[:, 0], 1)
        slope, offset = scene.height_line
        expected = np.maximum(5, slope * box[:, 3] + offset)
        shown = np.c_[
            box[:, 0].clip(0, clip.width),
            box[:, 1].clip(0, clip.height),
            box[:, 2].clip(0, clip.width),
            box[:, 3].clip(0, clip.height),
        ]
        for name, value in {
            "height to that expected at the feet": np.log(self.height / expected),
            "feet": box[:, 3] / clip.height,
            "edge": np.min(np.c_[box[:, 0], clip.width - box[:, 2]], 1) / self.width,
            "share out of the image": 1 - area(shown) / area(box),
            "height": self.height / clip.height,
            "seconds since the start of the video": (self.found.frames - clip.first) / self.fps,
            "seconds to the end of the video": (clip.last - self.found.frames) / self.fps,
        }.items():
            x[:, AT[name]] = value
        found = scene.strength[scene.detection[scene.detection >= 0]]
        self.usual, self.ranks = np.median(found), np.sort(found)
        self.moved = np.zeros(clip.last + 1)
        middle = np.array([clip.width / 2, clip.height / 2, 1.0])
        for frame in range(2, clip.last + 1):
            if frame in clip.motion and frame - 1 in clip.motion:
                step = (between(clip.motion, frame - 1, frame) @ middle)[:2] - middle[:2]
                self.moved[frame] = np.hypot(*step)

    def detections(self, frame, rows):
        """What the detectors see at the box."""
        scene, found, x = self.scene, self.found, self.x
        here, first = scene.seen_at(frame), AT[f"score of {READINGS[0]}"]
        x[rows, AT["camera speed"]] = self.moved[frame]
        if here.stop == here.start:
            x[rows, first : AT["overlap with the detection"] + 1] = 0
            return
        overlap = iou(found.boxes[rows], scene.seen.boxes[here])
        strength = scene.strength[here]
        value = np.where(overlap >= 0.45, overlap * (0.2 + strength[None]), 0)
        best = value.argmax(1)
        seen = value[np.arange(len(rows)), best] > 0
        own = found.detection[rows]
        best, seen = np.where(own >= 0, own - here.start, best), seen | (own >= 0)
        scores, free = scene.seen.scores[here][best], scene.row_of_seen[here] < 0
        strength = np.where(seen, strength[best], 0)
        self.strength[rows] = strength
        for k in range(len(READINGS)):
            x[rows, first + k] = np.where(seen, scores[:, k], 0)
        stronger = scene.strength[here][free][None] > strength[:, None]
        weaker = np.minimum(scores[:, 3], scores[:, :3].max(1))
        for name, value in {
            "strength": strength,
            "overlap with the detection": np.where(seen, overlap[np.arange(len(rows)), best], 0),
            "free detection": np.where(seen, free[best], np.nan),
            "readings": np.where(seen, scene.seen.count[here][best], 0),
            "rank of the strength": np.searchsorted(self.ranks, strength) / max(1, len(self.ranks)),
            "stronger free detections": stronger.sum(1),
            "strength of the weaker detector": np.where(seen, weaker, 0),
        }.items():
            x[rows, AT[name]] = value

    def neighbors(self, frame, rows):
        """The boxes of the tracks around the box."""
        scene, found, x = self.scene, self.found, self.x
        here = scene.rows(frame)
        others, count = scene.boxes[here], here.stop - here.start
        x[rows, AT["persons"]] = count
        names = "overlap with a track", "share inside a track", "tracks around"
        names = [AT[name] for name in (*names, "covered", "covered by persons in front")]
        if not count:
            x[np.ix_(rows, names)] = 0
            return
        overlap, share = iou(found.boxes[rows], others), inside(found.boxes[rows], others)
        own = np.where(found.row[rows] >= 0, found.row[rows] - here.start, -1)
        same = np.flatnonzero(own >= 0)
        overlap[same, own[same]] = share[same, own[same]] = 0
        x[rows, names[0]], x[rows, names[1]] = overlap.max(1), share.max(1)
        x[rows, names[2]] = (overlap > 0.05).sum(1)
        for k, row in enumerate(rows):
            rest = others if own[k] < 0 else np.delete(others, own[k], 0)
            any_, front = covered(found.boxes[row : row + 1], rest)
            x[row, names[3]], x[row, names[4]] = any_[0], front[0]

    def masks(self, frame, rows):
        """The objects of SAM 3 that followed the identity, and the free ones at the box."""
        scene, found, x, masks = self.scene, self.found, self.x, self.scene.masks
        here = scene.masks_at(frame)
        if here.stop == here.start:
            return
        boxes, of_pass, free = masks.boxes[here], masks.of_pass[here], masks.row[here] < 0
        before, since = masks.before[here], masks.since[here]
        after, until = masks.after[here], masks.until[here]
        overlap = iou(found.boxes[rows], boxes)
        share = inside(boxes, found.boxes[rows]).T
        for k, row in enumerate(rows):
            one, track = found.identity[row], found.source[row] == TRACK
            own = (before == one) & (since <= FAR * self.fps)
            own |= (after == one) & (until <= FAR * self.fps)
            on = np.flatnonzero(own & (free | track))
            x[row, AT["masks of the identity"]] = len(set(of_pass[on].tolist()))
            elsewhere = 0 if track else len(set(of_pass[own & ~free].tolist()))
            x[row, AT["masks of the identity on another track"]] = elsewhere
            around = free & (overlap[k] >= 0.3) & (share[k] >= 0.6)
            x[row, AT["free masks"]] = len(set(of_pass[around].tolist()))
            if not len(on):
                continue
            size = (area(boxes[on]) / self.height[row] / self.width[row]).mean()
            last = np.where(before[on] == one, since[on], 999).min()
            following = np.where(after[on] == one, until[on], 999).min()
            for name, value in {
                "overlap with these masks": overlap[k, on].mean(),
                "share of these masks inside": share[k, on].mean(),
                "size of these masks": np.log(size + 1e-3),
                "seconds since these masks were on the identity": last / self.fps,
                "seconds until they are again": following / self.fps,
            }.items():
                x[row, AT[name]] = value

    def candidates(self, rows):
        """The other boxes proposed in the frame."""
        found, x = self.found, self.x
        overlap = iou(found.boxes[rows], found.boxes[rows])
        identity, source, detection = (
            found.identity[rows],
            found.source[rows],
            found.detection[rows],
        )
        same = identity[:, None] == identity[None]
        agree = (overlap >= 0.6) & same & (source[:, None] != source[None])
        x[rows, AT["other sources at the same place"]] = agree.sum(1)
        on = (detection[:, None] == detection[None]) & (source != TRACK)[None]
        shared = [len(set(identity[k].tolist())) for k in on]
        x[rows, AT["identities on the detection"]] = np.where(detection >= 0, shared, 0)
        others = np.where(same, 0, overlap * (source != TRACK)[None]).max(1)
        x[rows, AT["overlap with a candidate of another identity"]] = others
        for k in np.flatnonzero(source == INTERPOLATED):
            own = np.flatnonzero(identity == identity[k])
            x[rows[own], AT["overlap with the interpolated box"]] = overlap[own, k]

    def time(self):
        """The strength of the detections along the identity."""
        found, x = self.found, self.x
        x[:, AT["strength to that of the video"]] = self.strength - self.usual
        order = np.lexsort((found.frames, found.identity))
        identity = found.identity[order]
        bounds = np.flatnonzero(np.r_[True, identity[1:] != identity[:-1], True])
        for first, last in zip(bounds[:-1], bounds[1:]):
            rows = order[first:last]
            frames, at = np.unique(found.frames[rows], return_inverse=True)
            strength = np.zeros(len(frames))
            np.maximum.at(strength, at, self.strength[rows])
            total = np.r_[0, np.cumsum(strength)], np.r_[0, np.cumsum(strength >= 0.2)]
            for side, name in ((0.3, "0.3 s"), (1.0, "1 s")):
                side = max(1, int(round(side * self.fps)))
                low = np.searchsorted(frames, frames - side)
                high = np.searchsorted(frames, frames + side + 1)
                for sums, what in zip(total, ("strength", "share detected")):
                    mean = (sums[high] - sums[low]) / (2 * side + 1)
                    x[rows, AT[f"{what} over {name}"]] = mean[at]


def describe(scene: Scene, found: Candidates):
    """One row of `FEATURES` per box."""
    return _Table(scene, found).x


def best_values(found: Candidates, value):
    """The value of the best candidate of each absent identity: {(frame, identity): value}."""
    out = {}
    for row in np.flatnonzero(found.source <= MASK).tolist():
        place = int(found.frames[row]), int(found.identity[row])
        out[place] = max(out.get(place, -np.inf), value[row])
    return out


def choose(found: Candidates, value, least):
    """The boxes added: the best of each absent identity, and at one place the best identity."""
    rows = np.flatnonzero((found.source <= MASK) & (value > least))
    rows = rows[np.argsort(-value[rows], kind="stable")]
    done, placed, out = set(), {}, []
    for row in rows.tolist():
        frame, one = int(found.frames[row]), int(found.identity[row])
        if (frame, one) in done:
            continue
        boxes = placed.setdefault(frame, [])
        if boxes and iou(found.boxes[row : row + 1], np.array(boxes)).max() >= SAME_PLACE:
            continue
        done.add((frame, one))
        boxes.append(found.boxes[row])
        out.append(row)
    return np.array(sorted(out), int)


def apply(found: Candidates, value, least, remove=None):
    """The tracks with the chosen boxes, without those whose value is `remove` or less."""
    kept = np.flatnonzero(found.source == TRACK)
    if remove is not None:
        kept = kept[value[kept] > remove]
    added = choose(found, value, least)
    rows = np.r_[kept, added]
    return found.frames[rows], found.identity[rows], found.boxes[rows], len(added)
