"""Boxes for the persons who have none in a frame.

An identity without a box is looked for in three places: the detections that no track uses, met
when the person is followed from the last box before the absence or from the first box after it;
the masks of the SAM 3 objects that followed this person; the box interpolated across the gap.
The free detections that remain are chained. These chains have no identity and are never added:
they only tell the trees that somebody may be there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .scene import Scene, carry, iou

SOURCES = ("followed", "coasting", "interpolated", "mask", "track", "unnamed")
FOLLOWED, COASTING, INTERPOLATED, MASK, TRACK, UNNAMED = range(len(SOURCES))
LONGEST = 10.0  # seconds that an absence is followed, interpolated or given a mask
BLIND = 1.0  # seconds without a detection before a person is lost
FIRST_CHAIN = 10**6 + 1  # identity given to the first chain of free detections


@dataclass
class Candidates:
    """One row per box, the rows of the tracks last. detection: of the scene, or -1. row: of the
    scene for a row of the tracks, or -1. followed: length of the path, detections met, their mean
    strength, frames since its start, frames without a detection, share of the path detected."""

    frames: np.ndarray
    identity: np.ndarray
    boxes: np.ndarray
    source: np.ndarray
    detection: np.ndarray
    row: np.ndarray
    followed: np.ndarray


def feet(box):
    return np.array([(box[0] + box[2]) / 2, box[3]])


def alike(overlap, height, expected):
    """A detection that can be the person expected there."""
    return (overlap >= 0.35) & (height > 0.65 * expected) & (height < 1.5 * expected)


def follow(scene: Scene, identity, step):
    """Follow a person beyond each absence, from free detection to free detection. step: 1 after
    the last box, -1 before the first. Yields the frame it starts from, and the path: frame, box,
    detection or -1, frames since a detection."""
    clip, motion, seen = scene.clip, scene.clip.motion, scene.seen
    rows = scene.rows_of[identity]
    frames, half = scene.frames[rows], int(0.5 * clip.fps)
    for i, start in enumerate(frames.tolist()):
        if 0 <= i + step < len(rows):
            stop = int(frames[i + step])
        else:
            stop = clip.last + 1 if step > 0 else clip.first - 1
        if abs(stop - start) <= 1:
            continue
        box, speed = scene.boxes[rows[i]].copy(), np.zeros(2)
        for j in range(i - step * half, i, step):
            if 0 <= j < len(rows) and 0 < abs(frames[j] - start) <= 0.7 * clip.fps:
                origin = carry(motion, int(frames[j]), start, scene.boxes[rows[j]])
                speed = (feet(box) - feet(origin)) / abs(frames[j] - start)
                break
        frame = last = start
        path = []
        while True:
            frame += step
            if frame == stop or abs(frame - start) > LONGEST * clip.fps or frame not in motion:
                break
            if not clip.first <= frame <= clip.last:
                break
            box = carry(motion, frame - step, frame, box)
            box = box + np.r_[speed, speed]
            width = box[2] - box[0]
            if box[2] < -0.2 * width or box[0] > clip.width + 0.2 * width or box[1] > clip.height:
                break
            here = scene.seen_at(frame)
            free = np.arange(here.start, here.stop)
            free, best = free[scene.row_of_seen[free] < 0], -1
            if len(free):
                overlap = iou(box[None], seen.boxes[free])[0]
                height = seen.boxes[free, 3] - seen.boxes[free, 1]
                possible = alike(overlap, height, box[3] - box[1])
                if possible.any():
                    value = overlap * (0.15 + scene.strength[free])
                    best = int(free[np.argmax(np.where(possible, value, -1))])
            if best >= 0:
                found = seen.boxes[best]
                away = (feet(found) - feet(box)) / max(1, abs(frame - last))
                speed = (0.9 * speed if abs(frame - last) > 1 else speed) + 0.25 * away
                trust = 0.5 + 0.4 * min(1, scene.strength[best] * 1.5)
                box = (1 - trust) * box + trust * found
                last = frame
                path.append((frame, found.copy(), best, 0))
            else:
                speed = speed * 0.97
                if abs(frame - last) > BLIND * clip.fps:
                    break
                path.append((frame, box.copy(), -1, abs(frame - last)))
        while path and path[-1][2] < 0:
            path.pop()
        if path:
            yield start, path


def chain(scene: Scene, taken, start=0.25, weak=0.08, pause=0.5, shortest=5):
    """Chains of the free detections that no person followed: lists of (frame, detection)."""
    clip, seen = scene.clip, scene.seen
    free = (scene.row_of_seen < 0) & (scene.closest < 0.6) & ~taken & (scene.strength >= weak)
    active, done = [], []
    for frame in range(clip.first, clip.last + 1):
        here = scene.seen_at(frame)
        here = np.arange(here.start, here.stop)
        here = here[free[here]]
        if frame > clip.first:
            for one in active:
                moved = carry(clip.motion, frame - 1, frame, one["box"])
                one["box"] = moved + np.r_[one["speed"], one["speed"]]
        used = set()
        if len(here) and active:
            boxes = np.array([one["box"] for one in active])
            overlap = iou(boxes, seen.boxes[here])
            height = (seen.boxes[here, 3] - seen.boxes[here, 1])[None]
            ratio = height / (boxes[:, 3] - boxes[:, 1])[:, None]
            value = np.where(alike(overlap, ratio, 1), overlap * (0.3 + scene.strength[here]), 0)
            for i, j in zip(*linear_sum_assignment(-value)):
                if value[i, j] > 0:
                    one, found = active[i], seen.boxes[here[j]]
                    away = feet(found) - feet(one["box"])
                    one["speed"] = one["speed"] + 0.25 * away / max(1, frame - one["last"])
                    one["box"] = 0.3 * one["box"] + 0.7 * found
                    one["last"] = frame
                    one["path"].append((frame, int(here[j])))
                    used.add(j)
        for j, k in enumerate(here.tolist()):
            if j not in used and scene.strength[k] >= start:
                box = seen.boxes[k].copy()
                active.append(dict(box=box, speed=np.zeros(2), last=frame, path=[(frame, k)]))
        done += [one for one in active if frame - one["last"] > pause * clip.fps]
        active = [one for one in active if frame - one["last"] <= pause * clip.fps]
    return [one["path"] for one in done + active if len(one["path"]) >= shortest]


def whole_body(mask, height, width, others):
    """The box of a partly hidden person: the edges that the mask shows, the size that the person
    had, extended to the side that another box covers."""
    left, top, right, bottom = mask

    def hidden(x1, y1, x2, y2):
        if not len(others):
            return 0.0
        both = (np.minimum(x2, others[:, 2]) - np.maximum(x1, others[:, 0])).clip(0)
        both = both * (np.minimum(y2, others[:, 3]) - np.maximum(y1, others[:, 1])).clip(0)
        return float(both.max() / max(1e-6, (x2 - x1) * (y2 - y1)))

    tall, wide = bottom - top, right - left
    if tall < 0.88 * height:
        above = hidden(left, top - 0.1 * height, right, top)
        if above > hidden(left, bottom, right, bottom + 0.1 * height) + 0.3:
            top = bottom - height
        else:
            bottom = top + height
    if wide < 0.8 * width:
        before = hidden(left - 0.25 * width, top, left, bottom)
        after = hidden(right, top, right + 0.25 * width, bottom)
        if before > after + 0.15:
            left = right - width
        elif after > before + 0.15:
            right = left + width
        else:
            middle = (left + right) / 2
            left, right = middle - width / 2, middle + width / 2
    return np.array([left, top, right, bottom])


def masks_of_absent(scene: Scene):
    """The box given by the free masks of the objects that followed an absent identity."""
    clip, masks = scene.clip, scene.masks
    for frame in range(clip.first, clip.last + 1):
        here = scene.masks_at(frame)
        here = np.arange(here.start, here.stop)
        rows, of = scene.rows(frame), {}
        present = set(scene.identity[rows].tolist())
        for k in here[masks.row[here] < 0].tolist():
            carried = (masks.before[k], masks.since[k]), (masks.after[k], masks.until[k])
            for one, away in carried:
                if one >= 0 and away <= LONGEST * clip.fps and int(one) not in present:
                    of.setdefault(int(one), []).append(k)
        for one, own in of.items():
            own = np.array(own)
            own = own[np.unique(masks.of_pass[own], return_index=True)[1]]
            near = scene.rows_of[one]
            at = np.searchsorted(scene.frames[near], frame)
            near = near[max(0, at - 12) : at + 12]
            near = near[np.argsort(np.abs(scene.frames[near] - frame), kind="stable")[:9]]
            size = scene.boxes[near]
            box = whole_body(
                np.median(masks.boxes[own], 0),
                np.median(size[:, 3] - size[:, 1]),
                np.median(size[:, 2] - size[:, 0]),
                scene.boxes[rows],
            )
            yield frame, one, box


def propose(scene: Scene) -> Candidates:
    clip, motion = scene.clip, scene.clip.motion
    found = {}  # (frame, identity) -> the boxes proposed there

    def add(frame, one, box, source, detection=-1, followed=(np.nan,) * 6):
        found.setdefault((int(frame), int(one)), []).append((box, source, detection, followed))

    for one, rows in scene.rows_of.items():
        for step in (1, -1):
            for start, path in follow(scene, one, step):
                met = [scene.strength[detection] for _, _, detection, _ in path if detection >= 0]
                strength, share = float(np.mean(met)), len(met) / len(path)
                for frame, box, detection, blind in path:
                    source = FOLLOWED if detection >= 0 else COASTING
                    away = abs(frame - start)
                    values = (len(path), len(met), strength, away, blind, share)
                    add(frame, one, box, source, detection, values)
        frames = scene.frames[rows]
        for i in np.flatnonzero(np.diff(frames) > 1):
            before, after = int(frames[i]), int(frames[i + 1])
            if after - before > LONGEST * clip.fps:
                continue
            for frame in range(before + 1, after):
                part = (frame - before) / (after - before)
                box = (1 - part) * carry(motion, before, frame, scene.boxes[rows[i]])
                box = box + part * carry(motion, after, frame, scene.boxes[rows[i + 1]])
                add(frame, one, box, INTERPOLATED)
    for frame, one, box in masks_of_absent(scene):
        add(frame, one, box, MASK)
    out = [(*place, *values, -1) for place, boxes in found.items() for values in boxes]

    taken = np.zeros(len(scene.seen.frames), bool)
    taken[[detection for _, _, _, _, detection, _, _ in out if detection >= 0]] = True
    for number, path in enumerate(chain(scene, taken)):
        strength = float(np.mean([scene.strength[k] for _, k in path]))
        length = path[-1][0] - path[0][0] + 1
        for since, (frame, k) in enumerate(path):
            values = (length, len(path), strength, since, 0, len(path) / length)
            box = scene.seen.boxes[k]
            out.append((frame, FIRST_CHAIN + number, box, UNNAMED, k, values, -1))
    for row in range(len(scene.frames)):
        place = int(scene.frames[row]), int(scene.identity[row]), scene.boxes[row]
        out.append((*place, TRACK, scene.detection[row], (np.nan,) * 6, row))
    frames, identity, boxes, source, detection, followed, row = zip(*out)
    return Candidates(
        np.array(frames),
        np.array(identity),
        np.array(boxes, float),
        np.array(source),
        np.array(detection),
        np.array(row),
        np.array(followed, float),
    )
