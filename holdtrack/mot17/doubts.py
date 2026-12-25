"""Where a track may change person.

A doubt is a run of frames in which an identity has no box, or a box that overlaps the box of
another identity. Its features compare what comes before and after it: the path, the size, the
appearance, the objects of SAM 3, and the person in contact.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..whole_video.video import most
from .motion import Camera, Looks, between, center, edge, height, velocity, zoom
from .scene import PASSES, Scene, carry, covered, iou

CONTACT = 0.4  # IoU with another identity
SHORTEST, APART = 0.15, 0.2  # seconds: of a doubt, and between two doubts
NO_CANDIDATE = -0.67  # value of a frame for which there is no candidate, see `values`

FEATURES = (
    "duration",
    "share without a box",
    "share in contact",
    "partners",
    "error of the motion before",
    "error if the person turned back",
    "distance",
    "distance per second",
    "change of size",
    "resemblance",
    "resemblance at the ends",
    "lead over the others",
    "rank",
    "lead of the names over an exchange",
    "error of the names less that of an exchange",
    "partner there after",
    "passes on one object",
    "passes on two objects",
    "passes that go to the partner",
    "silent passes",
    "mean value of the candidates",
    "best value of the candidates",
    "share of useful candidates",
    "strength of the detections",
    "camera speed",
    "camera zoom",
    "height",
    "fps",
    "seconds before",
    "seconds after",
    "edge before",
    "edge after",
    "covered",
    "largest overlap",
    "speed before",
    "speed after",
    "identities that start",
    "identities that end",
    "partner there before",
    "persons",
    "lead over the partner",
    "free masks",
    "seconds without a box",
    "usual camera speed",
)


@dataclass
class Doubts:
    """start, end: last frame before and first frame after."""

    identity: np.ndarray
    start: np.ndarray
    end: np.ndarray
    features: np.ndarray


def runs(uncertain, apart):
    """First and last position of each run, two runs closer than `apart` in one."""
    change = np.flatnonzero(np.diff(np.r_[0, uncertain.astype(int), 0]))
    out = []
    for first, last in zip(change[::2], change[1::2] - 1):
        if out and first - out[-1][1] - 1 < apart:
            out[-1][1] = last
        else:
            out.append([first, last])
    return out


def contacts(scene: Scene):
    """Largest IoU of each row with another row of its frame, and the identity of this one."""
    overlap, partner = np.zeros(len(scene.frames)), np.full(len(scene.frames), -1)
    for frame in range(scene.clip.first, scene.clip.last + 1):
        rows = scene.rows(frame)
        if rows.stop - rows.start < 2:
            continue
        value = iou(scene.boxes[rows], scene.boxes[rows])
        np.fill_diagonal(value, 0)
        overlap[rows] = value.max(1)
        partner[rows] = scene.identity[rows][value.argmax(1)]
    return overlap, partner


def find(scene: Scene, best_value: dict | None = None) -> Doubts:
    """best_value: (frame, identity) -> value of the best candidate, see `values`."""
    clip, fps, motion = scene.clip, scene.clip.fps, scene.clip.motion
    looks, camera, objects = Looks(scene), Camera(scene), scene.object_of_rows()
    overlap, partner = contacts(scene)
    best_value = best_value or {}
    lives = {
        k: (int(scene.frames[r[0]]), int(scene.frames[r[-1]])) for k, r in scene.rows_of.items()
    }
    out = []
    for one, rows in scene.rows_of.items():
        frames = scene.frames[rows]
        born, dead = lives[one]
        length = dead - born + 1
        if length < 3:
            continue
        empty, uncertain = np.ones(length, bool), np.ones(length, bool)
        empty[frames - born] = False
        uncertain[frames - born] = overlap[rows] >= CONTACT
        for first, last in runs(uncertain, APART * fps):
            if last - first + 1 < SHORTEST * fps or first == 0 or last == length - 1:
                continue
            i = np.searchsorted(frames, born + first - 1, "right") - 1
            j = np.searchsorted(frames, born + last + 1)
            side = int(0.7 * fps)
            before, after = rows[max(0, i - side) : i + 1], rows[j : j + side + 1]
            before = before[scene.frames[before] >= born + first - 1 - fps]
            after = after[scene.frames[after] <= born + last + 1 + fps]
            i, j = before[-1], after[0]
            start, end = int(scene.frames[i]), int(scene.frames[j])
            gap = end - start
            within = rows[(frames > start) & (frames < end)]
            partners = partner[within][overlap[within] >= CONTACT]
            rival = most(partners)
            x = dict.fromkeys(FEATURES, np.nan)
            x["duration"] = gap / fps
            x["share without a box"] = empty[first : last + 1].mean()
            x["seconds without a box"] = empty[first : last + 1].sum() / fps
            x["share in contact"] = len(partners) / (last - first + 1)
            x["largest overlap"] = overlap[within].max() if len(within) else 0
            x["partners"] = len(set(partners.tolist()))

            # the path and the size
            size, size_after = (np.median(height(scene.boxes[side])) for side in (before, after))
            speed, speed_after = velocity(scene, before), velocity(scene, after[::-1])
            matrix = between(motion, start, end)
            scale = zoom(matrix)
            carried = carry(motion, start, end, scene.boxes[i])
            moved = matrix[:2, :2] @ speed
            unit = (size * scale + size_after) / 2
            step = center(scene.boxes[j]) - center(carried)
            x["distance"] = np.hypot(*step) / unit
            x["distance per second"] = x["distance"] / (gap / fps)
            x["error of the motion before"] = np.hypot(*(step - moved * gap)) / unit
            back = speed_after * gap if len(after) >= 3 else 0
            x["error if the person turned back"] = np.hypot(*(step + back)) / unit
            x["change of size"] = abs(np.log(size_after / (size * scale)))
            x["speed before"] = np.hypot(*speed) * fps / size
            if len(after) >= 3:
                x["speed after"] = np.hypot(*speed_after) * fps / size_after

            # the appearance
            look = looks.between(one, start - 3 * fps, start)
            look_after = looks.between(one, end, end + 3 * fps)
            ends = (
                looks.between(one, start - 0.6 * fps, start),
                looks.between(one, end, end + 0.6 * fps),
            )
            if look is not None and look_after is not None:
                x["resemblance"] = same = look @ look_after
                here = np.unique(
                    scene.identity[scene.rows(end, min(clip.last, end + int(fps) - 1))]
                )
                others = [looks.between(q, end, end + 3 * fps) for q in here if q != one][:40]
                others = [q for q in others if q is not None]
                if others:
                    others = np.array(others) @ look
                    x["lead over the others"] = same - others.max()
                    x["rank"] = (others > same).mean()
            if ends[0] is not None and ends[1] is not None:
                x["resemblance at the ends"] = ends[0] @ ends[1]

            # the person in contact, and what an exchange of the two would give
            theirs = np.zeros(0, int)
            if rival >= 0:
                all_rows = scene.rows_of[rival]
                time = scene.frames[all_rows]
                theirs_before = all_rows[(time <= start) & (time > start - fps)]
                theirs = all_rows[(time >= end) & (time < end + fps)]
                x["partner there before"] = len(theirs_before) > 0
                x["partner there after"] = len(theirs) > 0
                other = looks.between(rival, start - 3 * fps, start)
                other_after = looks.between(rival, end, end + 3 * fps)
                if look is not None and look_after is not None and other is not None:
                    lead = look @ look_after - other @ look_after
                    x["lead over the partner"] = lead
                    if other_after is not None:
                        lead = lead + (other @ other_after - look @ other_after)
                    x["lead of the names over an exchange"] = lead
                if len(theirs_before) > 2 and len(theirs):
                    last_seen = int(scene.frames[theirs_before[-1]])
                    from_us = center(carried), moved, start
                    from_them = (
                        center(carry(motion, last_seen, end, scene.boxes[theirs_before[-1]])),
                        matrix[:2, :2] @ velocity(scene, theirs_before),
                        last_seen,
                    )

                    def error(origin, row):
                        place, speed, since = origin
                        time = int(scene.frames[row]) - since
                        return np.hypot(*(center(scene.boxes[row]) - place - speed * time)) / unit

                    x["error of the names less that of an exchange"] = (
                        error(from_us, theirs[0])
                        + error(from_them, j)
                        - error(from_us, j)
                        - error(from_them, theirs[0])
                    )

            # the objects of SAM 3
            agree = differ = leave = silent = 0
            for k in range(len(PASSES)):
                a = most(objects[before[-int(0.5 * fps) :], k])
                b = most(objects[after[: int(0.5 * fps)], k])
                if a < 0 or b < 0:
                    silent += 1
                    continue
                agree += a == b
                differ += a != b
                if a != b and len(theirs):
                    leave += (objects[theirs, k] == a).any()
            x["passes on one object"], x["passes on two objects"] = agree, differ
            x["passes that go to the partner"], x["silent passes"] = leave, silent

            # what is seen where the person should be
            missing = [frame for frame in range(start + 1, end) if empty[frame - born]]
            if missing:
                value = np.array([best_value.get((f, one), NO_CANDIDATE) for f in missing])
                x["mean value of the candidates"] = value.mean()
                x["best value of the candidates"] = value.max()
                x["share of useful candidates"] = (value > 0).mean()
            strength, hidden, free = [], [], 0
            for frame in missing[:: max(1, len(missing) // 12)]:
                part = (frame - start) / gap
                box = (1 - part) * carry(motion, start, frame, scene.boxes[i])
                box = (box + part * carry(motion, end, frame, scene.boxes[j]))[None]
                seen = scene.seen_at(frame)
                near = iou(box, scene.seen.boxes[seen])[0] >= 0.5
                strength.append(np.where(near, scene.strength[seen], 0).max(initial=0))
                hidden.append(covered(box, scene.boxes[scene.rows(frame)])[1][0])
                m, at = scene.masks, scene.masks_at(frame)
                own = (m.before[at] == one) | (m.after[at] == one)
                free += len(set(m.of_pass[at][own & (m.row[at] < 0)].tolist()))
            if strength:
                x["strength of the detections"] = np.mean(strength)
                x["covered"] = np.mean(hidden)
                x["free masks"] = free / len(strength)

            # the scene
            x["camera speed"] = (camera.path[end] - camera.path[start]) / (gap / fps)
            x["camera zoom"] = (camera.zoom_path[end] - camera.zoom_path[start]) / (gap / fps)
            x["usual camera speed"] = camera.usual
            x["height"], x["fps"] = size / clip.height, fps
            x["seconds before"], x["seconds after"] = (start - born) / fps, (dead - end) / fps
            x["edge before"] = edge(scene, scene.boxes[i], height(scene.boxes[i]))
            x["edge after"] = edge(scene, scene.boxes[j], height(scene.boxes[j]))
            here = scene.rows(start)
            x["persons"] = here.stop - here.start
            side = int(0.3 * fps)
            here = scene.rows(max(clip.first, end - side), min(clip.last + 1, end + side))
            here = set(scene.identity[here].tolist())
            x["identities that start"] = sum(start <= lives[q][0] <= end + 0.3 * fps for q in here)
            here = set(scene.identity[scene.rows(max(clip.first, start - side), end)].tolist())
            x["identities that end"] = sum(start - 0.3 * fps <= lives[q][1] <= end for q in here)
            out.append((one, start, end, [float(x[name]) for name in FEATURES]))
    identity, start, end, features = zip(*out) if out else ((), (), (), ())
    return Doubts(
        np.array(identity, int),
        np.array(start, int),
        np.array(end, int),
        np.array(features, float).reshape(-1, len(FEATURES)),
    )
