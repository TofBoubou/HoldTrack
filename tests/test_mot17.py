"""Check the stages over the whole video of MOT17 on synthetic tracks."""

import numpy as np

from holdtrack.mot17 import candidates, doubts, persons, pieces, training, values
from holdtrack.mot17.scene import PASSES, READINGS, Clip, Scene, merge

FPS, LAST = 20.0, 60


def walk(first, last, identity=1, x=100.0, step=2.0, y=200.0):
    """Frames, identities and boxes of a person who walks to the right."""
    frames = np.arange(first, last + 1)
    left = x + step * (frames - 1)
    boxes = np.c_[left, np.full(len(frames), y), left + 40, np.full(len(frames), y + 100)]
    return frames, np.full(len(frames), identity), boxes


def together(*parts):
    return tuple(np.concatenate(values) for values in zip(*parts))


def clip(tracks, seen, objects=None):
    """tracks: of the system. seen: what every detector sees. objects: of every tracker pass."""
    frames, _, boxes = seen
    readings = {name: (frames, boxes, np.full(len(frames), 0.8)) for name in READINGS}
    objects = objects or seen
    order = np.argsort(objects[0], kind="stable")
    looks = np.eye(8)[tracks[1] % 8]
    return Clip(
        *tracks,
        FPS,
        1,
        LAST,
        1920,
        1080,
        {frame: np.eye(3) for frame in range(1, LAST + 1)},
        {name: tuple(part[order] for part in objects) for name in PASSES},
        merge(readings, 1, LAST),
        (tracks[0], tracks[2], looks),
    )


def test_readings_of_one_person_are_merged():
    found = clip(walk(1, LAST), walk(1, LAST)).detections
    assert len(found.frames) == LAST and (found.count == len(READINGS)).all()
    assert np.allclose(found.strength, 0.8)


def test_a_missed_person_is_proposed_and_added():
    seen = together(walk(1, LAST), walk(1, LAST, identity=2, x=700.0))
    tracks = together(walk(1, 20), walk(41, LAST), walk(1, LAST, identity=2, x=700.0))
    scene = Scene(clip(tracks, seen))
    found = candidates.propose(scene)
    absent = found.source != candidates.TRACK
    assert set(found.frames[absent]) == set(range(21, 41))
    assert set(found.source[absent]) >= {candidates.FOLLOWED, candidates.INTERPOLATED}
    features = values.describe(scene, found)
    assert features.shape == (len(found.frames), len(values.FEATURES))
    value = np.where(found.source == candidates.FOLLOWED, 0.5, -0.5)
    value[found.source == candidates.TRACK] = 0.5
    frames, identities, _, added = values.apply(found, value, 0.0, 0.0)
    assert added == 20 and len(set(zip(frames, identities))) == len(frames) == 2 * LAST


def test_value_follows_the_thresholds_of_hota():
    value = values.value_of(np.array([0.0, 0.5, 0.95, -1.0]))
    assert np.isclose(value[0], -values.COST) and np.isclose(value[2], 1) and value[3] == 0
    assert -values.COST < value[1] < 1


def test_an_exchange_is_undone():
    """The names of two persons are exchanged after an absence of both of them."""
    a, b = walk(1, 25), walk(1, 25, identity=2, x=400.0)
    c, d = walk(31, LAST, identity=2), walk(31, LAST, x=400.0)
    scene = Scene(clip(together(a, b, c, d), together(walk(1, LAST), walk(1, LAST, 2, 400.0))))
    found = doubts.find(scene)
    assert len(found.identity) == 2 and found.features.shape == (2, len(doubts.FEATURES))
    pairs = pieces.compare(scene, found)
    assert len(pairs.pieces) == 4
    side = np.array([piece.boxes[0][0] < 300 for piece in pairs.pieces])
    same = np.where(side[pairs.pairs[:, 0]] == side[pairs.pairs[:, 1]], 0.95, 0.05)
    frames, identities, boxes, changes = persons.decide(scene, pairs, same)
    assert changes == 1 and len(frames) == len(scene.frames)
    for left in (True, False):
        assert len(set(identities[(boxes[:, 0] < 300) == left])) == 1


def truth(*people):
    """The annotation of these persons, and a static object at the left of the image."""
    frames, identity, boxes = together(*people, walk(1, LAST, 9, x=1500.0, step=0.0))
    order = np.argsort(frames, kind="stable")
    frames, identity, boxes = frames[order], identity[order], boxes[order]
    return training.Truth(frames, identity, boxes, identity != 9, identity == 9)


def test_a_candidate_is_compared_with_the_person_of_its_track():
    seen = together(walk(1, LAST), walk(1, LAST, 2, 700.0), walk(1, LAST, 3, 1500.0, 0.0))
    tracks = together(walk(1, 20), walk(41, LAST), walk(1, LAST, identity=2, x=700.0))
    scene = Scene(clip(tracks, seen))
    found = candidates.propose(scene)
    overlap = training.overlaps(scene, found, truth(walk(1, LAST), walk(1, LAST, 2, 700.0)))
    followed = found.source == candidates.FOLLOWED
    assert set(found.identity[followed]) == {1} and np.allclose(overlap[followed], 1)
    assert np.allclose(overlap[found.source == candidates.TRACK], 1)
    unnamed = found.source == candidates.UNNAMED
    assert unnamed.any() and (overlap[unnamed] == -1).all()


def test_pieces_are_labeled_with_their_person():
    a, b = walk(1, 25), walk(1, 25, identity=2, x=400.0)
    c, d = walk(31, LAST, identity=2), walk(31, LAST, x=400.0)
    scene = Scene(clip(together(a, b, c, d), together(walk(1, LAST), walk(1, LAST, 2, 400.0))))
    pairs = pieces.compare(scene, doubts.find(scene))
    same, weight = training.same_person(scene, pairs, truth(walk(1, LAST), walk(1, LAST, 2, 400.0)))
    side = np.array([piece.boxes[0][0] < 300 for piece in pairs.pieces])
    assert (same == (side[pairs.pairs[:, 0]] == side[pairs.pairs[:, 1]])).all()
    assert np.allclose(weight, 5)
    nobody, _ = training.same_person(scene, pairs, truth(walk(1, LAST, x=1000.0)))
    assert (nobody == -1).all()
