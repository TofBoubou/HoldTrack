"""Check the system of SportsMOT on synthetic players, without any weights."""

import numpy as np
import pytest

from holdtrack.sportsmot import (
    finishing,
    identities,
    links,
    motion,
    pieces,
    portraits,
    run,
    trackers,
)
from holdtrack.sportsmot.video import Clip, Detections, carry, covered

LAST, WIDTH, HEIGHT = 80, 1280, 720


def clip(last=LAST):
    return Clip("synthetic", [None] * last, 25.0, WIDTH, HEIGHT)


def still(last=LAST):
    return np.repeat(np.eye(3)[None], last, 0)


def walk(first, last, x, step=2.0, y=200.0, score=0.9):
    """Frames, boxes and scores of a player who runs to the right."""
    frames = np.arange(first, last + 1)
    left = x + step * (frames - 1)
    boxes = np.c_[left, np.full(len(frames), y), left + 40, np.full(len(frames), y + 100)]
    return frames, boxes, np.full(len(frames), score)


def seen(*parts):
    """The detections of several players, and the player of each one."""
    who = np.concatenate([np.full(len(part[0]), k) for k, part in enumerate(parts)])
    frames, boxes, scores = (np.concatenate(values) for values in zip(*parts))
    order = np.argsort(frames, kind="stable")
    return Detections(frames[order], boxes[order], scores[order]), who[order]


def views_of(detections, run_of_box, who):
    """Portraits that show each player perfectly."""
    rows, shown = portraits.choose(clip(), detections, run_of_box)
    vector = np.eye(8, dtype="f4")[who[rows]]
    return portraits.Views(rows, shown, vector, np.ones(len(rows)), 15.0, np.ones(len(rows)))


def test_a_box_is_carried_by_the_camera():
    zoom = np.diag([2.0, 2.0, 1.0])
    box = np.array([[10.0, 20.0, 30.0, 60.0]])
    assert np.allclose(carry(box, zoom), 2 * box)
    shift = np.array([[1.0, 0, 5], [0, 1.0, -3], [0, 0, 1]])
    assert np.allclose(carry(box, shift), box + [5, -3, 5, -3])


def test_covered_is_the_share_under_another_box():
    boxes = np.array([[0.0, 0, 10, 10], [5, 0, 15, 10], [0, 0, 10, 10]])
    assert np.allclose(covered(np.array([1, 1, 2]), boxes), [0.5, 0.5, 0])


def test_players_apart_give_one_piece_each():
    detections, who = seen(walk(1, LAST, 100), walk(1, LAST, 700))
    cut = pieces.cut(detections, pieces.link(detections, still()))
    assert len(cut) == 2 and cut.length.tolist() == [LAST, LAST]
    assert all(len(set(who[rows])) == 1 for rows in cut.rows)


def test_a_piece_is_cut_where_two_players_cross():
    detections, who = seen(walk(1, LAST, 100, 4.0), walk(1, LAST, 420, -4.0))
    cut = pieces.cut(detections, pieces.link(detections, still()))
    assert len(cut) >= 4
    assert all(len(set(who[rows])) == 1 for rows in cut.rows)


def test_the_four_trackers_follow_a_player_through_a_short_absence():
    detections, _ = seen(walk(1, 30, 100), walk(36, LAST, 100), walk(1, LAST, 800))
    tracks = trackers.opinions(detections, still())
    assert tracks.shape == (len(detections.frames), len(trackers.TRACKERS))
    left = detections.boxes[:, 0] < 500
    assert all(len(np.unique(column[left])) == 1 for column in tracks.T)


def test_the_best_chaining_gives_one_next_piece():
    linked = links.Links(np.array([0, 0, 1]), np.array([1, 2, 2]), None)
    assert links.chain(3, linked, np.array([3.0, 2.0, 3.0])).tolist() == [0, 0, 0]
    assert links.chain(3, linked, np.array([-9.0, 2.0, -9.0])).tolist() == [0, 1, 0]


def decisions():
    weights = identities.Weights(
        link=np.array([0.3, 0.0]),
        last=np.array([-0.5, -0.6, 0.8, -1.2]),
        first=np.array([-0.5, -1.0, 2.0, -0.3]),
        votes={"portrait": (0.3, 0.2, 0.2)},
        steepness={"portrait": (1.3, 0.9, 1.2)},
        curves={"portrait": (4.2, 1.8, 0.1, 0.7, 0.5)},
    )
    near = type("Near", (), {"likelihood": lambda self, features: 3 - 2 * features[:, 1]})
    return run.Decisions(near(), weights, 0.5)


def test_a_player_who_returns_keeps_the_identity():
    detections, who = seen(walk(1, 30, 100), walk(1, LAST, 800, -1.0, y=400), walk(45, LAST, 100))
    who = np.where(who == 2, 0, who)
    runs = pieces.link(detections, still())
    readings = run.Readings(detections, still(), runs, views_of(detections, runs, who))
    scene = run.Scene.of_readings(clip(), readings)
    assert len(scene.pieces) == 3 and scene.links.features.shape[1] == len(links.FEATURES)
    frames, player, _ = run.track(clip(), readings, detections.boxes, decisions())
    assert len(np.unique(player)) == 2
    assert len(frames) == len(set(zip(frames.tolist(), player.tolist())))


@pytest.mark.parametrize("last, expected", [(LAST, LAST), (3, 0)])
def test_a_video_may_show_one_player_or_nobody_for_long(last, expected):
    detections, who = seen(walk(1, last, 100))
    runs = pieces.link(detections, still())
    readings = run.Readings(detections, still(), runs, views_of(detections, runs, who))
    frames, player, box = run.track(clip(), readings, detections.boxes, decisions())
    assert len(frames) == len(player) == len(box) == expected


def test_a_short_gap_is_filled_with_the_weak_detection_or_the_path():
    frames, boxes, _ = walk(1, LAST, 100)
    kept = (frames < 40) | (frames > 45)
    weak = Detections(np.array([42]), boxes[[41]] + 3, np.array([0.2]))
    at, player, found = finishing.fill(
        frames[kept], np.zeros(kept.sum(), int), boxes[kept], weak, still()
    )
    assert sorted(at.tolist()) == [40, 41, 42, 43, 44, 45] and (player == 0).all()
    expected = boxes[at - 1] + 3 * (at == 42)[:, None]
    assert np.allclose(found, expected)
    long = (frames < 30) | (frames > 50)
    assert not len(
        finishing.fill(frames[long], np.zeros(long.sum(), int), boxes[long], weak, still())[0]
    )


def test_a_person_who_does_not_play_is_removed():
    player = np.array([0, 0, 1, 1, -1])
    views = portraits.Views(np.array([0, 2]), None, None, None, 1.0, np.array([3.0, -3.0]))
    assert finishing.remove_others(player, views, 1.0).tolist() == [0, 0, -1, -1, -1]


def test_boxes_are_cut_at_the_border_and_players_numbered():
    boxes = np.array([[-5.0, 10, 30, 50], [1270, 10, 1300, 50], [1290, 10, 1300, 50]])
    frames, player, box = run.inside(clip(), np.array([2, 1, 1]), np.array([7, 9, 4]), boxes)
    assert frames.tolist() == [1, 2] and player.tolist() == [2, 1]
    assert box[1].tolist() == [0, 10, 30, 50]


def test_a_reading_is_made_once(tmp_path):
    store, calls = run.Store(tmp_path / "video"), []

    def make():
        calls.append(1)
        return dict(boxes=np.ones((2, 4)))

    for _ in range(2):
        assert store.get("average", make)["boxes"].shape == (2, 4)
    assert len(calls) == 1 and [p.name for p in store.folder.iterdir()] == ["average.npz"]


def test_the_camera_is_followed(tmp_path):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    ground = cv2.GaussianBlur(rng.integers(0, 255, (500, 900, 3)).astype("u1"), (0, 0), 3)
    ground = cv2.normalize(ground, None, 0, 255, cv2.NORM_MINMAX)
    for k in range(6):
        cv2.imwrite(str(tmp_path / f"{k + 1:06d}.png"), ground[50:410, 40 + 8 * k : 680 + 8 * k])
    video = Clip.of_folder(tmp_path)
    assert (video.last, video.width, video.height) == (6, 640, 360)
    nobody = Detections(np.zeros(0, int), np.zeros((0, 4)), np.zeros(0))
    found = motion.follow_camera(video, nobody)
    center = np.array([320.0, 180.0, 1.0])
    moved = found @ center
    assert np.allclose(moved[:, 0] / moved[:, 2], 320 - 8 * np.arange(6), atol=1.0)


def test_the_detector_reads_all_the_scales():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from holdtrack.sportsmot import detector

    with torch.device("meta"):
        network = detector.YOLOX()
        out = network(torch.zeros(1, 3, 160, 224))
    assert out.shape == (1, 20 * 28 + 10 * 14 + 5 * 7, 6)
    image, scale = detector.prepare(np.zeros((720, 1280, 3), "u1"))
    assert image.shape == (3, 800, 1440) and scale == pytest.approx(800 / 720)
    assert (image[:, :, -1] == 114).all()


def test_an_untouched_box_costs_nothing():
    torch = pytest.importorskip("torch")
    from holdtrack.sportsmot import network_training, networks

    score = torch.full((1, 4, networks.STEPS), -30.0)
    score[..., networks.STEPS // 2] = 30.0
    zero = torch.zeros(1, 4)
    assert network_training.box_loss(zero, score, zero).item() == pytest.approx(0, abs=1e-4)
    assert network_training.box_loss(zero, score, zero + 0.1).item() > 1
