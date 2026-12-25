"""Check the training of the portrait and face networks on small synthetic albums."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from holdtrack.whole_video import networks  # noqa: E402
from holdtrack.whole_video.cells import WIDTH, Cells  # noqa: E402


def album(persons=4, portraits=40, cells=30):
    """Each person has a color of its own."""
    rng = np.random.default_rng(0)
    person = np.arange(portraits) % persons
    color = rng.integers(-90, 90, (persons, WIDTH))
    values = color[person].repeat(cells, 0) + rng.integers(-20, 20, (portraits * cells, WIDTH))
    place = np.tile(np.arange(cells), portraits)
    bounds = np.arange(portraits + 1) * cells
    contour = np.ones(portraits, bool)
    cells = Cells(values.astype(np.int8), place, np.full(len(values), 100), bounds, contour)
    return networks.Album(cells, 5 * np.arange(portraits), np.full(portraits, 0.8), person)


def test_portrait_network_learns(monkeypatch):
    monkeypatch.setattr(networks, "TRAINING_CELLS", 16)
    network = networks.train_portraits([album()], most=12, steps=60, device="cpu", report=1000)
    batch = networks.portrait_batch([album()], np.ones(1), 999, 24)
    with torch.no_grad():
        x, w, p, d = (torch.from_numpy(a) for a in batch[:4])
        score = networks.portrait_scores(network, x.float() / 42, w, p, d, batch[4])
    answer = torch.arange(score.shape[1])
    assert score.shape[1] == score.shape[2]
    assert (score.argmax(2) == answer).float().mean() > 0.9


def test_a_draw_keeps_the_persons_apart():
    one = album()
    chosen = one.draw(np.random.default_rng(3), 3, 2, 1)
    assert chosen.shape == (3, 3)
    assert (one.person[chosen] == one.person[chosen[:, :1]]).all()


def test_face_loss_is_low_for_the_right_persons():
    rng = np.random.default_rng(0)
    person, window = (torch.from_numpy(a) for a in np.divmod(np.arange(12).repeat(3), 3))
    center = rng.normal(size=(4, 32))
    faces = torch.from_numpy(center[person] + 0.1 * rng.normal(size=(36, 32))).float()
    faces = torch.nn.functional.normalize(faces, dim=1)
    weight, sharpness = torch.ones(36), torch.tensor(14.0)
    right = networks.face_loss(faces, person, window, weight, sharpness)
    wrong = networks.face_loss(faces[torch.randperm(36)], person, window, weight, sharpness)
    assert right < 0.05 < wrong


def test_augmented_faces_stay_in_range():
    x = torch.rand(5, 3, 112, 112) * 2 - 1
    y = networks.augment(x)
    assert y.shape == x.shape and y.min() >= -1 and y.max() <= 1
