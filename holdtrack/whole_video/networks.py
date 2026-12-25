"""Train the two networks that compare portraits, and fine-tune the face network.

    python -m holdtrack.whole_video.networks upper_body FOLDER [FOLDER ...] --out upper_body.pt
    python -m holdtrack.whole_video.networks legs FOLDER [FOLDER ...] --out legs.pt
    python -m holdtrack.whole_video.networks faces FOLDER [FOLDER ...] --out faces.pt

Each FOLDER is an annotated video as `run` reads it, with its annotation in gt.txt, in the format
of DanceTrack. The faces are those of FOLDER/faces, written by `holdtrack.faces`, and the training
starts from the public weights of AdaFace IR-101 (`--start`, fetched by
`holdtrack.faces.fetch_face_models`). A network placed in weights/whole_video/ is read by `run`.

Both trainings ask the question that the tracker asks: these persons were seen before, the same ones
are seen now, who is who? Only persons of the same video are compared.
"""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import portraits
from .cells import WIDTH, CellReader, Cells
from .comparison import PairNetwork
from .faces import as_input, faces_of_rows, load_network
from .pieces import cut
from .run import Evidence, Poses
from .training import persons_of_pieces
from .video import attach, read_tracks

# Portraits
STEPS = 3000
RATE = 1.5e-3
DECAY = 0.02
TRAINING_CELLS = 224  # per portrait
MOST_PORTRAITS = {"upper_body": 144, "legs": 96}  # per batch
MOST_PAIRS = 900
AHEAD = 10  # batches prepared in advance

# Faces
FACE_STEPS = 800
FACE_RATE = 3e-5
FROZEN_BLOCKS = 16
FACE_WINDOW = 48  # frames
VIDEOS, PERSONS, WINDOWS, FACES = 4, 8, 3, 3  # per batch, video, person and window
SINGLE = 0.3  # share of the loss on single faces
ANCHOR = 0.02  # pull towards the public weights


@dataclass
class Album:
    """The portraits of one kind in an annotated video. One value per portrait: frame, score of the
    view and annotated person, -1 if there is none."""

    cells: Cells
    frame: np.ndarray
    score: np.ndarray
    person: np.ndarray

    def __post_init__(self):
        self.persons = len(np.unique(self.person[self.person >= 0]))

    def description(self, k):
        return self.score[k], np.diff(self.cells.bounds)[k] / 500.0, self.cells.contour[k]

    def draw(self, rng, persons, before, after):
        """Portraits of some persons seen before and after a moment, (persons, before + after), or
        None if the video has no such moment."""
        t, who = self.frame, self.person
        for _ in range(12):
            moment = rng.uniform(int(t.min()), int(t.max()) + 1)
            gap = math.exp(rng.uniform(0, math.log(300)))
            near = rng.random() < 0.7
            span = math.exp(rng.uniform(math.log(30), math.log(1200))) if near else 1e9
            first = (t < moment) & (t >= moment - span)
            second = (t >= moment + gap) & (t < moment + gap + span)
            if rng.random() < 0.5:
                first, second = second, first
            known = who >= 0
            both = np.intersect1d(who[first & known], who[second & known])
            if len(both) < persons:
                continue

            def some(side, person, count):
                found = np.flatnonzero(side & (who == person))
                return rng.choice(found, count, replace=len(found) < count)

            chosen = rng.choice(both, persons, replace=False)
            return np.stack([np.r_[some(first, p, before), some(second, p, after)] for p in chosen])
        return None


def portrait_batch(albums, share, seed, most):
    """Cells, weights, positions and descriptions, (batch, persons, before + after, ...), and the
    number of portraits before."""
    rng = np.random.default_rng(seed)
    persons = int(rng.choice([2, 3, 4, 5, 6], p=[0.25, 0.25, 0.2, 0.15, 0.15]))
    persons = min(persons, max(album.persons for album in albums))
    before, after = int(rng.integers(1, 7)), int(rng.integers(1, 4))
    size = min(
        16, most // (persons * (before + after)), MOST_PAIRS // (persons**2 * before * after)
    )
    drawn = []
    while len(drawn) < max(1, size):
        album = albums[rng.choice(len(albums), p=share)]
        chosen = album.draw(rng, persons, before, after)
        if chosen is not None:
            drawn.append((album, chosen))
    shape = len(drawn), persons, before + after
    values = np.zeros((*shape, TRAINING_CELLS, WIDTH), np.int8)
    weight = np.zeros((*shape, TRAINING_CELLS), "f4")
    position = np.zeros((*shape, TRAINING_CELLS, 2), "f4")
    description = np.zeros((*shape, 3), "f4")
    for b, (album, chosen) in enumerate(drawn):
        description[b] = np.stack(album.description(chosen), -1)
        for place, k in np.ndenumerate(chosen):
            read = album.cells.portrait(int(k), TRAINING_CELLS, rng)
            values[b][place], weight[b][place], position[b][place] = read
    return values, weight, position, description, before


def portrait_scores(network: PairNetwork, values, weight, position, description, before):
    """(batch, person after, person before)."""
    import torch

    batch, persons, count = values.shape[:3]
    key, value, gain = network.encode(values, weight, position)
    common = torch.sigmoid(network.common)

    def side(part):
        chosen = [x[:, :, part].flatten(1, 2) for x in (key, value, gain, weight)]
        k, v, g, w = chosen
        mean = (v * g[..., None]).sum((1, 2), keepdim=True)
        mean = mean / (g.sum((1, 2))[:, None, None, None] + 1e-6)
        return k, (v - common * mean) * network.stretch, g, w > 0

    asked, known = side(slice(before, None)), side(slice(before))
    distance = network.distance(asked, known).float()
    shown = network.weights(description)
    sharpness = network.sharpness.exp()
    mass = torch.log(shown[:, :, :before])[:, None]
    score = -sharpness * distance.view(batch, -1, persons, before) + mass
    score = torch.logsumexp(score, -1) - torch.sigmoid(network.power) * torch.logsumexp(mass, -1)
    score = (score / sharpness * network.scale.exp()).view(batch, persons, count - before, persons)
    asked_weight = shown[:, :, before:, None]
    return (score * asked_weight).sum(2) / asked_weight.sum(2)


def train_portraits(albums, most, steps=STEPS, device="cuda", report=200):
    """albums: one `Album` per annotated video."""
    import torch
    from torch.nn.functional import cross_entropy

    torch.manual_seed(0)
    albums = [album for album in albums if album.persons > 1]
    share = np.array(
        [math.sqrt(len(np.unique(a.person)) * min(len(a.person), 600)) for a in albums]
    )
    share /= share.sum()
    network = PairNetwork().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=RATE, weight_decay=DECAY)
    losses, kind = [], torch.device(device).type
    with ThreadPoolExecutor(4) as pool:
        tasks = [pool.submit(portrait_batch, albums, share, seed, most) for seed in range(AHEAD)]
        for step in range(steps):
            warm = min(1, (step + 1) / 100)
            for one in optimizer.param_groups:
                one["lr"] = RATE * warm * (0.5 * (1 + math.cos(math.pi * step / steps)) + 0.02)
            *arrays, before = tasks.pop(0).result()
            tasks.append(pool.submit(portrait_batch, albums, share, step + AHEAD, most))
            x, w, p, d = (torch.from_numpy(a).to(device) for a in arrays)
            with torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
                score = portrait_scores(network, x.float() / 42.0, w, p, d, before)
            batch, persons = score.shape[:2]
            answer = torch.arange(persons, device=device).repeat(batch)
            loss = cross_entropy(score.float().flatten(0, 1), answer, label_smoothing=0.02)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
            if (step + 1) % report == 0:
                print(f"step {step + 1}: loss {np.mean(losses[-report:]):.4f}", flush=True)
    return network.eval()


@dataclass
class FaceAlbum:
    """The aligned faces of an annotated video, still encoded."""

    images: list
    frame: np.ndarray
    person: np.ndarray
    clear: np.ndarray

    def windows(self):
        """Person -> the faces of each of its windows of at least two faces. A person has at least
        two windows."""
        out = {}
        for person in np.unique(self.person[self.person >= 0]):
            own = np.flatnonzero(self.person == person)
            window = self.frame[own] // FACE_WINDOW
            found = [own[window == w] for w in np.unique(window)]
            found = [faces for faces in found if len(faces) >= 2]
            if len(found) >= 2:
                out[int(person)] = found
        return out


def augment(x):
    """What changes from one moment to another for the same person: the light, the colors, the
    sharpness, the size and the framing."""
    import torch
    from torch.nn import functional

    n, device = len(x), x.device

    def draw(low, high, shape=(1, 1, 1)):
        return torch.empty(n, *shape, device=device).uniform_(low, high)

    y = ((x + 1) / 2).clamp(1e-4, 1) ** torch.exp(draw(-0.45, 0.45))
    mean = y.mean((2, 3), keepdim=True)
    y = (y - mean) * draw(0.7, 1.3) + mean * draw(0.8, 1.2)
    y = y * draw(0.88, 1.12, (3, 1, 1))
    gray = y.mean(1, keepdim=True).expand_as(y)
    y = torch.where(draw(0, 1) < 0.15, gray, y)
    angle, zoom = draw(-0.07, 0.07).view(-1), torch.exp(draw(-0.06, 0.06)).view(-1)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    cos, sin = zoom * torch.cos(angle), zoom * torch.sin(angle)
    rows = [
        torch.stack([cos * flip, -sin, draw(-0.05, 0.05).view(-1)], 1),
        torch.stack([sin * flip, cos, draw(-0.05, 0.05).view(-1)], 1),
    ]
    grid = functional.affine_grid(torch.stack(rows, 1), y.shape, align_corners=False)
    y = functional.grid_sample(y, grid, align_corners=False, padding_mode="zeros")
    if torch.rand(1).item() < 0.5:
        size = int(torch.randint(24, 72, (1,)).item())
        small = functional.interpolate(y, size=(size, size), mode="area")
        blurred = functional.interpolate(
            small, size=y.shape[2:], mode="bilinear", align_corners=False
        )
        y = torch.where(draw(0, 1) < 0.4, blurred, y)
    return (y.clamp(0, 1) - 0.5) / 0.5


def face_loss(z, person, window, weight, sharpness):
    """Each window of a person, then each face, against the other windows of every person. The mean
    of the persons is removed. z: unit embeddings of the faces of one video."""
    import torch
    from torch.nn.functional import cross_entropy, normalize

    persons, windows = int(person.max()) + 1, int(window.max()) + 1
    place = person * windows + window
    total = z.new_zeros(persons * windows, z.shape[1]).index_add_(0, place, z * weight[:, None])
    mass = z.new_zeros(persons * windows).index_add_(0, place, weight)
    there = mass > 0
    mean = total / mass.clamp_min(1e-6)[:, None]
    owner = torch.arange(persons, device=z.device).repeat_interleave(windows)
    known = z.new_zeros(persons, z.shape[1]).index_add_(0, owner[there], mean[there])
    count = z.new_zeros(persons).index_add_(0, owner[there], z.new_ones(int(there.sum())))
    center = (known / count.clamp_min(1)[:, None])[count > 0].mean(0)

    def loss(x, own, left_out):
        """left_out: the window of x, removed from what is known of its person."""
        row = torch.arange(len(x), device=z.device)
        others, number = known.repeat(len(x), 1, 1), count.repeat(len(x), 1)
        others[row, own] -= left_out
        number[row, own] -= 1
        reference = normalize(others / number.clamp_min(1)[..., None] - center, dim=2)
        score = (normalize(x - center, dim=1)[:, None] * reference).sum(2) * sharpness
        score = score.masked_fill(number <= 0, -1e4)
        kept = number[row, own] > 0
        return cross_entropy(score[kept], own[kept])

    whole = loss(mean[there], owner[there], mean[there])
    return (1 - SINGLE) * whole + SINGLE * loss(z, person, mean[place])


def _through(network, x, frozen=FROZEN_BLOCKS, step=5):
    """The first blocks without a gradient, the others recomputed on the way back to save memory."""
    import torch
    from torch.utils.checkpoint import checkpoint

    with torch.no_grad():
        x = network.body[:frozen](network.input_layer(x))
    for first in range(frozen, len(network.body), step):
        x = checkpoint(network.body[first : first + step], x, use_reentrant=False)
    return network.output_layer(x)


def train_faces(albums, start, steps=FACE_STEPS, device="cuda", report=200):
    """albums: one `FaceAlbum` per annotated video. start: weights of AdaFace IR-101. The statistics
    of the batch normalization stay those of the public network."""
    import cv2
    import torch
    from torch.nn.functional import normalize

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    persons = [a.windows() if len(a.images) > 200 else {} for a in albums]
    kept = [k for k, found in enumerate(persons) if len(found) >= 3]
    share = np.array([sum(map(len, persons[k].values())) ** 0.5 for k in kept])
    share /= share.sum()
    chance = [np.clip((a.clear - 0.2) / 0.75, 0.05, 1) ** 2 for a in albums]

    def draw(k):
        """(video, face, person, window) of some faces of a video."""
        out, found = [], persons[k]
        names = list(found)
        for i, one in enumerate(rng.permutation(len(names))[:PERSONS]):
            windows = found[names[one]]
            for j, w in enumerate(rng.permutation(len(windows))[:WINDOWS]):
                faces = windows[w]
                p = chance[k][faces] / chance[k][faces].sum()
                chosen = rng.choice(faces, min(FACES, len(faces)), replace=False, p=p)
                out += [(k, int(face), i, j) for face in chosen]
        return out

    network = load_network(start, device).requires_grad_(False)
    trained = [*network.body[FROZEN_BLOCKS:].parameters(), *network.output_layer.parameters()]
    for parameter in trained:
        parameter.requires_grad_(True)
    public = [parameter.detach().clone() for parameter in trained]
    sharpness = torch.nn.Parameter(torch.tensor(math.log(14.0), device=device))
    optimizer = torch.optim.AdamW(
        [dict(params=trained, lr=FACE_RATE), dict(params=[sharpness], lr=1e-2)], weight_decay=0.0
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda k: min(1, (k + 1) / 60) * (0.5 + 0.5 * math.cos(math.pi * min(1, k / steps))),
    )
    losses, kind = [], torch.device(device).type
    with ThreadPoolExecutor(4) as pool:
        for step in range(steps):
            number = min(VIDEOS, len(kept))
            videos = [draw(kept[k]) for k in rng.choice(len(kept), number, replace=False, p=share)]
            faces = [face for video in videos for face in video]
            images = pool.map(
                lambda f: cv2.imdecode(albums[f[0]].images[f[1]], cv2.IMREAD_COLOR), faces
            )
            x = augment(as_input(list(images), device))
            who, where = torch.tensor([f[2:] for f in faces], device=device).T
            weight = torch.tensor([chance[f[0]][f[1]] for f in faces], device=device).float()
            optimizer.zero_grad(set_to_none=True)
            first, total = 0, 0.0
            for video in videos:  # one at a time: the same gradient with less memory
                part = slice(first, first + len(video))
                first += len(video)
                with torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda"):
                    z = _through(network, x[part])
                z = normalize(z.float(), dim=1)
                loss = face_loss(z, who[part], where[part], weight[part], sharpness.exp()) / number
                loss.backward()
                total += loss.item()
            with torch.no_grad():
                for parameter, before in zip(trained, public):
                    parameter.grad.add_(parameter - before, alpha=2 * ANCHOR)
            torch.nn.utils.clip_grad_norm_(trained, 1.0)
            optimizer.step()
            schedule.step()
            losses.append(total)
            if (step + 1) % report == 0:
                print(f"step {step + 1}: loss {np.mean(losses[-report:]):.4f}", flush=True)
    return network


def read_album(folder: Path, kind: str, reader: CellReader | None):
    """The portraits or the faces of an annotated video. A video without the passes of the tracker
    is cut by its annotation."""
    annotation = read_tracks(folder / "gt.txt")
    if (folder / "passes").exists():
        video = Evidence.of_folder(folder).video(*read_tracks(folder / "chain.txt"))
        person = attach(video.frames, video.boxes, annotation)
        pieces = cut(video)
        persons = persons_of_pieces(pieces, person)
        position = np.full(len(pieces.length), -1)
        position[pieces.long] = np.arange(len(pieces.long))
        piece = position[pieces.of_row]
    else:
        frames, person, boxes = annotation
        video = SimpleNamespace(frames=frames, boxes=boxes)
        persons, piece = np.unique(person, return_inverse=True)
    poses = Poses(folder)
    pose = portraits.poses_of_rows(video.frames, video.boxes, poses.frames, poses.boxes)
    if kind == "faces":
        rows, clear, _, _, images = faces_of_rows(folder, video, pose, poses.keypoints)
        return FaceAlbum(images, video.frames[rows], person[rows], clear)
    keypoints = portraits.keypoints_of_rows(pose, poses.keypoints)
    view = portraits.views(video.frames, video.boxes, keypoints, kind)
    rows, owner = portraits.choose(video.frames, piece, view.score, len(persons))
    images = sorted((folder / "frames").iterdir())
    jpeg, near = portraits.crop(images, video.frames, video.boxes, view, rows)
    return Album(reader.read(jpeg, near), video.frames[rows], view.score[rows], persons[owner])


def main(argv=None):
    import torch

    parser = argparse.ArgumentParser(
        prog="python -m holdtrack.whole_video.networks", description=__doc__.split("\n")[0]
    )
    parser.add_argument("kind", choices=(*MOST_PORTRAITS, "faces"))
    parser.add_argument("folders", nargs="+", type=Path, help="annotated videos")
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", type=Path, default="weights")
    parser.add_argument(
        "--start",
        type=Path,
        default=Path.home() / ".cache/holdtrack/faces/adaface/pretrained_model/model.pt",
        help="public weights of AdaFace IR-101",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args(argv)
    reader = None
    if options.kind != "faces":
        projection = options.weights / "whole_video" / "projection.npz"
        dinov2, contour = options.weights / "dinov2_vitb14.pth", options.weights / "yolo26x-seg.pt"
        reader = CellReader(dinov2, contour, projection, options.device)
    albums = [read_album(folder, options.kind, reader) for folder in options.folders]
    if options.kind == "faces":
        steps = options.steps or FACE_STEPS
        network = train_faces(albums, options.start, steps, options.device).half()
    else:
        steps = options.steps or STEPS
        most = MOST_PORTRAITS[options.kind]
        network = train_portraits(albums, most, steps, options.device)
    torch.save(network.state_dict(), options.out)
    print(options.out)


if __name__ == "__main__":
    main()
