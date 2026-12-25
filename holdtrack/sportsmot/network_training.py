"""Train the three networks of SportsMOT on annotated videos.

    python -m holdtrack.sportsmot.network_training portraits VIDEO [VIDEO ...] --out portraits.pt
    python -m holdtrack.sportsmot.network_training boxes VIDEO [VIDEO ...] --out boxes.pt
    python -m holdtrack.sportsmot.network_training players VIDEO [VIDEO ...] --out players.pt

VIDEO is a sequence of the benchmark with its annotation in gt/gt.txt. The networks start from the
public DINOv2, and the crops are cut once and kept in the work folder.

The portrait network answers the question that the tracker asks: these players were seen before, the
same ones are seen now, who is who? Only players of the same video are compared. The box network
learns to find the annotated box from a box that was moved. The player network separates the
annotated players from the other persons that a public detector finds.
"""

from __future__ import annotations

import argparse
import copy
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from . import networks
from .crops import KINDS, PERSONS, Crops, cut
from .networks import (
    BORDER,
    REACH,
    STEPS,
    as_input,
    half_precision,
    player_crop,
    portrait_crop,
    window,
    window_crop,
)

COUNT = {"portraits": 7000, "boxes": 9000, "players": 3000}  # steps
FROZEN = {"portraits": 4, "boxes": 3}  # first blocks of the backbone
RATES = {"portraits": (4e-5, 5e-4), "boxes": (8e-5, 4e-4), "players": (1.5e-5, 5e-4)}
DECAY = {"portraits": 0.03, "boxes": 0.03, "players": 0.05}  # of the weights
WARM = {"portraits": 200, "boxes": 200, "players": 100}  # steps
LAST = {"portraits": 0.01, "boxes": 0.005, "players": 0.0}  # share of the rate kept at the end
DEEPER = 0.8  # share of the rate from a block to the one before it
BATCH = {"boxes": 48, "players": 32}
AHEAD = 6  # batches prepared in advance

# Portraits
PLAYERS, MOMENTS, VIEWS = 10, 2, 4  # per batch, player and moment
APART = 12, 50, 100, 200, 300  # frames between the two moments
NEAR = 30  # frames between the views of a moment
LIVES = 60  # frames: a player seen for less is left out
SINGLE = 0.3  # share of the loss on single portraits

# Boxes
MOVED = 0.05, 0.02, 0.05, 0.03  # deviation of each edge, as a share of the box
HARDER = (0.6, 1, 2.2), (0.4, 0.45, 0.15)  # factors on it, and how often
SHARP = 0.1, 4  # weights of the loss on the position of the edges and on the IoU
AVERAGE = 0.998  # of the weights over the steps


def backbone_weights(name):
    """The public DINOv2 of a network, downloaded by `torch.hub`."""
    size = {"vit_base_patch14_dinov2": "vitb14", "vit_small_patch14_dinov2": "vits14"}
    size = size[networks.NETWORKS[name].BACKBONE]
    url = f"https://dl.fbaipublicfiles.com/dinov2/dinov2_{size}/dinov2_{size}_pretrain.pth"
    return torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True)


def start(name, weights, device="cuda"):
    """The network before the training, and its optimizer. weights: of the public DINOv2."""
    from timm.models.vision_transformer import checkpoint_filter_fn

    network = networks.NETWORKS[name]()
    backbone = network.backbone
    backbone.load_state_dict(checkpoint_filter_fn(weights, backbone), strict=False)
    network.to(device).train()
    low, high = RATES[name]
    head = [p for n, p in network.named_parameters() if not n.startswith("backbone.")]
    if name not in FROZEN:
        groups = [dict(params=list(backbone.parameters()), rate=low), dict(params=head, rate=high)]
    else:
        backbone.set_grad_checkpointing()
        for part in (backbone.patch_embed, *backbone.blocks[: FROZEN[name]]):
            part.requires_grad_(False)
        backbone.pos_embed.requires_grad_(False)
        backbone.cls_token.requires_grad_(False)
        last, groups = len(backbone.blocks) - 1, []
        for n, p in backbone.named_parameters():
            if p.requires_grad:
                depth = last - int(n.split(".")[1]) if n.startswith("blocks") else 0
                groups.append(dict(params=[p], rate=low * DEEPER**depth))
        groups.append(dict(params=head, rate=high))
    return network, torch.optim.AdamW(groups, lr=0.0, weight_decay=DECAY[name])


def advance(name, network, optimizer, loss, step, steps):
    """One step of the optimizer. The rate rises, then follows a cosine."""
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
    share = 0.5 + 0.5 * math.cos(math.pi * step / steps)
    share = min(1, (step + 1) / WARM[name]) * share + LAST[name]
    for group in optimizer.param_groups:
        group["lr"] = group["rate"] * share
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


# Portraits


class Album:
    """The portraits of a video, and the crops of each player seen for long enough."""

    def __init__(self, crops: Crops):
        self.crops, player = crops, crops.label.astype(int)
        own = [np.flatnonzero(player == k) for k in np.unique(player)]
        self.players = [k for k in own if crops.frame[k[-1]] - crops.frame[k[0]] > LIVES]


def album_shares(albums):
    """How often each video is chosen."""
    share = np.array([len(a.players) ** 0.5 * len(a.crops) ** 0.25 for a in albums])
    return share / share.sum()


def portrait_view(image, box, rng):
    """A portrait as the network reads it, with the box moved, and sometimes a part hidden or a
    lower resolution."""
    import cv2

    box = box + rng.normal(0, 0.035, 4) * np.tile(box[2:] - box[:2], 2)
    out = portrait_crop(image, box, math.exp(rng.normal(0, 0.06)))
    height, width = out.shape[:2]
    if rng.random() < 0.25:
        down, across = int(rng.integers(8, 90)), int(rng.integers(8, 60))
        top, left = int(rng.integers(0, height - down)), int(rng.integers(0, width - across))
        out[top : top + down, left : left + across] = rng.integers(0, 255, 3)
    if rng.random() < 0.3:
        scale = rng.uniform(0.35, 0.8)
        small = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (width, height))
    return out


def portrait_batch(albums, shares, step):
    """Players of one video, each at two moments: the portraits, and which players are there."""
    rng = np.random.default_rng(step)
    album = albums[rng.choice(len(albums), 1, replace=False, p=shares)[0]]
    crops, chosen = album.crops, []
    players = rng.permutation(len(album.players))[:PLAYERS]
    gap = rng.choice(APART)
    for player in players:
        own = album.players[player]
        frame = crops.frame[own]
        first = rng.choice(own)
        away = np.abs(frame - crops.frame[first])
        second = rng.choice(own[away >= min(gap, away.max() * 0.8)])
        for moment in (first, second):
            near = own[np.abs(frame - crops.frame[moment]) <= NEAR]
            weight = 0.15 + crops.shown[near]
            chosen += rng.choice(near, VIEWS, p=weight / weight.sum()).tolist()
    shape = PLAYERS * MOMENTS * VIEWS, *networks.PORTRAIT, 3
    out = np.full(shape, networks.GRAY[0], "u1")
    for k, crop in enumerate(chosen):
        out[k] = portrait_view(crops.image(crop), crops.box[crop], rng)
    return out, np.arange(PLAYERS) < len(players)


def portrait_loss(network, vector, weight, there):
    """Who is who, from the average of the views of a moment, then from single views."""
    vector = vector.view(PLAYERS, MOMENTS, VIEWS, -1)
    weight = weight.view(PLAYERS, MOMENTS, VIEWS, 1)
    moment = functional.normalize((vector * weight).sum(2), dim=-1)
    sharpness, answer = network.sharpness.exp(), torch.arange(PLAYERS, device=vector.device)
    score = moment[:, 0] @ moment[:, 1].T * sharpness
    score = score.masked_fill(~(there[None] & there[:, None]), -1e4)
    single = torch.einsum("pnd,qd->pnq", vector[:, 0], moment[:, 1]) * sharpness
    single = single.masked_fill(~there[None, None], -1e4)[there].flatten(0, 1)
    both = functional.cross_entropy(score[there], answer[there])
    both = (both + functional.cross_entropy(score.T[there], answer[there])) / 2
    return both + SINGLE * functional.cross_entropy(single, answer[there].repeat_interleave(VIEWS))


def portrait_steps(crops, steps, device):
    albums = [Album(c) for c in crops]
    shares = album_shares(albums)
    with ThreadPoolExecutor(3) as pool:
        waiting = [pool.submit(portrait_batch, albums, shares, k) for k in range(AHEAD)]
        for step in range(steps):
            image, there = waiting.pop(0).result()
            waiting.append(pool.submit(portrait_batch, albums, shares, step + AHEAD))
            x = as_input(image, device)
            if torch.rand(1) < 0.5:
                contrast, light = torch.rand(2, len(x), 1, 1, 1, device=device) - 0.5
                x = x * (1 + 0.25 * contrast) + 0.3 * light
            yield x, torch.from_numpy(there).to(device)


# Boxes and players


class Samples(torch.utils.data.Dataset):
    """The crops of several videos, each drawn by `draw(image, box, label, rng)`."""

    def __init__(self, crops, draw):
        self.crops, self.draw = crops, draw
        self.index = [(a, k) for a, c in enumerate(crops) for k in range(len(c))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        a, k = self.index[i]
        crops, rng = self.crops[a], np.random.default_rng()
        return self.draw(crops.image(k), crops.box[k].astype(float), crops.label[k], rng)


def draw_box(image, box, _, rng):
    """The window around a moved box, and how far each edge of the true box is from the moved
    one."""
    size = np.tile(box[2:] - box[:2], 2)
    moved = box + rng.normal(0, 1, 4) * MOVED * rng.choice(HARDER[0], p=HARDER[1]) * size
    place = window(moved)
    x = window_crop(image, place)
    inside = np.array([BORDER, BORDER, 1 - BORDER, 1 - BORDER])
    away = (box - np.tile(place[:2], 2)) / np.tile(place[2:], 2) - inside
    if rng.random() < 0.5:
        x, away = x[:, ::-1], away[[2, 1, 0, 3]] * [-1, 1, -1, 1]
    x = x.astype("f4")
    if rng.random() < 0.6:
        x = x * rng.uniform(0.75, 1.25) + rng.uniform(-20, 20)
    if rng.random() < 0.3:
        gray = x.mean(2, keepdims=True)
        x = gray + (x - gray) * rng.uniform(0.5, 1.5)
    return x.clip(0, 255).astype("u1").copy(), away.astype("f4")


def draw_player(image, box, label, rng):
    import cv2

    box = box + rng.normal(0, 0.04, 4) * np.tile(box[2:] - box[:2], 2)
    x = player_crop(image, box)
    if rng.random() < 0.5:
        x = x[:, ::-1]
    x = x.astype("f4") * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    if rng.random() < 0.4:
        scale = rng.uniform(0.4, 0.9)
        x = cv2.resize(cv2.resize(x, None, fx=scale, fy=scale), networks.PLAYER[::-1])
    return x.clip(0, 255).astype("u1").copy(), np.float32(label)


def box_loss(moved, score, away):
    """The position of each edge, and the IoU of the two boxes."""
    away = away.clamp(-REACH + 1e-3, REACH - 1e-3)
    place = (away + REACH) / (2 * REACH / (STEPS - 1))
    low = place.floor().long().clamp(0, STEPS - 2)
    share, score = place - low, score.log_softmax(-1)
    near = score.gather(-1, low[..., None])[..., 0], score.gather(-1, low[..., None] + 1)[..., 0]
    position = -(near[0] * (1 - share) + near[1] * share).mean()
    inside = torch.tensor([BORDER, BORDER, 1 - BORDER, 1 - BORDER], device=moved.device)
    a, b = moved + inside, away + inside
    both = torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])
    both = both.clamp(0).prod(1)
    area = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1)
    return SHARP[0] * position + SHARP[1] * (1 - both / (area - both)).mean()


def balance(crops):
    """The weight of each sample: in each video, players and others weigh the same."""
    out = []
    for c in crops:
        count = np.array([(c.label == 0).sum(), (c.label == 1).sum()])
        out.append(1 / np.maximum(count, 30)[c.label.astype(int)])
    return np.concatenate(out)


def drawn_steps(name, crops, steps, device):
    samples = Samples(crops, draw_box if name == "boxes" else draw_player)
    count = steps * BATCH[name]
    if name == "boxes":
        order = torch.utils.data.RandomSampler(samples, replacement=True, num_samples=count)
    else:
        order = torch.utils.data.WeightedRandomSampler(balance(crops), count)
    options = dict(num_workers=3, prefetch_factor=4, pin_memory=device != "cpu")
    for x, answer in torch.utils.data.DataLoader(samples, BATCH[name], sampler=order, **options):
        yield as_input(x.numpy(), device), answer.to(device, non_blocking=True)


def loss_of(name, network, x, answer):
    with half_precision(x.device):
        out = network(x)
    if name == "portraits":
        return portrait_loss(network, *out, answer)
    if name == "boxes":
        return box_loss(*out, answer)
    return functional.binary_cross_entropy_with_logits(out, answer * 0.96 + 0.02)


def train(name, crops, weights, steps=None, device="cuda", report=print):
    """The trained network. crops: one `Crops` per video. weights: of the public DINOv2."""
    steps = steps or COUNT[name]
    torch.manual_seed(0)
    network, optimizer = start(name, weights, device)
    average = copy.deepcopy(network).requires_grad_(False) if name == "boxes" else None
    batches = (
        portrait_steps(crops, steps, device)
        if name == "portraits"
        else drawn_steps(name, crops, steps, device)
    )
    losses = []
    for step, (x, answer) in enumerate(batches):
        loss = loss_of(name, network, x, answer)
        advance(name, network, optimizer, loss, step, steps)
        losses.append(loss.item())
        if average is not None:
            share = 1 - min(AVERAGE, step / (step + 50))
            for mean, value in zip(average.parameters(), network.parameters()):
                mean.lerp_(value.detach(), share)
        if (step + 1) % 100 == 0:
            report(f"{step + 1}/{steps} loss {np.mean(losses[-100:]):.4f}")
    return (average or network).eval()


def save(network, path: Path):
    """In half precision."""
    state = network.state_dict()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in state.items()}, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("network", choices=KINDS)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cuda")
    options = parser.parse_args()
    name, persons, crops = options.network, None, []
    for video in sorted(options.videos, key=lambda folder: folder.name):
        folder = options.work / video.name / f"{name}_crops"
        if not (folder / "rows.npz").exists():
            if name == "players" and persons is None:
                from ultralytics import YOLO

                persons = YOLO(PERSONS)
            print(video.name, cut(video, name, folder, persons), "crops")
        crops.append(Crops.load(folder))
    network = train(name, crops, backbone_weights(name), options.steps, options.device)
    save(network, options.out or Path(f"{name}.pt"))


if __name__ == "__main__":
    main()
