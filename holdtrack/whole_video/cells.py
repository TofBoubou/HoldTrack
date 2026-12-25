"""Describe each portrait by the details of its cells.

A portrait is a grid of 32 x 32 cells of 14 pixels. A cell is described by the features of DINOv2
(ViT-B/14) at three depths, reduced to 112 numbers each, and by its mean color and its contrast.
Only the cells of the person are kept: those inside the contour that YOLO26X-seg finds in the box
of the person, or inside the box when it finds none.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .portraits import SIZE
from .video import iou

GRID = 32
DEPTHS = (3, 7, 12)
DIMENSIONS = 112
WIDTH = len(DEPTHS) * DIMENSIONS + 6
FEWEST = 20  # cells inside the contour
BATCH = 8


@dataclass
class Cells:
    """The cells of the portraits of one kind, one after the other.

    values: (cells, WIDTH) int8. place: index of each cell in the grid. inside: percentage of the
    cell that is the person. bounds: first cell of each portrait, and the total. contour: was a
    contour found? One value per portrait.
    """

    values: np.ndarray
    place: np.ndarray
    inside: np.ndarray
    bounds: np.ndarray
    contour: np.ndarray

    def __len__(self):
        return len(self.contour)

    def portrait(self, k, most, rng=None):
        """At most `most` cells of portrait k, spread evenly, or drawn by rng: values, weights and
        positions."""
        first, last = self.bounds[k], self.bounds[k + 1]
        kept = np.arange(first, last)
        if len(kept) > most and rng is not None:
            kept = kept[np.sort(rng.choice(len(kept), most, replace=False))]
        elif len(kept) > most:
            kept = kept[np.linspace(0, len(kept) - 1, most).astype(int)]
        n = len(kept)
        values, weight = np.zeros((most, WIDTH), np.int8), np.zeros(most, "f4")
        position = np.zeros((most, 2), "f4")
        values[:n] = self.values[kept]
        weight[:n] = np.clip(self.inside[kept] / 100.0, 0.25, 1)
        position[:n, 0] = (self.place[kept] % GRID) / (GRID - 1.0)
        position[:n, 1] = (self.place[kept] // GRID) / (GRID - 1.0)
        return values, weight, position


class CellReader:
    """dinov2: official weights of ViT-B/14. contour: weights of YOLO26X-seg. projection: archive
    with the mean, the axes and the variances of the features at each depth."""

    def __init__(self, dinov2, contour, projection, device="cuda"):
        import logging

        import timm
        import torch
        from timm.models.vision_transformer import checkpoint_filter_fn
        from ultralytics import YOLO

        logging.getLogger("ultralytics").setLevel(logging.ERROR)
        self.device = device
        network = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=False,
            img_size=(SIZE, SIZE),
            num_classes=0,
        )
        state = torch.load(dinov2, map_location="cpu", weights_only=True)
        missing = network.load_state_dict(checkpoint_filter_fn(state, network), strict=False)
        if missing.missing_keys:
            raise ValueError(f"{dinov2} is not the DINOv2 ViT-B/14 checkpoint")
        self.network = network.eval().to(device).to(torch.bfloat16)
        self.contour = YOLO(str(contour))
        with np.load(projection) as saved:
            self.projection = [
                tuple(
                    torch.from_numpy(saved[f"{name}_{depth}"]).to(device)
                    for name in ("mean", "axes", "variance")
                )
                for depth in DEPTHS
            ]
        color = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        self.mean, self.std = (torch.tensor(c, device=device)[None, :, None, None] for c in color)

    def features(self, images):
        """images: (n, 448, 448, 3) RGB. Returns the cells, (n, 1024, WIDTH) int8."""
        import torch

        with torch.inference_mode():
            x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float() / 255
            pixels = torch.nn.functional.unfold(x, 14, stride=14).view(len(x), 3, 196, -1)
            color = torch.cat((pixels.mean(2), pixels.std(2)), 1).transpose(1, 2)
            net = self.network
            z = net.patch_embed(((x - self.mean) / self.std).to(torch.bfloat16))
            z = net.norm_pre(net._pos_embed(z))
            parts = []
            for number, block in enumerate(net.blocks, 1):
                z = block(z)
                if number in DEPTHS:
                    level = net.norm(z) if number == len(net.blocks) else z
                    level = level[:, net.num_prefix_tokens :].float()
                    mean, axes, variance = self.projection[len(parts)]
                    spread = (variance + variance.mean() * 0.05).sqrt()
                    parts.append(((level - mean) @ axes) / spread / 3)
            cells = torch.cat([*parts, (color - 0.4) * 2], 2)
            return (cells.clamp(-1, 1) * 127).round().to(torch.int8).cpu().numpy()

    def contours(self, images, boxes):
        """Share of each cell inside the contour of the person, 0 if no contour is in the box."""
        import torch

        found = self.contour.predict(
            [image[:, :, ::-1] for image in images],
            imgsz=SIZE,
            half=self.device != "cpu",
            classes=[0],
            conf=0.12,
            verbose=False,
            device=self.device,
            max_det=30,
        )
        out = np.zeros((len(images), GRID, GRID), "f4")
        for k, result in enumerate(found):
            if result.masks is None or not len(result.masks):
                continue
            box = np.clip(boxes[k], 0, SIZE)
            overlap = iou(box[None], result.boxes.xyxy.float().cpu().numpy())[0]
            person = int(overlap.argmax())
            if overlap[person] <= 0.35:
                continue
            mask = result.masks.data.float()[person][None, None]
            if mask.shape[-1] != SIZE:
                mask = torch.nn.functional.interpolate(mask, (SIZE, SIZE), mode="bilinear")
            inside = torch.nn.functional.avg_pool2d((mask > 0.5).float(), 14)
            out[k] = inside[0, 0].cpu().numpy()
        return out

    def read(self, jpeg, boxes) -> Cells:
        """jpeg: the portraits. boxes: the person in each of them, in pixels of the portrait."""
        import cv2

        values, place, inside, bounds, contour = [], [], [], [0], []
        x, y = np.meshgrid(np.arange(GRID) + 0.5, np.arange(GRID) + 0.5)
        for first in range(0, len(jpeg), BATCH):
            images = np.stack(
                [
                    cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    for data in jpeg[first : first + BATCH]
                ]
            )
            near = boxes[first : first + BATCH]
            shares, cells = self.contours(images, near), self.features(images)
            for share, box, cell in zip(shares, near / 14, cells):
                in_box = (x > box[0]) & (x < box[2]) & (y > box[1]) & (y < box[3])
                contour.append(bool(share.max() > 0))
                weight = share if contour[-1] else in_box * 0.5
                kept = np.flatnonzero(weight > 0.25)
                if len(kept) < FEWEST:
                    kept = np.flatnonzero(in_box)
                values.append(cell[kept])
                place.append(kept)
                inside.append((weight.ravel()[kept] * 100).astype(int))
                bounds.append(bounds[-1] + len(kept))
        if not values:
            return Cells(
                np.zeros((0, WIDTH), np.int8),
                *(np.zeros(0, int),) * 2,
                np.array([0]),
                np.zeros(0, bool),
            )
        joined = (np.concatenate(part) for part in (values, place, inside))
        return Cells(*joined, np.array(bounds), np.array(contour))
