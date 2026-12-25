"""YOLOX-X, the public detector of the benchmark: one reading of each image, and the average of four.

The network is that of YOLOX (https://github.com/Megvii-BaseDetection/YOLOX), written for inference
only. The names of its parts are those of the published weights.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from ..whole_video.video import iou
from .networks import GRAY, MEAN, STD
from .video import Clip, Detections, rows_by_frame

DEPTH, WIDTH = 1.33, 1.25  # of YOLOX-X
STRIDES = 8, 16, 32
LEAST = 0.05  # score of a box that is read
OVERLAP = 0.7  # IoU of the suppression
SIZE = 800, 1440  # height, width
MORE = ((SIZE, True), ((960, 1728), False), ((960, 1728), True))  # size, mirror image
SAME = 0.6  # IoU of a box with its reading in another view
TOGETHER = 2  # images read at once
AHEAD = 6  # batches prepared in advance


class Conv(nn.Module):
    def __init__(self, inside, out, size, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(inside, out, size, stride, (size - 1) // 2, bias=False)
        self.bn = nn.BatchNorm2d(out, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, channels, shortcut):
        super().__init__()
        self.conv1 = Conv(channels, channels, 1)
        self.conv2 = Conv(channels, channels, 3)
        self.shortcut = shortcut

    def forward(self, x):
        y = self.conv2(self.conv1(x))
        return y + x if self.shortcut else y


class CSPLayer(nn.Module):
    def __init__(self, inside, out, count, shortcut=True):
        super().__init__()
        self.conv1 = Conv(inside, out // 2, 1)
        self.conv2 = Conv(inside, out // 2, 1)
        self.conv3 = Conv(out, out, 1)
        self.m = nn.Sequential(*(Bottleneck(out // 2, shortcut) for _ in range(count)))

    def forward(self, x):
        return self.conv3(torch.cat((self.m(self.conv1(x)), self.conv2(x)), 1))


class SpatialPyramid(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = Conv(channels, channels // 2, 1)
        self.m = nn.ModuleList(nn.MaxPool2d(size, 1, size // 2) for size in (5, 9, 13))
        self.conv2 = Conv(channels * 2, channels, 1)

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat([x, *(pool(x) for pool in self.m)], 1))


class Focus(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.conv = Conv(12, out, 3)

    def forward(self, x):
        corners = [x[..., i::2, j::2] for j in (0, 1) for i in (0, 1)]
        return self.conv(torch.cat(corners, 1))


class Darknet(nn.Module):
    def __init__(self):
        super().__init__()
        c, n = int(WIDTH * 64), round(DEPTH * 3)
        self.stem = Focus(c)
        self.dark2 = nn.Sequential(Conv(c, 2 * c, 3, 2), CSPLayer(2 * c, 2 * c, n))
        self.dark3 = nn.Sequential(Conv(2 * c, 4 * c, 3, 2), CSPLayer(4 * c, 4 * c, 3 * n))
        self.dark4 = nn.Sequential(Conv(4 * c, 8 * c, 3, 2), CSPLayer(8 * c, 8 * c, 3 * n))
        self.dark5 = nn.Sequential(
            Conv(8 * c, 16 * c, 3, 2),
            SpatialPyramid(16 * c),
            CSPLayer(16 * c, 16 * c, n, shortcut=False),
        )

    def forward(self, x):
        fine = self.dark3(self.dark2(self.stem(x)))
        middle = self.dark4(fine)
        return fine, middle, self.dark5(middle)


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        a, b, c = (int(WIDTH * channels) for channels in (256, 512, 1024))
        n = round(DEPTH * 3)
        self.backbone = Darknet()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.lateral_conv0 = Conv(c, b, 1)
        self.C3_p4 = CSPLayer(2 * b, b, n, shortcut=False)
        self.reduce_conv1 = Conv(b, a, 1)
        self.C3_p3 = CSPLayer(2 * a, a, n, shortcut=False)
        self.bu_conv2 = Conv(a, a, 3, 2)
        self.C3_n3 = CSPLayer(2 * a, b, n, shortcut=False)
        self.bu_conv1 = Conv(b, b, 3, 2)
        self.C3_n4 = CSPLayer(2 * b, c, n, shortcut=False)

    def forward(self, x):
        fine, middle, coarse = self.backbone(x)
        top = self.lateral_conv0(coarse)
        middle = self.reduce_conv1(self.C3_p4(torch.cat([self.upsample(top), middle], 1)))
        fine = self.C3_p3(torch.cat([self.upsample(middle), fine], 1))
        middle = self.C3_n3(torch.cat([self.bu_conv2(fine), middle], 1))
        coarse = self.C3_n4(torch.cat([self.bu_conv1(middle), top], 1))
        return fine, middle, coarse


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        c = int(WIDTH * 256)

        def two():
            return nn.Sequential(Conv(c, c, 3), Conv(c, c, 3))

        self.stems = nn.ModuleList(Conv(int(WIDTH * x), c, 1) for x in (256, 512, 1024))
        self.cls_convs, self.reg_convs = (nn.ModuleList(two() for _ in STRIDES) for _ in range(2))
        self.cls_preds, self.reg_preds, self.obj_preds = (
            nn.ModuleList(nn.Conv2d(c, out, 1) for _ in STRIDES) for out in (1, 4, 1)
        )

    def forward(self, levels):
        """(images, cells, 6): center, size, objectness and score of the class."""
        out = []
        for k, (x, stride) in enumerate(zip(levels, STRIDES)):
            x = self.stems[k](x)
            box = self.reg_convs[k](x)
            score = self.cls_preds[k](self.cls_convs[k](x)).sigmoid()
            place, sure = self.reg_preds[k](box), self.obj_preds[k](box).sigmoid()
            down, across = (torch.arange(n, device=x.device, dtype=x.dtype) for n in x.shape[2:])
            cells = torch.stack(torch.meshgrid(across, down, indexing="xy"))
            center, size = (place[:, :2] + cells) * stride, torch.exp(place[:, 2:]) * stride
            out.append(torch.cat([center, size, sure, score], 1).flatten(2))
        return torch.cat(out, 2).permute(0, 2, 1)


class YOLOX(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Pyramid()
        self.head = Head()

    def forward(self, x):
        return self.head(self.backbone(x))


def load(path, device="cuda"):
    network = YOLOX()
    saved = torch.load(path, map_location="cpu", weights_only=True)
    network.load_state_dict(saved["model"])
    return network.eval().to(device, torch.half if device != "cpu" else torch.float)


def prepare(image, size=SIZE, mirror=False):
    """The image in the top left corner of the input, and its scale. image: BGR."""
    import cv2

    height, width = image.shape[:2]
    scale = min(size[0] / height, size[1] / width)
    height, width = int(height * scale), int(width * scale)
    out = np.full((*size, 3), GRAY, "u1")
    source = image[:, ::-1] if mirror else image
    out[:height, :width] = cv2.resize(source, (width, height), interpolation=cv2.INTER_LINEAR)
    return out[..., ::-1].transpose(2, 0, 1).copy(), scale


@torch.inference_mode()
def read(network, inputs, scales):
    """Boxes and scores of each image, the best ones first."""
    from torchvision.ops import nms

    weight = next(network.parameters())
    x = torch.from_numpy(np.stack(inputs)).to(weight.device).to(weight.dtype).div_(255)
    mean, std = (torch.tensor(v).view(3, 1, 1).to(weight) for v in (MEAN, STD))
    out = []
    for found, scale in zip(network(x.sub_(mean).div_(std)).float(), scales):
        score = found[:, 4] * found[:, 5]
        kept = score > LEAST
        found, score = found[kept], score[kept]
        half = found[:, 2:4] / 2
        boxes = torch.cat((found[:, :2] - half, found[:, :2] + half), 1)
        order = nms(boxes, score, OVERLAP)
        out.append(((boxes[order] / scale).cpu().numpy(), score[order].cpu().numpy()))
    return out


def _ahead(pool, prepare, items):
    """The prepared items in order, a few of them prepared in advance."""
    waiting = [pool.submit(prepare, item) for item in items[:AHEAD]]
    for k in range(len(items)):
        if k + AHEAD < len(items):
            waiting.append(pool.submit(prepare, items[k + AHEAD]))
        yield waiting.pop(0).result()


def detect(clip: Clip, network) -> Detections:
    frames = list(range(1, clip.last + 1))
    batches = [frames[k : k + TOGETHER] for k in range(0, len(frames), TOGETHER)]
    at, boxes, scores = [], [], []
    with ThreadPoolExecutor(2) as pool:
        ready = _ahead(pool, lambda batch: [prepare(clip.read(f)) for f in batch], batches)
        for batch, inputs in zip(batches, ready):
            for frame, (box, score) in zip(batch, read(network, *zip(*inputs))):
                at.append(np.full(len(box), frame))
                boxes.append(box)
                scores.append(score)
    return Detections(
        np.concatenate(at),
        np.concatenate(boxes).astype(float),
        np.concatenate(scores).astype(float),
    )


def average_views(clip: Clip, detections: Detections, network):
    """The boxes of the detections, each averaged with its readings in three more views of the
    image: its mirror image, and both at a larger size."""
    rows, boxes = rows_by_frame(detections.frames), detections.boxes
    total, count = boxes.copy(), np.ones(len(boxes))
    frames = sorted(rows)

    def views(frame):
        image = clip.read(frame)
        return [prepare(image, *view) for view in MORE]

    with ThreadPoolExecutor(3) as pool:
        for frame, inputs in zip(frames, _ahead(pool, views, frames)):
            own = rows[frame]
            for (_, mirror), (view, scale) in zip(MORE, inputs):
                found = read(network, [view], [scale])[0][0].astype(float)
                if mirror:
                    found = found[:, [2, 1, 0, 3]] * [-1, 1, -1, 1] + [clip.width, 0] * 2
                if not len(found):
                    continue
                overlap = iou(boxes[own], found)
                i, j = linear_sum_assignment(-overlap)
                same = overlap[i, j] >= SAME
                total[own[i[same]]] += found[j[same]]
                count[own[i[same]]] += 1
    return total / count[:, None]
