"""Detect road users in front-camera RGB, then estimate bumper range from their image boxes."""

import math

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

DETECTOR = "opencv/object_detection_yolox"
DETECTOR_REVISION = "78c368f74ce73ee28fc7a1be418a598c71b58b52"
CLASSES = {0: "pedestrian", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def tail_lamp_gap(image, focal, horizon):
    """Range to an in-path pair of tail lamps from their angular separation."""
    b, g, r = cv2.split(image.astype(np.int16))
    red = ((r > 85) & (r - g > 42) & (r - b > 36)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(red)
    lamps = [
        (cx, cy, w, h)
        for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:])
        if area >= 4 and 1 <= h <= 95 and 2 <= w <= 90 and 0.25 < w / h < 7 and cy > horizon - 6
    ]
    nearest = None
    for i, (x, y, w, h) in enumerate(lamps):
        for u, v, ww, hh in lamps[i + 1 :]:
            span = abs(x - u)
            if not (
                min(w, ww) > 0.44 * max(w, ww)
                and min(h, hh) > 0.45 * max(h, hh)
                and 2.8 * max(w, ww) < span < 38 * min(w, ww)
                and abs(y - v) < max(3, 0.055 * span)
            ):
                continue
            depth = focal * 1.55 / span
            height = 1.36 - ((y + v) / 2 - horizon) * depth / focal
            offset = ((x + u) / 2 - 320) * depth / focal
            if 1.3 < depth < 26 and 0.40 < height < 1.35 and abs(offset) < 1.12:
                gap = max(0.0, depth - 1.67)
                nearest = gap if nearest is None else min(nearest, gap)
    return None if nearest is None else round(nearest, 2)


class FrontObjects:
    def __init__(self):
        path = hf_hub_download(DETECTOR, "object_detection_yolox_2022nov.onnx", revision=DETECTOR_REVISION)
        self.net = cv2.dnn.readNet(path)
        grids, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.mgrid[: 640 // stride, : 640 // stride]
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.append(np.full(x.size, stride))
        self.grid, self.stride = np.vstack(grids), np.concatenate(strides)

    def detect(self, front, *, wide=False):
        front = cv2.resize(front, (640, 360)) if wide else front
        focal = 320 / math.tan(math.radians(60 if wide else 25))
        horizon = 180 - focal * math.tan(math.radians(2 if wide else 1.5))
        lamp_gap = tail_lamp_gap(front, focal, horizon)
        board = np.full((640, 640, 3), 114, np.uint8)
        board[:360] = front
        self.net.setInput(cv2.dnn.blobFromImage(board, swapRB=True))
        rows = self.net.forward()[0]
        labels = rows[:, 5:].argmax(axis=1)
        scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + labels]
        selected = np.flatnonzero((scores > 0.24) & np.isin(labels, [*CLASSES, 9]))
        if not selected.size:
            return [], None, lamp_gap
        stride = self.stride[selected, None]
        centers = (rows[selected, :2] + self.grid[selected]) * stride
        sizes = np.exp(rows[selected, 2:4]) * stride
        boxes = np.column_stack((centers - sizes / 2, sizes)).tolist()
        # A single simulated body often scores as both a bus and a truck.
        # Keep one box per road user before estimating headway.
        keep = cv2.dnn.NMSBoxes(boxes, scores[selected].tolist(), 0.24, 0.45)
        objects, signals = [], []
        for j in keep:
            x, y, w, h = boxes[j]
            k = selected[j]
            if labels[k] == 9:
                if 0 < y + h / 2 < horizon and 0 < x + w / 2 < 640:
                    x0, x1 = max(0, int(x)), min(640, int(x + w + 1))
                    y0, y1 = max(0, int(y)), min(360, int(y + h + 1))
                    crop = front[y0:y1, x0:x1]
                    if crop.size:
                        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                        hue, sat, light = cv2.split(hsv)
                        active = (sat > 112) & (light > 95)
                        votes = {
                            "red": np.sum(active & ((hue < 9) | (hue > 172))),
                            "amber": np.sum(active & (hue >= 9) & (hue < 34)),
                            "green": np.sum(active & (hue >= 34) & (hue <= 90)),
                        }
                        aspect = max(votes, key=votes.get)
                        if votes[aspect] >= 2 and votes[aspect] >= 0.70 * sum(votes.values()):
                            signals.append(dict(aspect=aspect, confidence=round(float(scores[k]), 3)))
                continue
            if y + h <= horizon or y >= 360 or w < 4 or h < 5:
                continue
            depth = focal * 1.36 / max(1.0, min(359.0, y + h) - horizon)
            if labels[k] in (2, 5, 7):
                depth = min(depth, focal * (2.3 if labels[k] != 2 else 2.0) / w)
            offset = (x + w / 2 - 320) * depth / focal
            if depth <= 65:
                objects.append(
                    dict(
                        kind=CLASSES[labels[k]],
                        gapM=round(max(0.0, depth - 1.67), 2),
                        rightM=round(offset, 2),
                        inPath=bool(abs(offset) < 1.05 + min(0.95, w * depth / focal * 0.4)),
                        confidence=round(float(scores[k]), 3),
                    )
                )
        # Conflicting visible heads cannot establish which phase serves our lane.
        signal = (
            max(signals, key=lambda obj: obj["confidence"])
            if signals and len({o["aspect"] for o in signals}) == 1
            else None
        )
        return sorted(objects, key=lambda obj: obj["gapM"]), signal, lamp_gap
