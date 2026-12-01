"""Detect road users in front-camera RGB, then estimate bumper range from their image boxes."""

import math

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

DETECTOR = "opencv/object_detection_yolox"
DETECTOR_REVISION = "78c368f74ce73ee28fc7a1be418a598c71b58b52"
CLASSES = {0: "pedestrian", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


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
        board = np.full((640, 640, 3), 114, np.uint8)
        board[:360] = front
        self.net.setInput(cv2.dnn.blobFromImage(board, swapRB=True))
        rows = self.net.forward()[0]
        labels = rows[:, 5:].argmax(axis=1)
        scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + labels]
        selected = np.flatnonzero((scores > 0.24) & np.isin(labels, [*CLASSES, 9]))
        if not selected.size:
            return [], None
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
            center = x + w / 2
            # A clipped, side-on vehicle can fill the wide image from its edge.
            # Its long visible flank does not measure its rear width. Use contact
            # with the road for lateral position; use width only for frontal boxes.
            ground_offset = (center - 320) * depth / focal
            frontal = abs(center - 320) < focal * math.tan(math.radians(24))
            if labels[k] in (2, 5, 7) and frontal and x > 1 and x + w < 639:
                depth = min(depth, focal * (2.3 if labels[k] != 2 else 2.0) / w)
            offset = (center - 320) * depth / focal if frontal else ground_offset
            crosses_axis = x + 0.08 * w < 320 < x + 0.92 * w
            clipped_side = (x < 2 or x + w > 638) and not crosses_axis
            in_path = abs(offset) < 1.05 + min(0.95, w * depth / focal * 0.4)
            if clipped_side and abs(offset) > 1.0:
                in_path = False
            if wide:
                in_path = (
                    in_path
                    and frontal
                    and (abs(center - 320) < 0.13 * focal or x + 0.08 * w < 320 < x + 0.92 * w)
                )
            if depth <= 65:
                objects.append(
                    dict(
                        kind=CLASSES[labels[k]],
                        gapM=round(max(0.0, depth - 1.67), 2),
                        rightM=round(offset, 2),
                        inPath=bool(in_path),
                        clippedSide=bool(clipped_side),
                        confidence=round(float(scores[k]), 3),
                    )
                )
        # Conflicting visible heads cannot establish which phase serves our lane.
        signal = (
            max(signals, key=lambda obj: obj["confidence"])
            if signals and len({o["aspect"] for o in signals}) == 1
            else None
        )
        return sorted(objects, key=lambda obj: obj["gapM"]), signal
