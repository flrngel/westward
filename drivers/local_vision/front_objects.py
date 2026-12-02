"""Run YOLOX on synchronized RGB views and estimate forward headway."""

import math
from itertools import combinations

import cv2
import numpy as np
from huggingface_hub import hf_hub_download

DETECTOR = "opencv/object_detection_yolox"
DETECTOR_REVISION = "78c368f74ce73ee28fc7a1be418a598c71b58b52"
CLASSES = {
    0: "pedestrian",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def close_brake_faces(image, spec):
    """Measure a braking rear face from two outer lamps and a high centre lamp."""
    height, width = image.shape[:2]
    blue, green, red = cv2.split(image.astype(np.int16))
    mask = (red > 107) & (red > green + 42) & (red > blue + 48)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    lights = [(u, v, w, h, area) for (x, y, w, h, area), (u, v) in zip(stats[1:], centers[1:])
              if area >= 3 and w < .18 * width and h < .28 * height]
    focal = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    faces = []
    for a, b in combinations(lights, 2):
        left, right = sorted((a, b))
        span = right[0] - left[0]
        mid, row = (right[0] + left[0]) / 2, (right[1] + left[1]) / 2
        if span < .045 * width or abs(right[1] - left[1]) > .08 * span or row < .39 * height:
            continue
        if min(left[4], right[4]) < .28 * max(left[4], right[4]):
            continue
        if max(left[2], right[2], left[3], right[3]) > .27 * span:
            continue
        high = next((c for c in lights if abs(c[0]-mid) < .11*span and .10*span < row-c[1] < .68*span
                     and c[2] >= 1.5*c[3] and .06*span < c[2] < .38*span), None)
        if high is None:
            continue
        # Confirm that the two lamps sit on the same panel. Independent red
        # lights in adjacent lanes do not describe the width of a single car.
        ys = np.rint(np.linspace(high[1] + .25*(row-high[1]), row, 5)).astype(int)
        panels = [image[ys, round(mid + offset*span)].astype(int) for offset in (-.25, .25)]
        if np.median(np.max(abs(panels[0]-panels[1]), axis=1)) > 30:
            continue
        # Lower-bound range uses the inner end of normal outer-lamp spacing.
        # Test the whole rear face against the ego width even off the optical axis.
        depth = focal * 1.55 / span
        mx, _, mz = spec["position"]
        lateral = (mid - width/2) * depth/focal - mx
        gap = max(0.0, depth + mz - 2.33)
        if gap > 13 or abs(lateral) > 1.95:
            continue
        x0, x1 = max(0., left[0]-.08*span), min(width, right[0]+.08*span)
        y0, y1 = max(0., high[1]-.14*span), min(height, row+.43*span)
        box = [round(float(v), 2) for v in (x0, y0, x1-x0, y1-y0)]
        faces.append(dict(imageBox=box, gapM=round(gap, 2), rightM=round(float(lateral), 2),
                          kind="truck" if row-high[1] > .36*span else "car"))
    return faces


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

    def _boxes(self, board):
        self.net.setInput(cv2.dnn.blobFromImage(board, swapRB=True))
        rows = self.net.forward()[0]
        labels = rows[:, 5:].argmax(axis=1)
        scores = rows[:, 4] * rows[np.arange(len(rows)), 5 + labels]
        selected = np.flatnonzero((scores > 0.24) & np.isin(labels, [*CLASSES, 9]))
        if not selected.size:
            return []
        stride = self.stride[selected, None]
        centers = (rows[selected, :2] + self.grid[selected]) * stride
        sizes = np.exp(rows[selected, 2:4]) * stride
        boxes = np.column_stack((centers - sizes / 2, sizes)).tolist()
        # A single simulated body often scores as both a bus and a truck.
        # Keep one box per road user before estimating headway.
        keep = cv2.dnn.NMSBoxes(boxes, scores[selected].tolist(), 0.24, 0.45)
        return [(boxes[j], int(labels[selected[j]]), float(scores[selected[j]])) for j in keep]

    def detect_views(self, cameras):
        """Keep main/wide detail. Six other native 320x180 views fit in one inference."""
        results = {}
        for name in ("front-main", "front-wide"):
            image = cv2.resize(cameras[name], (640, 360))
            board = np.full((640, 640, 3), 114, np.uint8)
            board[:360] = image
            results[name] = [
                (box, label, score)
                for box, label, score in self._boxes(board)
                if 0 <= box[1] + box[3] / 2 < 360
            ]
        names = [name for name in cameras if name not in results]
        board = np.full((640, 640, 3), 114, np.uint8)
        for i, name in enumerate(names):
            x, y = (i % 2) * 320, (i // 2) * 200
            board[y : y + 180, x : x + 320] = cameras[name]
            results[name] = []
        for (x, y, w, h), label, score in self._boxes(board):
            cx, cy = x + w / 2, y + h / 2
            if not (0 <= cx < 640 and 0 <= cy < 580 and cy % 200 < 180):
                continue
            col, row = int(cx // 320), int(cy // 200)
            x -= col * 320
            y -= row * 200
            x1, y1 = max(0.0, x), max(0.0, y)
            bw, bh = min(320.0, x + w) - x1, min(180.0, y + h) - y1
            if bw * bh >= 0.85 * w * h:
                results[names[row * 2 + col]].append(((x1, y1, bw, bh), label, score))
        return results

    def forward_ranges(self, front, boxes, *, wide=False):
        front = cv2.resize(front, (640, 360)) if wide else front
        focal = 320 / math.tan(math.radians(60 if wide else 25))
        horizon = 180 - focal * math.tan(math.radians(2 if wide else 1.5))
        objects = []
        for (x, y, w, h), label, score in boxes:
            if label == 9:
                continue
            if y + h <= horizon or y >= 360 or w < 4 or h < 5:
                continue
            depth = focal * 1.36 / max(1.0, min(359.0, y + h) - horizon)
            center = x + w / 2
            # A clipped, side-on vehicle can fill the wide image from its edge.
            # Its long visible flank does not measure its rear width. Use contact
            # with the road for lateral position. The apparent width of a
            # partly side-on body can shorten longitudinal headway, but must
            # not pull a neighboring vehicle sideways into our lane.
            ground_offset = (center - 320) * depth / focal
            frontal = abs(center - 320) < focal * math.tan(math.radians(24))
            # YOLO can place a clipped silhouette a few pixels inside its
            # 640-pixel input. Its apparent width is a lower bound there.
            at_edge = min(x, 640 - x - w) < 6.4
            if label in (2, 5, 7) and frontal and not at_edge:
                depth = min(depth, focal * (2.3 if label != 2 else 2.0) / w)
            offset = ground_offset
            crosses_axis = x + 0.08 * w < 320 < x + 0.92 * w
            clipped_side = at_edge and not crosses_axis
            in_path = crosses_axis or abs(offset) < 1.05 + min(0.95, w * depth / focal * 0.4)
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
                        kind=CLASSES[label],
                        imageBox=[round(float(v) / 2, 2) for v in (x, y, w, h)],
                        gapM=round(max(0.0, depth - 1.67), 2),
                        rightM=round(offset, 2),
                        inPath=bool(in_path),
                        clippedSide=bool(clipped_side),
                        confidence=round(score, 3),
                    )
                )
        return sorted(objects, key=lambda obj: obj["gapM"])
