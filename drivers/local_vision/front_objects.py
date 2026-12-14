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
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    lights = [(u, v, w, h, area) for (x, y, w, h, area), (u, v) in zip(stats[1:], centers[1:])
              if area >= 3 and w < .18 * width and h < .28 * height]
    # A passing red car can touch a lamp in the image. Separate the bright
    # cores of a broad red region before checking the three-lamp geometry.
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 25 or w < max(8, 1.5 * h):
            continue
        region = labels[y:y+h, x:x+w] == label
        radiance = red[y:y+h, x:x+w]
        core = region & (radiance >= np.quantile(radiance[region], .75))
        _, _, parts, midpoints = cv2.connectedComponentsWithStats(core.astype(np.uint8))
        peaks = [(x+u, y+v, pw, ph, pa)
                 for (_, _, pw, ph, pa), (u, v) in zip(parts[1:], midpoints[1:])
                 if pa >= 3 and pw < .55*w and ph < .28*height]
        if sum(pa >= 2 for _, _, _, _, pa in parts[1:]) >= 2:
            lights.extend(peaks)
    # The high stop lamp can occupy a single antialiased row. Use a lower
    # threshold for that horizontal strip only. Both outer lamps still have
    # to be resolved at the higher contrast above.
    dim = (red > 78) & (red > green + 31) & (red > blue + 32)
    _, _, strips, strip_centers = cv2.connectedComponentsWithStats(dim.astype(np.uint8))
    high_lights = lights + [(u, v, w, h, a) for (_, _, w, h, a), (u, v) in zip(strips[1:], strip_centers[1:])
                            if a >= 3 and 1.5*h <= w < .18*width]
    red_excess = red - np.maximum(green, blue)

    def lamp_contrast(light):
        u, v, w, h, _ = light
        rx, ry = max(2, round(w/2 + .5)), max(2, round(h/2 + .5))
        x, y = round(u), round(v)
        left, right = max(0, x-rx), min(width, x+rx+1)
        top, bottom = max(0, y-ry), min(height, y+ry+1)
        ring = np.concatenate((
            red_excess[max(0, top-2):top, left:right].ravel(),
            red_excess[bottom:bottom+2, left:right].ravel(),
            red_excess[top:bottom, max(0, left-2):left].ravel(),
            red_excess[top:bottom, right:right+2].ravel(),
        ))
        return np.quantile(red_excess[top:bottom, left:right], .9) - np.quantile(ring, .75)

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
        # A pair of tiny, unrelated lamps in adjacent lanes can enclose
        # another vehicle's high stop light. Check the size and orientation
        # of both outer lenses relative to their separation.
        if max(left[2], right[2], left[3], right[3]) > .37 * span:
            continue
        if span > .15 * width:
            if min(max(lamp[2], lamp[3]) for lamp in (left, right)) < .105 * span:
                continue
            if min(left[2], right[2]) < .4 * max(left[2], right[2]):
                continue
            if (left[2] > 1.4 * left[3] and right[3] > right[2]) or (
                    right[2] > 1.4 * right[3] and left[3] > left[2]):
                continue
        high = next((c for c in high_lights if abs(c[0]-mid) < .11*span and .10*span < row-c[1] < .68*span
                     and c[2] >= 1.5*c[3] and .06*span < c[2] < .38*span), None)
        if high is None:
            continue
        # A red hood and a red roof can yield three geometric components.
        # An illuminated lamp has a bright red core distinct from its housing.
        if lamp_contrast(high) < 30 or min(lamp_contrast(left), lamp_contrast(right)) < 23:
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
        alignment = (abs(high[0] - mid) + abs(right[1] - left[1])) / span
        face = dict(imageBox=box, gapM=round(gap, 2), rightM=round(float(lateral), 2),
                    kind="truck" if row-high[1] > .36*span else "car")
        faces.append((alignment, high[:2], face))
    # A high lamp belongs to one rear face. Prefer the symmetric pair when
    # neighbouring red bodywork also produced a bright component.
    accepted = []
    for _, center, face in sorted(faces, key=lambda item: item[0]):
        if all(math.dist(center, prior) > 3 for prior, _ in accepted):
            accepted.append((center, face))
    return [face for _, face in accepted]


class RearFaceTracker:
    """Track the last measured rear panel through a short release of the brake."""

    def __init__(self):
        self.anchor = None

    def update(self, image, spec, faces, now):
        if faces:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face = min(faces, key=lambda f: f["gapM"])
            x, y, w, h = (int(round(v)) for v in face["imageBox"])
            patch = gray[y:y+h, x:x+w]
            self.anchor = (now, patch.copy(), x, y, face) if min(patch.shape) >= 12 and patch.std() > 9 else None
            return None
        if self.anchor is None:
            return None
        then, patch, x, y, face = self.anchor
        if now - then > 1.6:
            self.anchor = None
            return None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        h, w = patch.shape
        left, top = max(0, x-w//2), max(0, y-h//2)
        search = gray[top:min(height, y+h+h//2), left:min(width, x+w+w//2)]
        best = None
        for scale in (.75, .82, .90, .96, 1., 1.05, 1.12, 1.22, 1.34):
            sw, sh = round(scale*w), round(scale*h)
            if sw > search.shape[1] or sh > search.shape[0]:
                continue
            template = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_LINEAR)
            scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
            if best is None or score > best[0]:
                best = score, left+dx, top+dy, sw, sh
        if best is None or best[0] < .84:
            return None
        score, bx, by, bw, bh = best
        mx, _, mz = spec["position"]
        focal = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
        depth = (face["gapM"] + 2.33 - mz) * w / bw
        side = (bx + bw/2 - width/2) * depth / focal - mx
        if abs(side) > 1.95:
            return None
        return dict(imageBox=[bx, by, bw, bh], gapM=round(max(0., depth+mz-2.33), 2),
                    rightM=round(float(side), 2), kind=face["kind"], similarity=round(score, 3))


class FrontObjects:
    def __init__(self):
        path = hf_hub_download(DETECTOR, "object_detection_yolox_2022nov.onnx", revision=DETECTOR_REVISION)
        from .camera_runtime import fast_camera
        self.batched = fast_camera()
        if self.batched:
            from .mlx_detector import Detector
            self.net = Detector(path)
        else:
            self.net = cv2.dnn.readNet(path)
        grids, strides = [], []
        for stride in (8, 16, 32):
            y, x = np.mgrid[: 640 // stride, : 640 // stride]
            grids.append(np.column_stack((x.ravel(), y.ravel())))
            strides.append(np.full(x.size, stride))
        self.grid, self.stride = np.vstack(grids), np.concatenate(strides)

    def boxes(self, board):
        """Decode one camera board for the navigation-only worker."""
        if self.batched:
            return self._decode(self.net(board[None])[0])
        self.net.setInput(cv2.dnn.blobFromImage(board, swapRB=True))
        rows = self.net.forward()[0]
        return self._decode(rows)

    def _decode(self, rows):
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
        front = ("front-main", "front-wide")
        boards = np.full((3, 640, 640, 3), 114, np.uint8)
        for i, name in enumerate(front):
            boards[i, :360] = cv2.resize(cameras[name], (640, 360))
        names = [name for name in cameras if name not in front]
        for i, name in enumerate(names):
            x, y = (i % 2) * 320, (i // 2) * 200
            boards[2, y : y + 180, x : x + 320] = cameras[name]

        if self.batched:
            boxes = [self._decode(rows) for rows in self.net(boards)]
        else:
            boxes = [self.boxes(board) for board in boards]
        results = {name: [] for name in (*front, *names)}
        for i, name in enumerate(front):
            results[name] = [
                (box, label, score)
                for box, label, score in boxes[i]
                if 0 <= box[1] + box[3] / 2 < 360
            ]
        for (x, y, w, h), label, score in boxes[2]:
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
