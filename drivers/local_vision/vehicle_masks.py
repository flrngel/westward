"""Use independent image semantics to split foreground vehicles from the skyline."""

import math

import cv2
import numpy as np


def phantom_windshield(box, label, score, segments, boxes):
    """Reject a single weak car box spanning the windshield when three lenses see road through it."""
    x, y, w, h = box  # front-main detector uses a 640 x 360 image
    if (label != 2 or score >= 0.55 or x > 32 or x + w < 608 or y > 108 or y + h < 306):
        return False
    for view in ("front-main", "front-wide", "front-narrow"):
        if view not in segments:
            return False
        if view != "front-main":
            width = 640 if view == "front-wide" else 320
            if any(kind in (2, 5, 7) and left < width * .55 and left + span > width * .45
                   and span > width * .18 for (left, _, span, _), kind, _ in boxes[view]):
                return False
        _, ids, confidence = segments[view]
        rows, cols = ids.shape
        center = np.s_[int(.55 * rows):int(.85 * rows), int(.39 * cols):int(.61 * cols)]
        # Positive pavement evidence is required. An uncertain mask or a
        # visible road user in the central patch keeps the original detection.
        if ((ids[center] >= 11).any() or ((ids[center] == 0) & (confidence[center] >= .8)).mean() < .93
                or np.isin(ids, (13, 14, 15, 16)).mean() > .025):
            return False
    return True


def vegetation_in_other_lenses(group, semantic, rig):
    """Verify an oversized single-person detection against the other forward focal lengths."""
    if group["kind"] != "pedestrian" or len(group["boxes"]) != 1 or not semantic:
        return False
    source, (box, _) = next(iter(group["boxes"].items()))
    forward = ("front-wide", "front-main", "front-narrow")
    if source not in forward or any(name not in semantic for name in forward):
        return False
    spec = rig[source]
    x, y, width, height = box
    if y + height > 176:
        return False  # The feet and therefore the ground range are unobservable.
    focal = 160 / math.tan(math.radians(spec["hfov"] / 2))
    pitch = math.radians(spec["pitch"])
    depth = (group["p"][1] - spec["position"][2]) * math.cos(pitch) - spec["position"][1] * math.sin(pitch)
    if depth < 8 or width * depth / focal < 1.35 or height * depth / focal < 2.45:
        return False
    # These cameras have the same forward axis but different positions, pitch
    # and optics. Transfer an interior patch in metres at the measured range.
    u, v = np.meshgrid(
        np.linspace(x + 0.16 * width, x + 0.84 * width, 9),
        np.linspace(y + 0.10 * height, y + 0.88 * height, 13),
    )
    up = (90 - v) * depth / focal
    right = (u - 160) * depth / focal - spec["position"][0]
    vertical = depth * math.sin(pitch) + up * math.cos(pitch) + spec["position"][1]
    ahead = depth * math.cos(pitch) - up * math.sin(pitch) + spec["position"][2]
    for name in forward:
        if name == source:
            continue
        other = rig[name]
        tilt = math.radians(other["pitch"])
        f = 160 / math.tan(math.radians(other["hfov"] / 2))
        z, h = ahead - other["position"][2], vertical - other["position"][1]
        distance = z * math.cos(tilt) + h * math.sin(tilt)
        col = np.rint(160 + f * (right + other["position"][0]) / distance).astype(int)
        row = np.rint(90 - f * (h * math.cos(tilt) - z * math.sin(tilt)) / distance).astype(int)
        if col.min() < 0 or col.max() >= 320 or row.min() < 0 or row.max() >= 180:
            return False
        if np.ptp(col) < 4 or np.ptp(row) < 6:
            return False
        classes = semantic[name][row, col]
        if np.mean(classes == 8) < 0.63 or np.mean(np.isin(classes, [11, 12, 17, 18])) > 0.05:
            return False
    return True


def paint_color(cameras, semantic, boxes):
    """Representative visible body paint. Ignore glazing, signal lamps and background."""
    for name, (box, score) in sorted(
        boxes.items(), key=lambda item: -item[1][0][2] * item[1][0][3] * item[1][1]
    ):
        x, y, w, h = box
        x0, x1 = int(max(0, x + w * 0.1)), int(min(320, x + w * 0.9))
        y0, y1 = int(max(0, y + h * 0.32)), int(min(180, y + h * 0.85))
        if x1 - x0 < 4 or y1 - y0 < 3:
            continue
        crop = semantic[name][y0:y1, x0:x1]
        rgb = cv2.resize(cameras[name], (320, 180))[y0:y1, x0:x1, ::-1]
        pixels = rgb[(crop >= 13) & (crop <= 16)]
        if len(pixels) < 12:
            continue
        px = pixels.astype(int)
        ok = (px.max(1) > 47) & ~(
            (px[:, 0] > 143) & (px[:, 0] - px[:, 1] > 75) & (px[:, 0] - px[:, 2] > 75)
        )
        px = px[ok]
        if len(px) < 10:
            continue
        codes = (px[:, 0] // 24) * 121 + (px[:, 1] // 24) * 11 + px[:, 2] // 24
        chosen = np.bincount(codes).argmax()
        return np.median(px[codes == chosen], axis=0).astype(int).tolist()
    return None


def double_yellow_through_box(image, road):
    """Resolve two parallel yellow stripes on the pavement inside a detection."""
    blue, green, red = cv2.split(image.astype(np.int16))
    yellow = road & (red > 145) & (green > 115) & (green - blue > 34) & (red - blue > 42) & (red - green < 85)
    height, width = yellow.shape
    midpoints = []
    for y in range(height // 2, height, 4):
        edges = np.flatnonzero(np.diff(np.pad(yellow[y].astype(np.int8), (1, 1))))
        runs = [
            (start, end) for start, end in edges.reshape(-1, 2)
            if start > 0 and end < width and 2 <= end - start < 0.15 * width
        ]
        for (left, inner_left), (inner_right, right) in zip(runs, runs[1:]):
            first, second = inner_left - left, right - inner_right
            thickness, gap = (first + second) / 2, inner_right - inner_left
            if 0.5 < first / second < 2 and 0.3 * thickness < gap < 2.5 * thickness and road[y, inner_left:inner_right].all():
                midpoints.append((y, (left + right) / 2))
                break
    if len(midpoints) < 6:
        return False
    rows, cols = np.asarray(midpoints).T
    fit = np.polyfit(rows, cols, 1)
    return np.ptp(rows) > 0.23 * height and np.quantile(abs(cols - np.polyval(fit, rows)), 0.85) < 2


def visible_lower_corners(rgb, semantic, road_labels, rect, road_class):
    """Recover asphalt below an oblique sedan, using its silhouette and the road under the box."""
    x, y, right, bottom = rect
    h, w = bottom - y, right - x
    if w < 48 or h < 26 or bottom + 5 >= road_labels.shape[0]:
        return None
    vehicle = np.isin(semantic[y:bottom, x:right], (13, 14, 15, 16))
    if vehicle.mean() < 0.28 or vehicle.sum(axis=0).max() < 0.55 * h:
        return None
    # Keep a margin under the lowest observed body or wheel in neighboring
    # columns. An incomplete silhouette never clears the middle of the car.
    row = np.arange(h)[:, None]
    floor = np.where(vehicle, row, -1).max(axis=0).astype(np.float32)[None]
    floor = cv2.dilate(floor, np.ones((1, 9), np.uint8)) + max(4, 0.08 * h)
    corner = np.minimum(np.arange(w), np.arange(w)[::-1]) < 0.31 * w
    # Every released pixel must connect down its column to high-confidence
    # asphalt outside the detection with matching colour and visible texture.
    anchor = rgb[bottom:bottom + 5, x:right].astype(np.int16)
    anchor_road = (semantic[bottom:bottom + 5, x:right] == 0).all(axis=0)
    textured = np.ptp(anchor, axis=0).max(axis=1) >= 5
    asphalt = np.median(anchor, axis=0)
    patch = rgb[y:bottom, x:right]
    color_match = np.max(np.abs(patch - asphalt), axis=2) <= 24
    road = (road_labels[y:bottom, x:right] == road_class) & color_match
    continuous = np.logical_and.accumulate(road[::-1], axis=0)[::-1]
    return corner & anchor_road & textured & (row > floor) & continuous


def refine_vehicles(boxes, labels, name, *, camera=None, all_boxes=None):
    height, width = labels.shape
    scale = width / (640 if name in ("front-main", "front-wide") else 320)
    motors, others = [], []
    for box, label, score in boxes:
        if label not in (2, 5, 7):
            others.append((box, label, score))
            continue
        x, y, w, h = np.array(box) * scale
        lo = np.maximum(0, np.floor([x, y]).astype(int))
        hi = np.minimum([width, height], np.ceil([x + w, y + h]).astype(int))
        left, top = lo
        right, bottom = hi
        if right - left < 5 or bottom - top < 5:
            motors.append((score, box, label, score))
            continue
        roi = labels[top:bottom, left:right]
        vehicle = (roi >= 13) & (roi <= 16)
        # Wide-angle detections sometimes enclose several cars and the entire
        # facade above them. Keep the separately resolved cars. A single large
        # foreground vehicle can also be poorly segmented, so require positive
        # background evidence and a second, contained image detection.
        if (right - left) * (bottom - top) > width * height * 0.10 and vehicle.mean() < 0.10:
            upper = roi[: max(1, int(roi.shape[0] * 0.55))]
            background = np.isin(upper, [2, 7, 8, 10]).mean()
            if background > 0.65:
                if (
                    name == "front-wide" and label in (5, 7) and camera is not None and all_boxes
                    and min(left, width - right) < 5 and height - bottom < 5
                    and vehicle.mean() < 0.025 and np.mean(upper == 2) > 0.25 and np.mean(upper == 10) > 0.10
                ):
                    side = "left" if left < width - right else "right"
                    # The near car still has its own detections. An opaque
                    # bus cannot cover two visible lane stripes and a facade.
                    beside = all(
                        any(kind == 2 and conf >= 0.30 and w > 100 and h > 70 and y + h > 150
                            for (_, y, w, h), kind, conf in all_boxes.get(f"{side}-{view}", ()))
                        for view in ("pillar", "repeater")
                    )
                    if beside and double_yellow_through_box(camera[top:bottom, left:right], roi == 0):
                        continue
                contains_car = False
                for other, other_label, confidence in boxes:
                    if other_label not in (2, 5, 7) or confidence < 0.35:
                        continue
                    ox, oy, ow, oh = np.asarray(other) * scale
                    if (
                        ow * oh < 0.45 * roi.size
                        and left <= ox + ow / 2 <= right
                        and top + 0.6 * roi.shape[0] <= oy + oh / 2 <= bottom
                        and min(right, ox + ow) - max(left, ox) >= 0.8 * ow
                    ):
                        contains_car = True
                        break
                if contains_car:
                    continue
        revised = False
        if vehicle.sum() >= max(18, roi.size * 0.08):
            # Only contract an implausibly large detector edge when the
            # segmenter positively identifies the intervening background.
            py, px = np.nonzero(vehicle)
            x0, x1 = np.quantile(px, [0.015, 0.985])
            y0, y1 = np.quantile(py, [0.015, 0.985])
            bg = np.isin(roi, [0, 1, 2, 3, 4, 8, 9, 10])
            # A car below a facade can acquire a detector box extending up to
            # the skyline. Preserve wheel contact and lateral bearings: the
            # segmenter can mistake a large red van side panel for a wall.
            trim = int(y0)
            clipped_flank = (
                min(left, width - right) < width * 0.02
                and (top < height * 0.04 or (name == "front-wide" and bottom - top > height * 0.45))
                and bottom > height * 0.78
            )
            if (
                x1 - x0 > 0.35 * (right - left)
                and y1 - y0 > 0.22 * (bottom - top)
                and trim > max(4, 0.19 * (bottom - top))
                and bg[:trim].mean() > 0.80
                # The windows of an edge-filling bus are often labelled as
                # a facade. Crop that silhouette only for positively seen sky.
                and (not clipped_flank or (roi[:trim] == 10).mean() > 0.85)
            ):
                revised = True
                new_top = top + trim - 2
                box = tuple(float(v) / scale for v in (x, new_top, w, y + h - new_top))
        motors.append((score * (0.70 if revised else 1.0), box, label, score))
    if name.endswith(("pillar", "repeater")):
        # A nearby vehicle can fill an edge camera and lose its detector box.
        # Recover the visible flank from a large connected motor silhouette.
        # The windows of an edge-filling bus can be labelled as rail stock.
        # Use the connected silhouette only when road-vehicle pixels also
        # cover a substantial part of it; rail pixels cannot create a track.
        vehicle = (labels >= 13) & (labels <= 16)
        _, parts, stats, _ = cv2.connectedComponentsWithStats(vehicle.astype(np.uint8))
        for index, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if (
                area < width * height * 0.055 or area < w * h * 0.55
                or y + h < height * 0.68 or h < height * 0.30
                or min(x, width - x - w) > 2
            ):
                continue
            if any(
                min(x + w, bx + bw) - max(x, bx) > 0.45 * min(w, bw)
                and min(y + h, by + bh) - max(y, by) > 0.45 * min(h, bh)
                for _, (bx, by, bw, bh), _, _ in motors
            ):
                continue
            counts = np.bincount(labels[parts == index], minlength=17)[13:16]
            if counts.sum() < 0.35 * area:
                continue
            kind = 13 + counts.argmax()
            motors.append((0.60, tuple(map(float, (x, y, w, h))), {13: 2, 14: 7, 15: 5}[kind], 0.60))
    if motors:
        # A large false bus box can surround a separately detected sedan.
        # Once their silhouettes agree, keep the original tighter detection.
        keep = cv2.dnn.NMSBoxes([m[1] for m in motors], [float(m[0]) for m in motors], 0.0, 0.49)
        others.extend(tuple(motors[i][1:]) for i in keep)
    return others
