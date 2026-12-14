"""Reconstruct the local road surface from RGB and relate moving agents to a route."""

import math

import cv2
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from .surround_scene import RIG, ground_point, refine_passing_cars, refine_wide_roofs, remove_background_roofs
from .lane_paint import camera_markings
from .vehicle_masks import phantom_windshield, refine_vehicles, visible_lower_corners

SURFACE_MODEL = "Xenova/segformer-b0-finetuned-cityscapes-1024-1024"
SURFACE_REVISION = "64e537ca2bf6bf2afc13727ee6bb61cfca9e1048"
CELL = 0.30
X = (np.arange(96) - 47.5) * CELL
Z = (111.5 - np.arange(144)) * CELL
XX, ZZ = np.meshgrid(X, Z)
UNKNOWN, ROAD, WALK, OCCLUDED, WHITE, YELLOW, CROSSWALK = range(7)
CODES = "?asowyc"
GROUND = (ROAD, WHITE, YELLOW, CROSSWALK)
NAMES = tuple(RIG)


def ground_pixels(name):
    """Inverse of the renderer's calibrated pinhole projection; positive X is ego-right."""
    mount = RIG[name]
    yaw, pitch = np.radians([mount["yaw"], mount["pitch"]])
    x, z = XX + mount["position"][0], ZZ - mount["position"][2]
    y = -mount["position"][1]
    forward = np.sin(yaw) * x + np.cos(yaw) * z
    depth = np.maximum(0.001, np.cos(pitch) * forward + np.sin(pitch) * y)
    focal = 160 / math.tan(math.radians(mount["hfov"] / 2))
    u = 160 + focal * (np.cos(yaw) * x - np.sin(yaw) * z) / depth
    v = 90 - focal * (np.cos(pitch) * y - np.sin(pitch) * forward) / depth
    inside = (depth > 0.15) & (u >= 1) & (u < 319) & (v >= 1) & (v < 179)
    weight = inside * np.sqrt(np.maximum(0, 1 - ((u - 160) / 161) ** 2)) * min(focal / 160, 2)
    return np.clip(u.round(), 0, 319).astype(int), np.clip(v.round(), 0, 179).astype(int), weight


def cell_at(grid, x, z):
    col, row = round(x / CELL + 47.5), round(111.5 - z / CELL)
    return int(grid[row, col]) if 0 <= row < len(Z) and 0 <= col < len(X) else UNKNOWN


def visible_through_body(grid, body):
    """Current ground returns inside the wheelbase contradict a coasting vehicle."""
    x, z = body["center"]
    angle = math.radians(body["axisDeg"])
    sn, cs = math.sin(angle), math.cos(angle)
    visible = observed = 0
    for axle in (-0.31, -0.15, 0, 0.15, 0.31):
        for side in (-0.29, 0, 0.29):
            along, across = axle * body["lengthM"], side * body["widthM"]
            cell = cell_at(grid, x + sn * along + cs * across, z + cs * along - sn * across)
            observed += cell != UNKNOWN
            visible += cell in GROUND
    return visible >= 8 and visible >= 0.85 * observed and cell_at(grid, x, z) in GROUND


def visible_edges(name, labels):
    """Project only the lower silhouette. Vertical pixels above tires occlude the road."""
    edges = []
    for kind, mask in (
        ("vehicle", (labels >= 13) & (labels <= 16)),
        ("rider", labels >= 17),
        ("person", (labels == 11) | (labels == 12)),
    ):
        count, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if w < 6 or h < 5 or area < 35:
                continue
            pts = []
            for u in range(x + 1, x + w - 1, max(1, w // 12)):
                ys = np.flatnonzero(ids[y : y + h, u] == i)
                if not len(ys):
                    continue
                v = y + ys[-1] + 0.5
                if v > 178:
                    continue
                pos = ground_point(name, 320, u + 0.5, v)
                if pos is not None and np.linalg.norm(pos) < 40:
                    pts.append(pos)
            if len(pts) < 3:
                continue
            pts = np.array(pts)
            cen = np.median(pts, axis=0)
            # Trim isolated far pixels at thin mirrors and adjacent silhouettes.
            dist = np.linalg.norm(pts - cen, axis=1)
            pts = pts[dist <= max(1.2, np.quantile(dist, 0.75) * 1.35)]
            if len(pts) < 3:
                continue
            center = pts.mean(axis=0)
            _, _, axes = np.linalg.svd(pts - center, full_matrices=False)
            q = (pts - center) @ axes[0]
            span = float(np.ptp(q))
            residual = float(np.max(np.abs((pts - center) @ axes[-1])))
            if 0.35 <= span <= 12 and residual < 0.60:
                edges.append((name, kind, center, axes[0], span, pts))
    return edges


def footprint(track, vel, edges, used):
    if "body" in track:
        return track["body"]
    x, z = track["rightM"], track["forwardM"]
    pos = np.array([x, z])
    kind = track["kind"]
    if kind == "vegetation":
        return dict(
            center=[x, z],
            lengthM=1.0,
            widthM=1.0,
            axisDeg=None,
            source="static vegetation in two overlapping cameras; approximate ground range",
            view=None,
        )
    length, width = {
        "bus": (9.0, 2.4),
        "truck": (6.0, 2.2),
        "car": (4.3, 1.85),
        "bicycle": (1.7, 0.65),
        "motorcycle": (1.9, 0.8),
        "pedestrian": (0.55, 0.55),
        "surface": (0.4, 0.4),
    }.get(kind, (1.0, 1.0))
    family = "vehicle" if kind in ("car", "bus", "truck") else "person" if kind == "pedestrian" else "rider"
    candidates = []
    for index, (cam, fam, center, axis, span, pts) in enumerate(edges):
        if index in used:
            continue
        if cam not in track["views"] or fam != family or kind == "surface" or track["ageS"] > 0.25:
            continue
        d = float(np.min(np.linalg.norm(pts - pos, axis=1)))
        if d < min(2.1, 1.45 + 0.08 * np.linalg.norm(pos)):
            candidates.append((d, cam, center, axis, span, index))
    motion = np.array(vel) if vel is not None and np.linalg.norm(vel) > 1.1 else None
    unit = None
    origin = pos
    source = "orientation unknown"
    cam = None
    if candidates:
        _, cam, edge, axis, span, index = min(candidates, key=lambda item: item[0])
        used.add(index)
        normal = np.array([-axis[1], axis[0]])
        mount = RIG[cam]["position"]
        away = edge - np.array([-mount[0], mount[2]])
        if np.dot(away, normal) < 0:
            normal = -normal
        side_face = (
            span > width * 1.25 if motion is None else abs(axis @ motion) / np.linalg.norm(motion) > 0.65
        )
        unit = axis if side_face else normal
        origin = edge + normal * (width if side_face else length) * 0.5
        source = "camera ground edge"
    elif motion is not None:
        unit = motion / np.linalg.norm(motion)
        source = "track motion"
        # The contact point is on the visible near face. Approximate its
        # midpoint offset along the bearing; never substitute an actor pose.
        direction = pos / max(0.1, np.linalg.norm(pos))
        origin = pos + direction * 0.5 * (width + (length - width) * abs(direction @ unit))
    elif family == "vehicle" and len(track["views"]) == 1:
        # A monocular bottom-edge measurement hits the visible side of the
        # body. Centering an uncertainty disk on the tire puts half a vehicle
        # between the camera and its own observed silhouette.
        mount = RIG[track["views"][0]]["position"]
        bearing = pos - np.array([-mount[0], mount[2]])
        origin = pos + bearing / max(0.1, np.linalg.norm(bearing)) * width / 2
        source = "visible face; orientation unknown"
    if unit is not None and motion is not None and unit @ motion < 0:
        unit = -unit
    return dict(
        center=np.round(origin, 2).tolist(),
        lengthM=length,
        widthM=width,
        axisDeg=round(math.degrees(math.atan2(unit[0], unit[1])), 1) if unit is not None else None,
        source=source,
        view=cam,
    )


def refine_curb(grid, texture):
    """Resolve similar road and sidewalk labels with colors measured on this exposure."""
    # Work in metric cells so a large near-camera pixel region does not dominate
    # the appearance model. Paint and vehicle cells never train either material.
    road, walk = grid == ROAD, grid == WALK
    if road.sum() < 100 or walk.sum() < 24:
        return
    lab = cv2.cvtColor(texture, cv2.COLOR_RGB2LAB)
    # Luminance and both opponent colors preserve asphalt through shadow.
    bins = (lab.astype(int) // [8, 4, 4]).clip(0, [31, 63, 63])
    ids = (bins[:, :, 0] * 64 + bins[:, :, 1]) * 64 + bins[:, :, 2]
    kernel = np.ones((3, 3), np.uint8)
    scores = []
    for mask in (road, walk):
        seeds = cv2.erode(mask.astype(np.uint8), kernel) > 0
        if seeds.sum() < 12:
            return
        hist = np.bincount(ids[seeds], minlength=32 * 64 * 64).reshape(32, 64, 64).astype(np.float32)
        # Smooth the quantization in Lab without mixing spatial neighbors across curbs.
        adjacent = hist.copy()
        adjacent[1:] += 0.5 * hist[:-1]
        adjacent[:-1] += 0.5 * hist[1:]
        hist = cv2.GaussianBlur(adjacent.transpose(1, 2, 0).copy(), (3, 3), 0.7).transpose(2, 0, 1).ravel()
        scores.append(hist[ids] / seeds.sum())
    road_like, walk_like = scores
    # A shaded sidewalk elsewhere can share the colour of sunlit asphalt.
    # Propagate a material correction only across adjacent, similarly coloured
    # cells connected to a local observation of that material.
    lab = lab.astype(np.int32)
    across = np.sum(np.diff(lab, axis=1) ** 2, axis=2) <= 16**2
    along = np.sum(np.diff(lab, axis=0) ** 2, axis=2) <= 16**2

    def connected(seed, eligible, steps):
        region = seed.copy()
        for _ in range(steps):
            neighbors = np.zeros_like(region)
            neighbors[:, 1:] = region[:, :-1] & across
            neighbors[:, :-1] |= region[:, 1:] & across
            neighbors[1:] |= region[:-1] & along
            neighbors[:-1] |= region[1:] & along
            new = neighbors & eligible & ~region
            if not new.any():
                break
            region |= new
        return region & eligible

    grid[connected(walk, road & (walk_like > 4 * road_like + 0.002), 8)] = WALK
    grid[connected(road, walk & (road_like > 6 * walk_like + 0.004), 4)] = ROAD


def exclude_unconfirmed_pavement(grid, texture):
    """Suppress broad shoulder returns whose material disagrees with the visible driving lane."""
    road = np.isin(grid, GROUND)
    plain = grid == ROAD
    in_lane = np.abs(XX) < 0.95
    near = plain & in_lane & (np.abs(ZZ) > 2.5) & (np.abs(ZZ) < 12)
    if near.sum() < 20:
        return
    lab = cv2.cvtColor(texture, cv2.COLOR_RGB2LAB).astype(np.float32)
    sample = lab[near]
    bins = np.array([8, 4, 4], np.float32)
    scales = np.array([20, 6, 6], np.float32)
    colors, counts = np.unique((sample // bins).astype(int), axis=0, return_counts=True)
    colors = colors[counts >= max(3, len(sample) * 0.035)]
    if not len(colors):
        return
    difference = np.full(grid.shape, np.inf, np.float32)
    for color in colors:
        delta = (lab - (color.astype(np.float32) + 0.5) * bins) / scales
        np.minimum(difference, np.sum(delta ** 2, axis=2), out=difference)
    # A whole lane may enter sunlight, shade, or concrete at an intersection.
    # Its visible centre provides an independent reference at that distance.
    for start in (-10, 2, 8, 14, 20, 26):
        band = (ZZ >= start) & (ZZ < start + 6)
        samples = lab[plain & in_lane & band]
        if len(samples) < 12:
            continue
        median = np.median(samples, axis=0)
        if np.mean(np.linalg.norm((samples - median) / scales, axis=1) < 0.65) >= 0.62:
            delta = (lab[band] - median) / scales
            difference[band] = np.minimum(difference[band], np.sum(delta ** 2, axis=1))
    # Keep paint, dark shadows and the 30 cm boundary adjoining supported asphalt.
    margins = cv2.dilate((road & (difference <= 1.8 ** 2)).astype(np.uint8), np.ones((3, 3), np.uint8))
    foreign = plain & (margins == 0) & (np.abs(XX) > 1.15) & (lab[:, :, 0] > np.percentile(sample[:, 0], 30) + 18)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreign.astype(np.uint8))
    broad = stats[:, cv2.CC_STAT_AREA] >= 25
    broad[0] = False
    grid[broad[labels]] = UNKNOWN


def recover_inside_curb(grid, texture, strokes):
    """Resolve an overgrown sidewalk mask on the asphalt side of a measured edge stripe."""
    lab = cv2.cvtColor(texture, cv2.COLOR_RGB2LAB).astype(np.float32)
    scale = np.array([18, 6, 6], np.float32)
    for mark in strokes:
        if mark["kind"] != "white" or mark["view"] not in ("front-main", "front-wide", "front-narrow"):
            continue
        (x, z), (far_x, far_z) = sorted(mark["points"], key=lambda p: p[1])
        length = far_z - z
        if not (0 < z < 9 and length >= 6 and abs(far_x - x) <= 0.3 * length and 0.55 < abs(x) < 4.5):
            continue
        lateral = (XX - x - (ZZ - z) * (far_x - x) / length) * np.sign(x)
        band = (ZZ >= max(2.4, z - 3)) & (ZZ <= min(18, far_z))
        inner = lab[(grid == ROAD) & band & (lateral < -0.35) & (lateral > -1.7)]
        outer = lab[(grid == WALK) & band & (lateral > 0.35) & (lateral < 1.4)]
        if len(inner) < 20 or len(outer) < 14:
            continue
        # Crosswalk stripes may fill nearly half the inner samples. Compare
        # the darker road surface to the material outside this same line.
        asphalt = np.median(inner[inner[:, 0] <= np.percentile(inner[:, 0], 55)], axis=0)
        sidewalk = np.median(outer, axis=0)
        if sidewalk[0] - asphalt[0] < 24:
            continue
        candidates = (grid == WALK) & band & (lateral < -0.15) & (lateral > -1.45)
        colors = lab[candidates]
        road_distance = np.sum(((colors - asphalt) / scale) ** 2, axis=1)
        walk_distance = np.sum(((colors - sidewalk) / scale) ** 2, axis=1)
        grid[candidates] = np.where((road_distance < 1.5 ** 2) & (road_distance < 0.3 * walk_distance), ROAD, WALK)


class RoadSurface:
    def __init__(self):
        opts = ort.SessionOptions()
        from .camera_runtime import fast_camera
        self.parallel = fast_camera()
        opts.intra_op_num_threads = 1 if self.parallel else 2
        opts.inter_op_num_threads = 1
        model = hf_hub_download(SURFACE_MODEL, "onnx/model_quantized.onnx", revision=SURFACE_REVISION)
        self.net = ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"])
        self.pixels = {name: ground_pixels(name) for name in NAMES}

    def segment(self, cameras):
        def classify(name):
            rgb = cv2.cvtColor(cv2.resize(cameras[name], (320, 180)), cv2.COLOR_BGR2RGB)
            image = cv2.resize(rgb, (320, 192)).astype(np.float32) / 255
            image = (image - np.array([0.485, 0.456, 0.406], np.float32)) / np.array(
                [0.229, 0.224, 0.225], np.float32
            )
            logits = self.net.run(None, {"pixel_values": image.transpose(2, 0, 1)[None]})[0][0]
            ids = logits.argmax(axis=0)
            prob = 1 / np.exp(logits - logits.max(axis=0)).sum(axis=0)
            return rgb, ids, prob

        if self.parallel:
            # One bounded batch. Keep independent input quantization per
            # view and consume results in camera order before any fusion.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=8) as pool:
                return dict(zip(self.pixels, pool.map(classify, self.pixels), strict=True))
        return {name: classify(name) for name in self.pixels}

    def reconstruct(self, cameras, crosswalk_paint, boxes, *, segments=None):
        if segments is None:
            segments = self.segment(cameras)
        edges = []
        strokes = []
        self.semantic = {
            name: cv2.resize(ids.astype(np.uint8), (320, 180), interpolation=cv2.INTER_NEAREST)
            for name, (_, ids, _) in segments.items()
        }
        # Reject a contradictory detection before it can seed both the object
        # tracker and the two-second near-lead memory in the speed controller.
        if "front-main" in boxes:
            boxes = {**boxes, "front-main": [
                detection for detection in boxes["front-main"]
                if not phantom_windshield(*detection, segments, boxes)
            ]}
        self.boxes = {
            name: refine_vehicles(boxes[name], labels, name, camera=cameras[name], all_boxes=boxes)
            for name, labels in self.semantic.items()
        }
        remove_background_roofs(self.boxes, self.semantic)
        self.registered_cars = refine_passing_cars(self.boxes, self.semantic, cameras)
        confidence = np.zeros(XX.shape, np.float32)
        grid = np.zeros(XX.shape, np.uint8)
        texture = np.zeros((*XX.shape, 3), np.uint8)
        material_scores = np.zeros((2, *XX.shape), np.float32)
        material_colors = np.zeros((2, *texture.shape), np.uint8)
        for name, (u, v, weight) in self.pixels.items():
            rgb, ids, prob = segments[name]
            semantic = self.semantic[name]
            edges.extend(visible_edges(name, semantic))
            strokes.extend(
                camera_markings(name, cameras[name], (ids == 0) & (prob >= 0.48), self.boxes[name])
            )
            labels = np.full(ids.shape, OCCLUDED, np.uint8)
            labels[ids == 0] = ROAD
            labels[ids == 1] = WALK
            labels[(ids == 10) | (prob < 0.55)] = UNKNOWN
            labels = cv2.resize(labels, (320, 180), interpolation=cv2.INTER_NEAREST)
            colors = rgb.astype(np.int16)
            asphalt = labels == ROAD
            labels[asphalt & (colors.min(axis=2) > 150) & (np.ptp(colors, axis=2) < 40)] = WHITE
            labels[
                asphalt
                & (colors[:, :, 0] > 145)
                & (colors[:, :, 1] > 115)
                & (colors[:, :, 1] - colors[:, :, 2] > 40)
                & (colors[:, :, 0] - colors[:, :, 1] < 85)
            ] = YELLOW
            # Near-field vehicle paint is frequently classified as asphalt in
            # this simulator. A supported foreground box occludes the road
            # underneath its interior; its colour cannot become a lane marking.
            factor = 0.5 if name in ("front-main", "front-wide") else 1.0
            for (bx, by, bw, bh), category, confidence_score in self.boxes[name]:
                if category not in (0, 1, 2, 3, 5, 7) or confidence_score < 0.45:
                    continue
                x0 = max(0, round((bx + 0.01 * bw) * factor))
                x1 = min(320, round((bx + 0.99 * bw) * factor))
                y0 = max(0, round((by + 0.09 * bh) * factor))
                y1 = min(180, round((by + 1.0 * bh) * factor))
                roi = labels[y0:y1, x0:x1]
                ground = (visible_lower_corners(rgb, semantic, labels, (x0, y0, x1, y1), ROAD)
                          if category == 2 and name == "front-wide" else None)
                if ground is None:
                    roi[:] = OCCLUDED
                else:
                    roi[~ground] = OCCLUDED
            observation = labels[v, u]
            certainty = cv2.resize(prob, (320, 180))[v, u]
            score = weight * certainty
            # A telephoto pixel has finer spatial resolution, but its crop
            # can exclude the curbs that distinguish asphalt from sidewalk.
            # Compare class evidence from overlapping views of the same patch.
            bounded = certainty.clip(.5, .99)
            odds = np.log(bounded / (1 - bounded))
            evidence = np.minimum(1, np.sqrt(weight)) * odds
            sampled_rgb = rgb[v, u]
            for k, material in enumerate((ROAD, WALK)):
                stronger = (observation == material) & (evidence > material_scores[k])
                material_scores[k, stronger] = evidence[stronger]
                material_colors[k, stronger] = sampled_rgb[stronger]
            valid = (observation != UNKNOWN) & (score > confidence)
            grid[valid] = observation[valid]
            texture[valid] = sampled_rgb[valid]
            confidence[valid] = score[valid]
        same_patch = np.max(np.abs(material_colors[0].astype(np.int16) - material_colors[1]), axis=2) <= 18
        disputed = same_patch & (material_scores.min(axis=0) > 0)
        advantage = material_scores[0] - material_scores[1]
        grid[disputed & (grid == WALK) & (advantage > 1)] = ROAD
        grid[disputed & (grid == ROAD) & (advantage < -1)] = WALK
        refine_wide_roofs(self.boxes, self.semantic)
        grid[(np.abs(XX) < 1.0) & (np.abs(ZZ) < 2.35)] = UNKNOWN
        refine_curb(grid, texture)
        yellow = (grid == YELLOW).astype(np.uint8)
        count, components, _, _ = cv2.connectedComponentsWithStats(yellow)
        thickness = cv2.distanceTransform(yellow, cv2.DIST_L2, 5)
        for i in range(1, count):
            component = components == i
            if thickness[component].max() * CELL > 0.66:
                grid[component] = UNKNOWN
        crosswalk = mark_crossings(grid, 1) if crosswalk_paint else None
        rear = cameras["rear"][104::2]
        gray = (rear.min(axis=2) > 142) & (np.ptp(rear, axis=2) < 38)
        stripes = np.diff(np.pad(gray, ((0, 0), (1, 1))), axis=1).sum(axis=1)
        if np.count_nonzero((gray.mean(axis=1) > 0.20) & (stripes >= 6)) >= 3:
            mark_crossings(grid, -1)
        # Sample coordinates alone can miss a ten-centimetre divider or
        # stretch a bright body into "paint". Keep vector-supported paint.
        grid[np.isin(grid, [WHITE, YELLOW])] = ROAD
        marks = np.zeros_like(grid)
        for stroke in strokes:
            a, b = [(round(x / CELL + 47.5), round(111.5 - z / CELL)) for x, z in stroke["points"]]
            cv2.line(marks, a, b, YELLOW if stroke["kind"] == "yellow" else WHITE, 1)
        visible = (grid == ROAD) & (marks != 0)
        grid[visible] = marks[visible]
        exclude_unconfirmed_pavement(grid, texture)
        recover_inside_curb(grid, texture, strokes)
        self.markings = strokes
        texture[~np.isin(grid, [*GROUND, WALK])] = 0
        self.texture = texture
        return grid, crosswalk, edges


def crossing_bars(row):
    """Find regularly spaced paint separated by visible asphalt across our wheel tracks."""
    white = (row == WHITE) & (np.abs(X) < 8)
    runs = np.flatnonzero(np.diff(np.r_[False, white, False])).reshape(-1, 2)
    groups = []
    for a, b in runs:
        if b - a > 5:
            continue
        if groups:
            c, d = groups[-1][-1]
            pitch = (a + b - c - d) * CELL / 2
            if (0.70 <= pitch <= 1.85 and 1 <= a - d <= 4
                    and np.all((row[d:a] == ROAD) | (row[d:a] == YELLOW))):
                groups[-1].append((a, b))
                continue
        groups.append([(a, b)])
    for bars in groups:
        if len(bars) < 3:
            continue
        left, right = bars[0][0], bars[-1][1]
        centers = np.array([(X[a] + X[b - 1]) / 2 for a, b in bars])
        if (X[left] <= 0.45 and X[right - 1] >= -0.45 and (right - left - 1) * CELL >= 2.4
                and np.min(abs(centers)) <= 0.9 and np.count_nonzero(abs(centers) < 2) >= 2
                and np.ptp(np.diff(centers)) <= 0.68):
            return left, right
    return None


def mark_crossings(grid, direction):
    """Require aligned stripe groups across the lane and independent image-space paint evidence."""
    crosswalk = None
    rows = []
    for i in np.flatnonzero((direction * Z > 1.0) & (direction * Z < 28)):
        bars = crossing_bars(grid[i])
        if bars is not None:
            rows.append((i, *bars))
    groups = []
    for row in rows:
        if not groups or row[0] > groups[-1][-1][0] + 1:
            groups.append([])
        groups[-1].append(row)
    for group in reversed(groups) if direction > 0 else groups:
        if len(group) < 4:
            continue
        for i, a, b in group:
            sl = grid[i, a:b]
            sl[sl == WHITE] = CROSSWALK
        if crosswalk is None:
            crosswalk = dict(
                nearM=round(float(Z[group[-1][0]]), 2),
                farM=round(float(Z[group[0][0]]), 2),
                leftM=round(float(X[min(a for _, a, _ in group)]), 2),
                rightM=round(float(X[max(b for _, _, b in group) - 1]), 2),
            )
    return crosswalk


def junction_lane_alignment(route, junction, vectors):
    """Register a through lane across an interruption in its painted centre divider."""
    if not junction or abs(junction["distanceM"]) > 18:
        return None
    sections = [p for p in vectors["laneOptions"] if p["range"][0] < 14 and p["range"][1] > -12]
    if not sections or any(p["shifts"] for p in sections):
        return None
    paint = [m for m in vectors["markings"] if m["kind"] == "yellow"]
    if not paint or not any(m["kind"] == "median" and m["evidence"] and
                            any(-3.5 < x < 0 and abs(z) < 12 for x, z in m["points"])
                            for m in vectors["boundaries"]):
        return None
    return measure_lane_shift(route, paint, min(p["pitch"] for p in sections))


def measure_lane_shift(route, paint, width, *, max_shift=1.35):
    """Match near and far yellow stripe rays to a single mapped lane in the vehicle frame."""
    c, s = math.cos(route.heading), math.sin(route.heading)
    relative = np.array([route.point(route.station + d) for d in range(-15, 20, 2)]) - [route.x, route.z]
    xs, zs = relative @ [c, -s], relative @ [s, c]
    if np.any(np.diff(zs) < 1.7):
        return None
    observed = {}
    for mark in paint:
        (ax, az), (bx, bz) = sorted(mark["points"], key=lambda p: p[1])
        z = (az + bz) / 2
        if bz - az < 1.5 or not -13 < z < 16 or abs(z) < 1:
            continue
        front = mark["view"].startswith("front-")
        rear = mark["view"] in ("left-repeater", "right-repeater", "rear")
        if not ((front and z > 0) or (rear and z < 0)):
            continue
        lo, hi = max(zs[0], az), min(zs[-1], bz)
        if hi - lo < 1.4:
            continue
        slope = (np.interp(hi, zs, xs) - np.interp(lo, zs, xs)) / (hi - lo)
        if abs(slope) > 0.34 or abs((bx - ax) / (bz - az) - slope) > 0.14:
            continue
        shift = (ax + bx) / 2 - np.interp(z, zs, xs) + 0.5 * width * math.hypot(1, slope)
        if abs(shift) < max_shift:
            observed.setdefault(mark["view"], []).append(shift)
    forward_views = sum(k.startswith("front-") for k in observed)
    if len(observed) < 3 or not 0 < forward_views < len(observed):
        return None
    shifts = [np.median(v) for v in observed.values()]
    if max(shifts) - min(shifts) > 0.45:
        return None
    return dict(rightM=round(float(np.median(shifts)), 2), views=sorted(observed))


def lane_corridor(grid, route, speed, boundaries=(), offset=0.0, lane_options=(),
                  stations=(0, 3, 6, 9, 12, 16, 20, 25, 30), alignment=None):
    """Fuse the pre-trip lane path with measured paint or curb on each cross-section."""
    s0 = route.station
    lane = []
    for ahead in stations:
        station = max(0.0, min(route.path[-1, 0], s0 + ahead))
        dx, dz = route.point(station) - [route.x, route.z]
        if offset:
            tangent = route.point(station + 1) - route.point(station - 1)
            length = np.linalg.norm(tangent)
            if length > 0.05:
                dx += offset * tangent[1] / length
                dz -= offset * tangent[0] / length
        c, s = math.cos(route.heading), math.sin(route.heading)
        x, z = dx * c - dz * s, dx * s + dz * c
        if alignment:
            x += alignment["rightM"] * min(1.0, max(0.0, (20 - abs(z)) / 6))
        row = grid[min(len(Z) - 1, max(0, round(111.5 - z / CELL)))]
        sides = []
        median_slope = None
        median_correction = 0.8
        for sign in (-1, 1):
            dist = (X - x) * sign
            registered = []
            for line in boundaries:
                if not line["evidence"]:
                    continue
                (ax, az), (bx, bz) = line["points"]
                if min(az, bz) <= z <= max(az, bz) and abs(bz - az) > abs(bx - ax):
                    side = ax + (bx - ax) * (z - az) / (bz - az)
                    near = 0.4 if sign == -1 and line.get("frontRearStripe") else 0.75
                    if near < (side - x) * sign < 2.6:
                        registered.append((side, line))
            if registered:
                side, line = min(registered, key=lambda item: abs(item[0] - x - sign * 1.7))
                sides.append((side, "registered boundary"))
                if sign == -1 and line["kind"] == "median" and len(line["evidence"]) >= 2:
                    (ax, az), (bx, bz) = line["points"]
                    slope = (bx - ax) / (bz - az)
                    nearby_paint = min(abs(pz - z) for _, pz in line["evidence"])
                    reach = 2.6 if line.get("source") == "multiview yellow stripe + map" else 2.0
                    if abs(bz - az) >= 1.5 and abs(slope) <= 0.5 and nearby_paint <= reach:
                        median_slope = slope
                        if line.get("frontRearStripe"):
                            median_correction = 1.2
                continue
            idx = np.flatnonzero((dist > 0.65) & (dist < 3.1) & np.isin(row, [WHITE, YELLOW, WALK]))
            if idx.size:
                j = idx[np.argmin(np.abs(dist[idx] - 1.7))]
                sides.append((float(X[j]), {WHITE: "paint", YELLOW: "yellow", WALK: "sidewalk"}[row[j]]))
            else:
                sides.append((x + sign * 1.7, "route prior"))
        observed = all(k != "route prior" for _, k in sides) and 2.5 <= sides[1][0] - sides[0][0] <= 4.7
        center = x + (np.clip((sides[0][0] + sides[1][0]) / 2 - x, -0.45, 0.45) if observed else 0)
        if median_slope is not None and not offset and sides[1][1] == "route prior":
            # The right stripe can disappear under traffic. A registered
            # yellow divider still locates a single mapped lane on a bend.
            section = next((
                p for p in lane_options if p["range"][0] - 0.01 <= ahead <= p["range"][1] + 0.01
            ), None)
            if section and not section["shifts"]:
                width = section["pitch"] * math.hypot(1, median_slope)
                measured = sides[0][0] + width / 2
                if abs(measured - x) <= median_correction:
                    center = measured
                    sides[1] = (sides[0][0] + width, "mapped width from median")
        lane.append(
            [round(float(v), 2) for v in (center, z, sides[0][0], sides[1][0])] + [sides[0][1], sides[1][1]]
        )
        if station >= route.path[-1, 0]:
            break
    return lane


def path_axes(lane, z):
    # The route can bend back around the vehicle. Interpolate on the first
    # forward-monotone branch only.
    points = [lane[0]]
    for p in lane[1:]:
        if p[1] <= points[-1][1]:
            break
        points.append(p)
    return [float(np.interp(z, [p[1] for p in points], [p[k] for p in points])) for k in (0, 2, 3)]


def opposing_divider(lane, boundaries, *, require_paint=True):
    """Centreline segments alongside this lane, optionally including its occluded map sections."""
    segments = []
    for mark in boundaries:
        if mark["kind"] != "median" or (require_paint and len(mark["evidence"]) < 2):
            continue
        (ax, az), (bx, bz) = sorted(mark["points"], key=lambda p: p[1])
        span = bz - az
        if span < 0.4 or abs(bx - ax) > 0.55 * span:
            continue
        left = path_axes(lane, (az + bz) / 2)[1]
        if abs((ax + bx) / 2 - left) <= 1.05:
            segments.append((az, bz, ax, (bx - ax) / span))
    return segments


def divider_at(segments, z):
    return next((p for p in segments if p[0] - 0.15 <= z <= p[1] + 0.15), None)


def across_divider(track, speed, segments):
    """Identify opposing traffic fully beyond the painted median, including a stopped queue."""
    body = track["body"]
    x, z = body["center"]
    if not 3 < z < 28 or body["axisDeg"] is None or track["relativeForwardMps"] is None:
        return False
    vz = track["relativeForwardMps"] + speed
    center = divider_at(segments, z)
    stationary = (track.get("stationaryObservedS", 0) >= 0.8 and abs(vz) < 0.8
                  and body.get("cameraCount", 0) >= 2 and track["ageS"] <= 0.21)
    if center is None or (vz >= -1.25 and not stationary):
        return False
    slope = center[3]
    lateral_speed = track["relativeRightMps"] - vz * slope
    yaw_error = (body["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    if abs(yaw_error) > 16 or not -1.05 <= lateral_speed <= 0.38:
        return False
    angle = math.radians(body["axisDeg"])
    sn, cs = math.sin(angle), math.cos(angle)
    for along in (-0.5 * body["lengthM"], 0.5 * body["lengthM"]):
        for across in (-0.5 * body["widthM"], 0.5 * body["widthM"]):
            px, pz = x + sn * along + cs * across, z + cs * along - sn * across
            section = divider_at(segments, pz)
            if section is None or px >= section[2] + section[3] * (pz - section[0]) - 0.12:
                return False
    return True


def divider_samples(segments):
    samples = []
    for a, b, x, slope in segments:
        for z in np.arange(a + 0.3, b, 0.7):
            samples.append((z, x + slope * (z - a)))
    return np.asarray(samples).reshape(-1, 2)


def fitted_divider(samples, z):
    """Fit the local tangent across adjacent pieces of the camera-registered median."""
    dz = samples[:, 0] - z
    near = abs(dz) < 6
    dz, x = dz[near], samples[near, 1]
    if len(dz) < 5 or np.min(abs(dz)) > 1.25 or np.ptp(dz) < 3:
        return None
    weights = (1 - (dz / 6) ** 2) ** 2
    mid = np.average(dz, weights=weights)
    mean_x = np.average(x, weights=weights)
    spread = np.sum(weights * (dz - mid) ** 2)
    if spread < 1:
        return None
    slope = np.sum(weights * (dz - mid) * (x - mean_x)) / spread
    return (mean_x - slope * mid, slope) if abs(slope) <= 0.55 else None


def lane_following_forecast(shape, velocity, observed, corridor):
    """Transport a lane-aligned body along the bend registered to camera paint."""
    x, z = shape["center"]
    vx, vz = velocity
    if not (2 < z < 35 and vz < -2 and shape.get("cameraCount", 0) >= 2
            and shape.get("boxIoU", 0) >= 0.72 and shape["axisDeg"] is not None and observed and corridor):
        return None

    def nearest(sections, station):
        return min(sections, key=lambda row: max(row[0] - station, station - row[1], 0))

    def slope_at(station):
        lo, hi, _, slope = nearest(corridor, station)
        return slope if lo - 1 <= station <= hi + 1 else None

    def displacement(start, end):
        # Independent lateral paint fits can step sideways at section seams.
        # Integrate their directions; a vehicle cannot jump sideways there.
        count = max(1, math.ceil(abs(end - start) / 1.25))
        step = (end - start) / count
        total = 0.0
        for index in range(count):
            slope = slope_at(start + (index + 0.5) * step)
            if slope is None:
                return None
            total += slope * step
        return total

    lo, hi, paint_x, paint_slope = nearest(observed, z)
    anchor = min(hi, max(lo, z))
    slope = slope_at(z)
    if slope is None or abs(anchor - z) > 7:
        return None
    offset = displacement(anchor, z)
    if offset is None:
        return None
    side = x - (paint_x + (anchor - lo) * paint_slope + offset)
    yaw = (shape["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    drift = vx - vz * slope
    angle = math.radians(yaw)
    width = (abs(math.cos(angle)) * shape["widthM"] + abs(math.sin(angle)) * shape["lengthM"]) / 2
    if not -3.0 < side < -width - 0.22 or abs(yaw) > 8.5 or abs(drift) > 0.58:
        return None

    previous_z, tangent, dx = z, slope, 0.0
    motion = []
    for i in range(1, 13):
        t = i * 0.25
        at = z + t * vz
        step = displacement(previous_z, at)
        if step is None and at > 0:
            return None
        dx += (at - previous_z) * tangent if step is None else step
        next_slope = slope_at(at)
        if next_slope is not None:
            tangent = next_slope
        residual = drift * 0.85 * (1 - math.exp(-t / 0.85))
        turn = math.degrees(math.atan(tangent) - math.atan(slope))
        motion.append([round(dx + residual, 3), round(t * vz, 3), round(turn, 2)])
        previous_z = at
    return motion


def opposing_motion(shape, velocity, segments, samples=None):
    """Follow a measured bend while preserving observed motion towards the centreline."""
    x, z = shape["center"]
    vx, vz = velocity
    if not (2 < z < 31 and vz < -2 and shape.get("boxIoU", 0) >= 0.64 and shape["axisDeg"] is not None):
        return None
    if samples is None:
        samples = divider_samples(segments)
    initial = fitted_divider(samples, z)
    if initial is None:
        return None
    base, slope = initial
    side = x - base
    drift = vx - vz * slope
    yaw_error = (shape["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    if not -3.3 < side < -0.75 or abs(drift) > 0.58 or abs(yaw_error) > 12:
        return None
    # A short sideways velocity residual can come from range noise. Let it
    # settle only when the body is well inside its lane and aligned. Retain
    # the measured drift at the lane edge or when heading towards the line.
    tracking = side < -shape["widthM"] / 2 - 0.32 and drift < 0.38 and abs(yaw_error) < 10
    current_x, tangent = base, slope
    steps = []
    for i in range(1, 13):
        t = i * 0.25
        section = fitted_divider(samples, z + vz * t)
        if section is not None:
            current_x, tangent = section
        else:
            current_x += 0.25 * vz * tangent
        dx = current_x - base + drift * (0.8 * (1 - math.exp(-t / 0.8)) if tracking else t)
        yaw_change = math.degrees(math.atan(tangent) - math.atan(slope))
        steps.append([round(dx, 3), round(t * vz, 3), round(yaw_change, 2)])
    if all(abs(step[0] - vx * i * 0.25) < 0.09 for i, step in enumerate(steps, 1)):
        return None
    return steps


def relate_tracks(tracks, lane, crosswalk, vehicle, hazard, edges, divider=(), corridor=()):
    actors = []
    used = set()
    samples = divider_samples(divider)
    for t in tracks:
        x, z = t["rightM"], t["forwardM"]
        vx, vz = t["relativeRightMps"], t["relativeForwardMps"]
        # Tracker velocities are world-relative translational differences
        # expressed in the current car frame. Freeze this frame for forecasts.
        vel = None if vx is None or vz is None else [vx, vz + vehicle["wheelSpeedMps"]]
        forecast = (
            []
            if vel is None
            else [[round(x + dt * vel[0], 2), round(z + dt * vel[1], 2)] for dt in (1, 2, 3)]
        )
        shape = footprint(t, vel, edges, used)
        motion = None
        from_passes = False
        if divider and vel and t["ageS"] <= 0.21 and t["kind"] in ("car", "truck", "bus"):
            motion = lane_following_forecast(shape, vel, divider, corridor) or opposing_motion(shape, vel, divider, samples)
            if not motion and t.get("observedPassMotion"):
                # Keep the predicted traffic stream across the registered
                # median. Junctions and crosswalks have no divider forecast.
                cx, cz = shape["center"]
                candidate = t["observedPassMotion"]
                seen = []
                for dx, dz in [[0, 0]] + [step[:2] for step in candidate]:
                    section = divider_at(divider, cz + dz)
                    if section:
                        left = section[2] + section[3] * (cz + dz - section[0])
                        seen.append(left - cx - dx)
                if len(seen) >= 2 and min(seen) >= 0.65:
                    motion, from_passes = candidate, True
            if motion:
                forecast = [[round(x + dx, 2), round(z + dz, 2)] for dx, dz, _ in motion[3::4]]
        center, left, right = path_axes(lane, z)
        radius = 0.38 if t["kind"] in ("pedestrian", "bicycle", "motorcycle") else 0.85
        crossing = bool(
            vel
            and abs(vel[0]) > 0.65
            and (x - center) * vel[0] < 0
            and any(abs(fx - path_axes(lane, fz)[0]) < 1.4 + radius for fx, fz in forecast)
        )
        side = "left" if x < center else "right"
        if hazard and t["id"] == hazard["id"]:
            relation = "crossing path" if crossing else "blocking front " + hazard["side"]
        elif (
            (t["kind"] in ("pedestrian", "bicycle") or t.get("cycleAmbiguous"))
            and crosswalk
            and crosswalk["nearM"] - 1 < z < crosswalk["farM"] + 1
            and (
                crosswalk["leftM"] - 0.35 < x < crosswalk["rightM"] + 0.35
                or (
                    bool(forecast)
                    and crosswalk["leftM"] - 1 < x < crosswalk["rightM"] + 1
                    and crosswalk["leftM"] < forecast[0][0] < crosswalk["rightM"]
                )
            )
        ):
            relation = "in crosswalk"
        elif crossing and z > 0:
            relation = "crossing path"
        elif z < -2.3:
            relation = "behind" if left <= x <= right else "rear " + side
        elif left <= x <= right and z > 2:
            relation = "ahead in lane"
        else:
            relation = "alongside " + side
        actors.append(
            dict(
                id=t["id"],
                kind=t["kind"],
                **({"rearLampObservation": t["rearLampObservation"]} if "rearLampObservation" in t else {}),
                **({"cycleAmbiguous": True} if t.get("cycleAmbiguous") else {}),
                at=[x, z],
                relation=relation,
                forecast=forecast,
                ageS=t["ageS"],
                stationaryObservedS=t.get("stationaryObservedS", 0),
                views=t["views"],
                confidence=t["confidence"],
                paintRgb=t.get("paintRgb"),
                footprint=shape,
                **({"motionQuarterSeconds": motion} if motion else {}),
                **({"forecastSource": "recent camera-observed traffic paths"} if from_passes else {}),
            )
        )
    return actors


def forecast_crossing_queues(actors):
    """A crossing car cannot keep rolling through a stationary car in its lane."""
    leaders = [a for a in actors if a["ageS"] == 0 and a["stationaryObservedS"] >= 0.8
               and a["kind"] in ("car", "truck", "bus") and a["footprint"].get("cameraCount", 0) >= 2
               and a["footprint"].get("boxIoU", 0) >= 0.70]
    for actor in actors:
        shape = actor["footprint"]
        if (actor["ageS"] or not shape.get("wheelViews") or not actor["forecast"]
                or not 1 < shape["center"][1] < 25 or actor.get("motionQuarterSeconds")):
            continue
        angle = math.radians(shape["axisDeg"])
        if abs(math.sin(angle)) < 0.72:
            continue
        along = np.array([math.sin(angle), math.cos(angle)])
        normal = np.array([along[1], -along[0]])
        velocity = np.subtract(actor["forecast"][0], actor["at"])
        pace = float(velocity @ along)
        if abs(pace) < 1.5 or abs(velocity @ normal) > 0.80 * abs(pace):
            continue
        along *= np.sign(pace)
        pace = abs(pace)
        room = math.inf
        for leader in leaders:
            if leader["id"] == actor["id"]:
                continue
            front = leader["footprint"]
            delta = np.subtract(front["center"], shape["center"])
            ahead = delta @ along
            skew = math.radians(front["axisDeg"]) - angle
            if ahead <= 0 or abs(math.cos(skew)) < 0.83:
                continue
            half_width = (front["widthM"] * abs(math.cos(skew)) + front["lengthM"] * abs(math.sin(skew))) / 2
            if abs(delta @ normal) > min(1.6, (shape["widthM"] / 2 + half_width) - 0.45):
                continue
            half_length = (front["lengthM"] * abs(math.cos(skew)) + front["widthM"] * abs(math.sin(skew))) / 2
            room = min(room, max(0.0, ahead - shape["lengthM"] / 2 - half_length - 0.35))
        if room > min(6.0, pace * 1.2):
            continue
        # Fit the braking distance to the visible gap. Retain the unimpeded
        # path as a separate collision check in case the queue starts moving.
        stop_time = 2 * room / pace
        motion = []
        for step in range(1, 13):
            t = min(step * 0.25, stop_time)
            travel = pace * t * (1 - t / (2 * stop_time)) if stop_time else 0.0
            dx, dz = along * travel
            motion.append([round(dx, 3), round(dz, 3), 0.0])
        actor["unimpededForecast"] = actor["forecast"]
        actor["motionQuarterSeconds"] = motion
        actor["forecast"] = [[round(actor["at"][0] + dx, 2), round(actor["at"][1] + dz, 2)] for dx, dz, _ in motion[3::4]]
        actor["forecastSource"] = "braking for a camera-observed queue"


def mapped_junction(route, grid):
    """Register static map branches using onboard odometry and report their visible surface support."""
    import bisect

    i = bisect.bisect_left(route.junction_stations, route.station - 10)
    visible = []
    for j in route.junctions[i:]:
        delta = j["station"] - route.station
        if delta > 34:
            break
        visible.append((abs(delta), delta, j))
    if not visible:
        return None
    _, delta, j = min(visible, key=lambda v: v[0])
    s, c = math.sin(route.heading), math.cos(route.heading)

    def local(point):
        x, z = point[0] - route.x, point[1] - route.z
        return [round(x * c - z * s, 2), round(x * s + z * c, 2)]

    arms = []
    for arm in j.get("arms", []):
        start, end = local(arm["start"]), local(arm["end"])
        points = np.linspace(start, end, 8)
        support = sum(cell_at(grid, x, z) in GROUND for x, z in points) / len(points)
        arms.append(
            dict(
                street=arm["street"],
                start=start,
                end=end,
                inLanes=arm["inLanes"],
                outLanes=arm["outLanes"],
                visibleRoadFraction=round(support, 2),
            )
        )
    # At the end of a bridge a two-way street often splits into two one-way
    # carriageways. Its map node is not a crossing street or a stop line.
    kind = "intersection"
    if len(arms) == 3:
        shared = [a for a in arms if a["inLanes"] and a["outLanes"]]
        divided = [a for a in arms if not (a["inLanes"] and a["outLanes"])]
        if (
            len(shared) == 1
            and len(divided) == 2
            and bool(divided[0]["outLanes"]) != bool(divided[1]["outLanes"])
        ):

            def direction(arm):
                vector = np.subtract(arm["end"], arm["start"])
                return vector / max(0.01, np.linalg.norm(vector))

            if all(direction(a) @ direction(shared[0]) < -0.65 for a in divided):
                kind = "divided carriageway transition"
    return dict(
        kind=kind,
        distanceM=round(delta, 1),
        streets=j["crossing"],
        arms=arms,
        source="pre-trip map and odometry",
    )
