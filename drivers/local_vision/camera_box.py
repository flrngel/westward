"""Fit vehicle footprints by reprojecting candidate bodies into the measured camera boxes."""

import math

import cv2
import numpy as np


def body_line_directions(cameras, semantic, rig, boxes):
    """Project straight vehicle-panel edges to the calibrated horizon in each lens."""
    directions = {}
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
    for name, image in cameras.items():
        directions[name] = []
        if not any(label in (2, 5, 7) and min(box[2:]) > 35 for box, label, _ in boxes[name]):
            continue
        gray = cv2.cvtColor(cv2.resize(image, (320, 180)), cv2.COLOR_BGR2GRAY)
        lines = detector.detect(gray)[0]
        if lines is None:
            continue
        spec = rig[name]
        pitch = math.radians(spec["pitch"])
        focal = 160 / math.tan(math.radians(spec["hfov"] / 2))
        horizon = 90 + focal * math.tan(pitch)
        motor = (semantic[name] >= 13) & (semantic[name] <= 15)
        for u0, v0, u1, v1 in lines.reshape(-1, 4):
            dx, dy = float(u1 - u0), float(v1 - v0)
            length = math.hypot(dx, dy)
            u, v = (u0 + u1) / 2, (v0 + v1) / 2
            if length < 15 or abs(dx) < 0.65 * abs(dy) or abs(v - horizon) < 4:
                continue
            if not any(
                motor[max(0, int(v0 + t*dy) - 3):int(v0 + t*dy) + 4,
                      max(0, int(u0 + t*dx) - 3):int(u0 + t*dx) + 4].mean() >= 0.2
                for t in (0.25, 0.5, 0.75)
            ):
                continue
            azimuth = spec["yaw"] + math.degrees(math.atan2(
                ((u - 160) * dy + (horizon - v) * dx) * math.cos(pitch), focal * dy
            ))
            directions[name].append((u0, v0, u1, v1, length, azimuth))
    return directions


def panel_axes(images, directions, rig):
    """A roof edge, sill or window edge constrains heading modulo ninety degrees."""
    per_view = []
    for name, ((x, y, w, h), _) in images.items():
        candidates = [
            (length, angle) for u0, v0, u1, v1, length, angle in directions.get(name, ())
            if x - 2 <= min(u0, u1) and max(u0, u1) <= x + w + 2
            and y - 2 <= min(v0, v1) and max(v0, v1) <= y + h + 2
        ]
        if candidates:
            length, angle = max(candidates)
            per_view.append((rig[name]["yaw"], length, angle))
    pairs = []
    for i, (yaw, length, angle) in enumerate(per_view):
        for other_yaw, other_length, other_angle in per_view[:i]:
            error = (other_angle - angle + 45) % 90 - 45
            if abs(error) <= 7 and math.cos(math.radians(yaw - other_yaw)) < 0.9:
                pairs.append((min(length, other_length), angle + error / 2))
    return max(pairs)[1] if pairs else None


def lamp_components(cameras):
    detections = {}
    for name, image in cameras.items():
        b, g, r = cv2.split(image.astype(np.int16))
        mask = ((r > 120) & (r - g > 64) & (r - b > 70)).astype(np.uint8)
        _, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        scale = 320 / image.shape[1]
        detections[name] = [
            (float(x * scale), float(y * scale), float(w * scale), float(h * scale))
            for (_, _, w, h, area), (x, y) in zip(stats[1:], centroids[1:])
            if area >= 3 and w >= h * 0.65 and area < image.size * 0.006 and w < image.shape[1] * 0.18
        ]
    return detections


def rear_pair(lamps, box):
    """Two outboard red lamps on the same rear face, within this vehicle detection."""
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    lamps = [
        (u, v, sw, sh) for u, v, sw, sh in lamps if x < u < right and y + h * 0.16 < v < bottom - h * 0.15
    ]
    pairs = []
    for u, v, sw, sh in lamps:
        for a, b, aw, ah in lamps:
            if not 0.42 * w < a - u < 0.93 * w or abs(v - b) > max(1.2, 0.11 * (a - u)):
                continue
            if abs((a + u) * 0.5 - (x + right) * 0.5) > w * 0.18 or min(sw, aw) < max(sw, aw) * 0.47:
                continue
            cost = (
                abs((u + a) - (x + right)) / w
                + abs(v - b) / max(2, sh + ah)
                + abs(sw - aw) / max(2, sw + aw)
            )
            pairs.append((cost, ((u, v), (a, b))))
    return min(pairs)[1] if pairs else None


def contact_profile(labels, box):
    # Sample the lower silhouette across the detector, retaining the visible
    # slope of a vehicle side which its bounding rectangle discards.
    x0, y0, x1, y1 = box
    if x1 - x0 < 16 or y1 - y0 < 10:
        return ()
    samples = []
    for u in np.linspace(x0 + 0.08 * (x1 - x0), x1 - 0.08 * (x1 - x0), 7):
        ys = np.arange(max(0, int(y0)), min(180, math.ceil(y1)))
        ids = labels[ys, int(u)]
        inside = ys[(ids >= 13) & (ids <= 16)]
        if len(inside) >= 0.22 * (y1 - y0) and inside[-1] < 178:
            samples.append((u, inside[-1] + 0.5))
    return samples if len(samples) >= 3 else ()


def clipped_panel(labels, box):
    """Include the connected vehicle panel when a side detector finds only its wheel."""
    x, y, r, b = np.rint(box).astype(int)
    if b < 177 or (x > 3 and r < 317) or r <= x or b <= y:
        return box
    motor = ((labels >= 13) & (labels <= 16)).astype(np.uint8)
    _, ids, stats, _ = cv2.connectedComponentsWithStats(motor)
    for label, (left, top, width, height, area) in enumerate(stats[1:], 1):
        if area < 0.45 * motor.size or top + height < 177 or (left > 3 and left + width < 317):
            continue
        if (ids[y:b, x:r] == label).mean() >= 0.38:
            return np.array([min(x, left), min(y, top), max(r, left + width), max(b, top + height)])
    return box


def road_heading(point, roadbeds):
    """Axis of the mapped carriageways at a detection. Intersections can be ambiguous."""
    x, z = point
    headings = []
    for p, s, r, q in roadbeds:
        ax, az = (p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5
        dx, dz = (r[0] + s[0]) * 0.5 - ax, (r[1] + s[1]) * 0.5 - az
        length = math.hypot(dx, dz)
        if length < 0.3:
            continue
        dx /= length
        dz /= length
        along = (x - ax) * dx + (z - az) * dz
        if -1 <= along <= length + 1 and abs((x - ax) * dz - (z - az) * dx) < math.dist(p, q) * 0.5:
            headings.append(math.degrees(math.atan2(dx, dz)))
    if not headings or any(abs((h - headings[0] + 90) % 180 - 90) > 42 for h in headings):
        return None
    doubled = np.radians(2 * np.array(headings))
    return math.degrees(math.atan2(np.sin(doubled).sum(), np.cos(doubled).sum())) / 2


def fit_body(kind, point, images, rig, semantic=None, road_axis=None, lamps=None, directions=None, *, silhouette_fit=False):
    # Generic size priors in metres. Orientation is unsigned without motion.
    length, width, height = {"car": (4.5, 1.85, 1.55), "truck": (5.8, 2.1, 2.6), "bus": (10, 2.5, 3.1)}[
        kind
    ]
    point = np.asarray(point)
    if np.linalg.norm(point) > 48 or not images:
        return None
    # The three front lenses share essentially one optical centre. Their
    # masks can merge the same cars; avoid counting that silhouette repeatedly.
    headings = [math.radians(rig[name]["yaw"]) for name in images]
    angular_baseline = any(math.cos(a - b) < 0.9 for a in headings for b in headings)
    # A car alongside can clip the bottom of every detector rectangle even
    # though several columns still show a tire or sill meeting the road.
    partial = (
        len(images) >= 2 and np.linalg.norm(point) < 14
        and all(b[1] + b[3] > 177 for b, _ in images.values())
        and any(b[2] < 280 and b[3] > 32 for b, _ in images.values())
    )
    use_contours = angular_baseline or partial
    panel_axis = panel_axes(images, directions, rig) if use_contours and directions else None
    cameras = []
    profiles = []
    rear_lamps = []
    for name, (box, score) in images.items():
        x, y, w, h = box
        if score < 0.32 or w < 8 or h < 8:
            continue
        spec = rig[name]
        yaw, pitch = np.radians([spec["yaw"], spec["pitch"]])
        target = np.clip([x, y, x + w, y + h], 0, [320, 180, 320, 180])
        if target[2] - target[0] < 6 or target[3] - target[1] < 6:
            continue
        if partial and semantic is not None and abs(spec["yaw"]) > 45:
            target = clipped_panel(semantic[name], target)
        profiles.append(
            contact_profile(semantic[name], target) if use_contours and semantic is not None else ()
        )
        rear_lamps.append(rear_pair(lamps[name], target) if lamps else None)
        cameras.append(
            (
                spec["position"],
                math.sin(yaw),
                math.cos(yaw),
                math.sin(pitch),
                math.cos(pitch),
                160 / math.tan(math.radians(spec["hfov"] / 2)),
                target,
                score,
            )
        )
    if not cameras:
        return None
    clipped_floor = all(c[6][3] > 177 for c in cameras)
    if clipped_floor and not (partial and len(cameras) >= 2 and any(profiles)):
        return None
    angles = np.arange(0, 180, 15)
    # The ground hit is a near contact, not the centre of the box. Candidate
    # centres span depth and lateral uncertainty, even for an oblique face.
    radius = np.linalg.norm(point)
    # A bus-length body can fit the visible sliver of a passing sedan.
    # Other lenses can contradict that extent even without a second box.
    clipped_close = radius < 11 and any(box[0] < 3 or box[2] > 317 for *_, box, _ in cameras)
    radial = point / max(radius, 0.1)
    lateral = np.array([radial[1], -radial[0]])

    def search(anchor, directions, depths, sides):
        angle, depth, side = np.meshgrid(directions, depths, sides, indexing="ij")
        angle, depth, side = angle.ravel(), depth.ravel(), side.ravel()
        centers = anchor + depth[:, None] * radial + side[:, None] * lateral
        radians = np.radians(angle)
        sin, cos = np.sin(radians)[:, None], np.cos(radians)[:, None]
        right = width / 2 * np.array([-1, 1, 1, -1])
        ahead = length / 2 * np.array([-1, -1, 1, 1])
        px = centers[:, :1] + cos * right + sin * ahead
        pz = centers[:, 1:] - sin * right + cos * ahead
        # Only the tires meet the ground, at the inset axles. Projecting
        # floor-level bumper corners biases the inferred depth and heading.
        # The roof of a passenger car is shorter than its wheelbase.
        # A full-height cuboid lets an implausible heading explain a low roof.
        roof = 0.60 if height < 1.8 else 0.88
        px = np.concatenate(
            [
                px,
                centers[:, :1] + roof * (px - centers[:, :1]),
                centers[:, :1] + 0.68 * (px - centers[:, :1]),
            ],
            axis=1,
        )
        pz = np.concatenate(
            [
                pz,
                centers[:, 1:] + roof * (pz - centers[:, 1:]),
                centers[:, 1:] + 0.68 * (pz - centers[:, 1:]),
            ],
            axis=1,
        )
        heights = np.repeat([0.39, height, 0.0], 4)
        # A visible wheel need not be on the tangent plane under the ego.
        # Estimate a shared vertical displacement from the bottom silhouette
        # in each unclipped view, then use angular body size to resolve range.
        elevation_sum = np.zeros(len(angle))
        weights = np.zeros(len(angle))
        for mount, sy, cy, sp, cp, f, box, score in cameras:
            if box[3] >= 177:
                continue
            fw = sy * (px + mount[0]) + cy * (pz - mount[2])
            q = (90 - box[3]) / f
            required = fw * (q * cp + sp) / (cp - q * sp) + mount[1] - heights
            supported = np.min(fw, axis=1) > 0.45
            elevation_sum += required.max(axis=1) * score * supported
            weights += score * supported
        dist = np.linalg.norm(centers, axis=1)
        limit = 0.06 + 0.075 * np.maximum(0, dist - 5)
        elevation = np.clip(elevation_sum / np.maximum(weights, 0.001), -limit, limit)
        total = np.zeros(len(angle))
        projections = []
        overlaps = []
        for mount, sy, cy, sp, cp, f, box, score in cameras:
            x, z = px + mount[0], pz - mount[2]
            forward = sy * x + cy * z
            horiz = cy * x - sy * z
            y = heights - mount[1] + elevation[:, None]
            d = np.maximum(0.08, cp * forward + sp * y)
            u = 160 + f * horiz / d
            v = 90 - f * (cp * y - sp * forward) / d
            projections.append((u, v, box, score))
            x0, x1 = np.clip(u.min(1), 0, 320), np.clip(u.max(1), 0, 320)
            y0, y1 = np.clip(v.min(1), 0, 180), np.clip(v.max(1), 0, 180)
            if box[0] < 3 or box[2] > 317:
                # At a camera seam the highest and lowest corners may both
                # be outside the image. Clip body edges to the side planes
                # before comparing their visible height to the detector.
                depth = cp * forward + sp * y
                vertical = cp * y - sp * forward
                inside = (u >= 0) & (u <= 320) & (depth > 0.12)
                top = np.where(inside, v, 180.0).min(1)
                bottom = np.where(inside, v, 0.0).max(1)
                ia = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 0, 1, 2, 3]
                ib = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 4, 5, 6, 7, 8, 9, 10, 11]
                for edge in (-160 / f, 160 / f):
                    margin = horiz - edge * depth
                    delta = margin[:, ia] - margin[:, ib]
                    t = margin[:, ia] / np.where(abs(delta) > 1e-5, delta, 1e-5)
                    dep = depth[:, ia] + t * (depth[:, ib] - depth[:, ia])
                    pixel = 90 - f * (
                        vertical[:, ia] + t * (vertical[:, ib] - vertical[:, ia])
                    ) / np.maximum(0.12, dep)
                    valid = (t >= 0) & (t <= 1) & (dep > 0.12)
                    top = np.minimum(top, np.where(valid, pixel, 180).min(1))
                    bottom = np.maximum(bottom, np.where(valid, pixel, 0).max(1))
                y0 = np.clip(top, 0, 180)
                y1 = np.maximum(y0, np.clip(bottom, 0, 180))
            inter = np.maximum(0, np.minimum(x1, box[2]) - np.maximum(x0, box[0])) * np.maximum(
                0, np.minimum(y1, box[3]) - np.maximum(y0, box[1])
            )
            union = (x1 - x0) * (y1 - y0) + (box[2] - box[0]) * (box[3] - box[1]) - inter
            iou = np.where(forward.max(1) > 0.15, inter / np.maximum(1, union), 0)
            total += score * iou
            overlaps.append(iou)
        weight = sum(c[-1] for c in cameras)
        overlap = total / weight
        if silhouette_fit:
            # Each view sees a different clipped face. Maximise the weakest
            # silhouette as well as their mean so a good front box cannot
            # compensate for a bad projection in the pillar camera.
            joint = 0.55 * np.min(overlaps, axis=0) + 0.45 * overlap
            if panel_axis is not None:
                error = (angle - panel_axis + 45) % 90 - 45
                joint -= 0.12 * np.minimum(1, (error / 20) ** 2)
            best = joint.argmax()
            return (centers[best], angle[best], float(overlap[best]), float(joint[best]),
                    float(elevation[best]), min(v[best] for v in overlaps))
        # Retain alternatives with different orientations when the cameras are
        # nearly collocated; box agreement alone cannot resolve their yaw.
        # Parallel windshield rays constrain bearing but have almost no depth
        # baseline. Prefer solutions consistent with the visible wheel plane.
        height_penalty = (0.06 if angular_baseline else 0.17) * np.abs(elevation) / (0.18 + 0.025 * dist)
        order = (overlap - height_penalty).reshape(len(directions), -1)
        keep = np.argsort(order, axis=1)[:, -min(3, order.shape[1]) :]
        idx = (keep + np.arange(len(directions))[:, None] * order.shape[1]).ravel()
        loss = np.zeros(len(idx))
        for profile, (u, v, box, score) in zip(profiles, projections):
            if not profile:
                continue
            # Bumper and axle rectangles provide the lower support boundary.
            u, v = u[idx][:, [0, 1, 2, 3, 8, 9, 10, 11]], v[idx][:, [0, 1, 2, 3, 8, 9, 10, 11]]
            u2, v2 = u[:, [1, 2, 3, 0, 5, 6, 7, 4]], v[:, [1, 2, 3, 0, 5, 6, 7, 4]]
            errs = []
            for x, y in profile:
                frac = (x - u) / np.where(abs(u2 - u) > 0.001, u2 - u, 1.0e-6)
                edge = np.where((frac >= 0) & (frac <= 1), v + frac * (v2 - v), -1.0e4).max(1)
                errs.append(np.minimum(0.5, abs(edge - y) / max(8, box[3] - box[1])))
            loss += score * np.mean(errs, axis=0)
        evidence = overlap[idx] - 2.2 * loss / weight
        evidence -= height_penalty[idx]
        if road_axis is not None:
            # Weak lane-direction prior breaks ties in projected boxes.
            # Strong image evidence still supports diagonal or crossing traffic.
            evidence -= 0.16 * np.sin(np.radians(angle[idx] - road_axis)) ** 2
        if panel_axis is not None:
            difference = (angle[idx] - panel_axis + 45) % 90 - 45
            evidence -= 0.33 * np.minimum(1, (difference / 20) ** 2)
        for pair, (mount, sy, cy, sp, cp, f, box, score) in zip(rear_lamps, cameras):
            if not pair:
                continue
            # Reproject both potential bumper faces. The observed lamp pair
            # constrains range and heading independently of the detector box.
            best = np.full(len(idx), 1.0)
            for end in (-1, 1):
                lamp_x = np.array([-0.37, 0.37]) * width
                x = centers[idx, :1] + end * 0.48 * length * sin[idx] + cos[idx] * lamp_x + mount[0]
                z = centers[idx, 1:] + end * 0.48 * length * cos[idx] - sin[idx] * lamp_x - mount[2]
                fw = sy * x + cy * z
                y = (0.83 if height < 1.8 else 1.12) - mount[1] + elevation[idx, None]
                depth = np.maximum(0.08, cp * fw + sp * y)
                u = 160 + f * (cy * x - sy * z) / depth
                v = 90 - f * (cp * y - sp * fw) / depth
                order = np.argsort(u, axis=1)
                obs = np.asarray(pair)
                err = np.hypot(
                    np.take_along_axis(u, order, 1) - obs[:, 0], np.take_along_axis(v, order, 1) - obs[:, 1]
                )
                facing = end * (
                    (centers[idx, 0] + mount[0]) * sin[idx, 0] + (centers[idx, 1] - mount[2]) * cos[idx, 0]
                )
                best = np.minimum(
                    best, np.where(facing < 0, err.mean(1) / max(3, obs[1, 0] - obs[0, 0]), 1.0)
                )
            evidence -= 1.35 * score * np.minimum(0.5, best) / weight
        if (angular_baseline or clipped_close) and semantic is not None:
            # A body hypothesised from a side view must not project onto bare
            # road in the front camera. Test the opaque belt around its body,
            # including cameras without a detector box.
            belt_x = px[idx, :4]
            belt_z = pz[idx, :4]
            belt_x = np.concatenate((belt_x, 0.5 * (belt_x + np.roll(belt_x, 1, 1))), axis=1)
            belt_z = np.concatenate((belt_z, 0.5 * (belt_z + np.roll(belt_z, 1, 1))), axis=1)
            contradiction, views = np.zeros(len(idx)), np.zeros(len(idx))
            for name, spec in rig.items():
                sy, cy = math.sin(math.radians(spec["yaw"])), math.cos(math.radians(spec["yaw"]))
                sp, cp = math.sin(math.radians(spec["pitch"])), math.cos(math.radians(spec["pitch"]))
                f = 160 / math.tan(math.radians(spec["hfov"] / 2))
                x, z = belt_x + spec["position"][0], belt_z - spec["position"][2]
                fw = sy * x + cy * z
                y = 0.73 - spec["position"][1] + elevation[idx, None]
                depth = cp * fw + sp * y
                divisor = np.maximum(depth, 0.08)
                u = np.rint(160 + f * (cy * x - sy * z) / divisor).astype(int)
                v = np.rint(90 - f * (cp * y - sp * fw) / divisor).astype(int)
                valid = (depth > 0.3) & (u >= 1) & (u < 319) & (v >= 1) & (v < 179)
                ids = semantic[name][v.clip(0, 179), u.clip(0, 319)]
                n = valid.sum(1)
                contradiction += (
                    np.sum(valid & np.isin(ids, [0, 1, 2, 8, 10]), axis=1) / np.maximum(n, 1) * (n >= 2)
                )
                views += n >= 2
            evidence -= 0.65 * contradiction / np.maximum(1, views)
        k = int(evidence.argmax())
        best = idx[k]
        return (
            centers[best],
            angle[best],
            float(overlap[best]),
            float(evidence[k]),
            float(elevation[best]),
            min(v[best] for v in overlaps),
        )

    # YOLOX groups delivery vans and taller box trucks together. Comparing
    # projected sizes avoids explaining a short roof by rotating a long box.
    sizes = [(length, width, height)]
    if kind == "truck":
        sizes.extend([(5.5, 2.0, 2.23), (4.5, 1.85, 1.55)])
    if kind == "bus":
        sizes.extend([(5.5, 2.0, 2.23), (4.5, 1.85, 1.55)])
        if use_contours and radius < 18:
            sizes.append((12.0, 2.55, 3.2))
    if kind == "car" and angular_baseline and radius < 14 and any(
        box[0] < 4 or box[2] > 316 for *_, box, _ in cameras
    ):
        sizes.append((5.5, 2.0, 2.23))
    fits = []
    for length, width, height in sizes:
        depths = [-1, 0, 1.2, 2.4, 3.6]
        if clipped_floor:
            # The range of the bottom image ray is an upper bound.
            depths.extend([-2.5, -4.0, -5.5])
        ranges = []
        for mount, sy, cy, sp, cp, f, box, score in cameras:
            if min(box[0], box[1]) < 2 or box[2] > 318 or box[3] > 177:
                continue
            off = ((box[0] + box[2]) * 0.5 - 160) / f
            optical = f * height / max(5, box[3] - box[1])
            ranges.append(optical * math.hypot(1, off) - radius)
        if ranges and radius > 7:
            d = float(np.median(ranges))
            depths.extend(
                float(np.clip(d + offset, -radius * 0.43, min(22, 52 - radius)))
                for offset in (-1.5, 0, 1.5, 3)
            )
        center, angle, *_ = search(point, angles, depths, [-1.2, -0.6, 0, 0.6, 1.2])
        center, angle, quality, evidence, elevation, worst = search(
            center, angle + np.arange(-12, 13, 6), [-0.5, 0, 0.5], [-0.3, 0, 0.3]
        )
        fits.append((evidence, quality, center, angle, length, width, height, elevation, worst))
    _, quality, center, angle, length, width, height, elevation, worst = max(
        fits, key=lambda result: result[0]
    )
    if quality < 0.58 or (clipped_floor and (quality < 0.70 or worst < 0.45)):
        return None
    return dict(
        center=np.round(center, 2).tolist(),
        axisDeg=round(float(angle % 180), 1),
        lengthM=length,
        widthM=width,
        heightM=height,
        roadHeightRelativeM=round(elevation, 2),
        source="camera box reprojection" if panel_axis is None else "camera boxes and panel directions",
        **({"panelAxisMod90Deg": round(float((panel_axis + 45) % 90 - 45), 1)} if panel_axis is not None else {}),
        view=None,
        boxIoU=round(quality, 3),
        worstViewIoU=round(float(worst), 3),
        cameraCount=len(cameras),
    )


def forward_clearance(body):
    """Nearest forward bumper distance inside the swept width of a straight ego vehicle."""
    theta = math.radians(body["axisDeg"])
    long = np.array([math.sin(theta), math.cos(theta)]) * body["lengthM"] / 2
    side = np.array([math.cos(theta), -math.sin(theta)]) * body["widthM"] / 2
    p = np.asarray(body["center"])
    corners = np.array([p + long + side, p - long + side, p - long - side, p + long - side])
    widths = 1.12
    zs = [z for x, z in corners if abs(x) <= widths]
    for a, b in zip(corners, np.roll(corners, 1, axis=0)):
        for x in (-widths, widths):
            if min(a[0], b[0]) < x < max(a[0], b[0]):
                zs.append(a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]))
    return max(0.0, min(zs) - 2.33) if zs and max(zs) > 0 else None
