"""Fit vehicle footprints by reprojecting candidate bodies into the measured camera boxes."""

import math

import numpy as np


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


def fit_body(kind, point, images, rig, semantic=None):
    # Generic size priors in metres. Orientation is unsigned without motion.
    length, width, height = {"car": (4.5, 1.85, 1.55), "truck": (5.8, 2.1, 2.6), "bus": (10, 2.5, 3.1)}[
        kind
    ]
    point = np.asarray(point)
    if np.linalg.norm(point) > 32 or not images:
        return None
    # The three front lenses share essentially one optical centre. Their
    # masks can merge the same cars; avoid counting that silhouette repeatedly.
    headings = [math.radians(rig[name]["yaw"]) for name in images]
    angular_baseline = any(math.cos(a - b) < 0.9 for a in headings for b in headings)
    cameras = []
    profiles = []
    for name, (box, score) in images.items():
        x, y, w, h = box
        if score < 0.32 or w < 8 or h < 8:
            continue
        spec = rig[name]
        yaw, pitch = np.radians([spec["yaw"], spec["pitch"]])
        target = np.clip([x, y, x + w, y + h], 0, [320, 180, 320, 180])
        if target[2] - target[0] < 6 or target[3] - target[1] < 6:
            continue
        profiles.append(
            contact_profile(semantic[name], target) if angular_baseline and semantic is not None else ()
        )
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
    if not cameras or all(c[6][3] > 177 for c in cameras):
        return None
    angles = np.arange(0, 180, 15)
    # The ground hit is a near contact, not the centre of the box. Candidate
    # centres span depth and lateral uncertainty, even for an oblique face.
    radius = np.linalg.norm(point)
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
        px = np.concatenate([px, px, centers[:, :1] + 0.68 * (px - centers[:, :1])], axis=1)
        pz = np.concatenate([pz, pz, centers[:, 1:] + 0.68 * (pz - centers[:, 1:])], axis=1)
        heights = np.repeat([0.39, height, 0.0], 4)
        total = np.zeros(len(angle))
        projections = []
        for mount, sy, cy, sp, cp, f, box, score in cameras:
            x, z = px + mount[0], pz - mount[2]
            forward = sy * x + cy * z
            horiz = cy * x - sy * z
            y = heights - mount[1]
            d = np.maximum(0.08, cp * forward + sp * y)
            u = 160 + f * horiz / d
            v = 90 - f * (cp * y - sp * forward) / d
            projections.append((u, v, box, score))
            x0, x1 = np.clip(u.min(1), 0, 320), np.clip(u.max(1), 0, 320)
            y0, y1 = np.clip(v.min(1), 0, 180), np.clip(v.max(1), 0, 180)
            inter = np.maximum(0, np.minimum(x1, box[2]) - np.maximum(x0, box[0])) * np.maximum(
                0, np.minimum(y1, box[3]) - np.maximum(y0, box[1])
            )
            union = (x1 - x0) * (y1 - y0) + (box[2] - box[0]) * (box[3] - box[1]) - inter
            total += score * np.where(forward.max(1) > 0.15, inter / np.maximum(1, union), 0)
        weight = sum(c[-1] for c in cameras)
        overlap = total / weight
        # Retain alternatives with different orientations when the cameras are
        # nearly collocated; box agreement alone cannot resolve their yaw.
        order = overlap.reshape(len(directions), -1)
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
        if angular_baseline and semantic is not None:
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
                y = 0.73 - spec["position"][1]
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
        return centers[best], angle[best], float(overlap[best]), float(evidence[k])

    # YOLOX groups delivery vans and taller box trucks together. Comparing
    # projected sizes avoids explaining a short roof by rotating a long box.
    sizes = [(length, width, height)]
    if kind == "truck":
        sizes.extend([(5.5, 2.0, 2.23), (5.5, 2.0, 2.36)])
    if kind == "bus":
        sizes.extend([(5.5, 2.0, 2.23), (4.5, 1.85, 1.55)])
    fits = []
    for length, width, height in sizes:
        center, angle, _, _ = search(point, angles, [-1, 0, 1.2, 2.4, 3.6], [-1.2, -0.6, 0, 0.6, 1.2])
        center, angle, quality, evidence = search(
            center, angle + np.arange(-12, 13, 6), [-0.5, 0, 0.5], [-0.3, 0, 0.3]
        )
        fits.append((evidence, quality, center, angle, length, width))
    _, quality, center, angle, length, width = max(fits, key=lambda result: result[0])
    if quality < 0.58:
        return None
    return dict(
        center=np.round(center, 2).tolist(),
        axisDeg=round(float(angle % 180), 1),
        lengthM=length,
        widthM=width,
        source="camera box reprojection",
        view=None,
        boxIoU=round(quality, 3),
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
