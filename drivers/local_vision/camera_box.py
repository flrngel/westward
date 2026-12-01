"""Fit vehicle footprints by reprojecting candidate bodies into the measured camera boxes."""

import math

import numpy as np


def fit_body(kind, point, images, rig):
    # Generic size priors in metres. Orientation is unsigned without motion.
    length, width, height = {"car": (4.5, 1.85, 1.55), "truck": (5.8, 2.1, 2.6), "bus": (10, 2.5, 3.1)}[
        kind
    ]
    point = np.asarray(point)
    if np.linalg.norm(point) > 32 or not images:
        return None
    cameras = []
    for name, (box, score) in images.items():
        x, y, w, h = box
        if score < 0.32 or w < 8 or h < 8:
            continue
        spec = rig[name]
        yaw, pitch = np.radians([spec["yaw"], spec["pitch"]])
        target = np.clip([x, y, x + w, y + h], 0, [320, 180, 320, 180])
        if target[2] - target[0] < 6 or target[3] - target[1] < 6:
            continue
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
        total = np.zeros(len(angle))
        for mount, sy, cy, sp, cp, f, box, score in cameras:
            x, z = px + mount[0], pz - mount[2]
            forward = sy * x + cy * z
            horiz = cy * x - sy * z
            us, vs = [], []
            for y in (-mount[1], height - mount[1]):
                d = np.maximum(0.08, cp * forward + sp * y)
                us.append(160 + f * horiz / d)
                vs.append(90 - f * (cp * y - sp * forward) / d)
            u, v = np.concatenate(us, axis=1), np.concatenate(vs, axis=1)
            x0, x1 = np.clip(u.min(1), 0, 320), np.clip(u.max(1), 0, 320)
            y0, y1 = np.clip(v.min(1), 0, 180), np.clip(v.max(1), 0, 180)
            inter = np.maximum(0, np.minimum(x1, box[2]) - np.maximum(x0, box[0])) * np.maximum(
                0, np.minimum(y1, box[3]) - np.maximum(y0, box[1])
            )
            union = (x1 - x0) * (y1 - y0) + (box[2] - box[0]) * (box[3] - box[1]) - inter
            total += score * np.where(forward.max(1) > 0.15, inter / np.maximum(1, union), 0)
        best = int(total.argmax())
        return centers[best], angle[best], float(total[best] / sum(c[-1] for c in cameras))

    # YOLOX groups delivery vans and taller box trucks together. Comparing
    # projected sizes avoids explaining a short roof by rotating a long box.
    sizes = [(length, width, height)]
    if kind == "truck":
        sizes.append((5.4, 2.0, 2.1))
    fits = []
    for length, width, height in sizes:
        center, angle, _ = search(point, angles, [-1, 0, 1.2, 2.4, 3.6], [-1.2, -0.6, 0, 0.6, 1.2])
        center, angle, quality = search(
            center, angle + np.arange(-12, 13, 6), [-0.5, 0, 0.5], [-0.3, 0, 0.3]
        )
        fits.append((quality, center, angle, length, width))
    quality, center, angle, length, width = max(fits, key=lambda result: result[0])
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
