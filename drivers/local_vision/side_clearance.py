"""Measure a roadside wall across overlapping vehicle cameras using plane-sweep stereo."""

import math

import cv2
import numpy as np


def paired_edge(markings, side, *, slope_tolerance=0.035):
    """Find the same near-straight edge stripe ahead of and behind the car."""
    sign = 1 if side == "right" else -1
    front, rear = [], []
    for mark in markings:
        (x1, z1), (x2, z2) = mark["points"]
        if mark["kind"] != "white" or abs(z2 - z1) < 3:
            continue
        slope = sign * (x2 - x1) / (z2 - z1)
        offset = sign * x1 - slope * z1
        if not 1.45 < offset < 2.95 or abs(slope) > 0.09:
            continue
        lo, hi = sorted((z1, z2))
        if mark["view"] in ("front-main", "front-wide") and lo <= 6.5 and hi >= 8:
            front.append((offset, slope, hi))
        if mark["view"] == side + "-repeater" and lo <= -3.4 and hi >= -0.8:
            rear.append((offset, slope))
    for offset, slope, end in sorted(front):
        for rear_offset, rear_slope in rear:
            if abs(offset - rear_offset) < 0.12 and abs(slope - rear_slope) < slope_tolerance:
                return (offset + rear_offset) / 2, (slope + rear_slope) / 2, end
    return None


def sample_planes(image, spec, x, y, z, *, interpolation=cv2.INTER_LINEAR):
    """Row i contains projections of the same world samples on candidate plane i."""
    yaw, pitch = np.radians([spec["yaw"], spec["pitch"]])
    sx, sy, sz = spec["position"]
    right, up, along = x + sx, y - sy, z - sz
    forward = right * math.sin(yaw) + along * math.cos(yaw)
    depth = forward * math.cos(pitch) + up * math.sin(pitch)
    focal = 160 / math.tan(math.radians(spec["hfov"] / 2))
    scale = focal / np.maximum(0.1, depth)
    u = 160 + scale * (right * math.cos(yaw) - along * math.sin(yaw))
    v = 90 - scale * (up * math.cos(pitch) - forward * math.sin(pitch))
    inside = (depth > 0.15) & (u > 2) & (u < 317) & (v > 2) & (v < 177)
    return cv2.remap(image, u.astype("f"), v.astype("f"), interpolation), inside


def stereo_distance(left, right, distances, color):
    # A small piece of high-contrast paint under the wall can dominate
    # correlation on the wrong plane. Compare texture on the upright face.
    a, a_visible = left
    b, b_visible = right
    visible = a_visible & b_visible
    intensity_a, intensity_b = a[:, :, 0].astype("f"), b[:, :, 0].astype("f")
    face = visible & (abs(intensity_a - color) < 21) & (abs(intensity_b - color) < 21)
    count = face.sum(axis=1).clip(1)
    valid = (count >= 58) & (count > 0.86 * visible.sum(axis=1))
    # The first lens in each pair is a side camera. Require segmentation
    # to identify its matched pixels as building, wall, or fence.
    valid &= (face & (a[:, :, 1] >= 224)).sum(axis=1) > 0.8 * count
    centered_a = (intensity_a - ((intensity_a * face).sum(axis=1) / count)[:, None]) * face
    centered_b = (intensity_b - ((intensity_b * face).sum(axis=1) / count)[:, None]) * face
    energy_a = (centered_a ** 2).sum(axis=1)
    energy_b = (centered_b ** 2).sum(axis=1)
    valid &= (energy_a > 3 * count) & (energy_b > 3 * count)
    valid &= (abs(intensity_a - intensity_b) * face).sum(axis=1) < 6 * count
    scores = (centered_a * centered_b).sum(axis=1) / np.sqrt(np.maximum(0.01, energy_a * energy_b))
    scores[~valid] = -1
    best = scores.argmax()
    rivals = abs(distances - distances[best]) > 0.16
    if scores[best] >= 0.48 and scores[best] - max(0, scores[rivals].max()) >= 0.10:
        return float(distances[best])
    return None


def measure_side_wall(side, markings, color, cameras, semantic, rig):
    edge = paired_edge(markings, side)
    if edge is None or not semantic:
        return None
    offset, slope, end = edge
    sign = 1 if side == "right" else -1
    pillar, repeater = side + "-pillar", side + "-repeater"
    images = {}
    for name in (pillar, repeater, "rear", "front-wide"):
        gray = cv2.cvtColor(cv2.resize(cameras[name], (320, 180)), cv2.COLOR_BGR2GRAY)
        structure = np.isin(semantic[name], [2, 3, 4]).astype(np.uint8) * 255
        images[name] = np.dstack((gray, structure))
    face_gray = float(cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_BGR2GRAY)[0, 0])
    distances = offset + np.arange(-0.86, 0.89, 0.035)
    measurements = []
    for a, b, near, far in (
        (pillar, "front-wide", 1.0, 5.0),
        (pillar, repeater, -1.0, 0.55),
        (repeater, "rear", -7.5, -3.0),
    ):
        z, y = np.meshgrid(np.linspace(near, far, 48), np.linspace(0.30, 1.65, 12))
        z, y = z.reshape(1, -1), y.reshape(1, -1)
        x = sign * (distances[:, None] + slope * z)
        left = sample_planes(images[a], rig[a], x, y, z)
        right = sample_planes(images[b], rig[b], x, y, z)
        measured = stereo_distance(left, right, distances, face_gray)
        if measured is None:
            return None
        measurements.append(measured)
    face = min(measurements)
    if max(measurements) - face > 0.18 or not offset + 0.06 < face < offset + 0.85:
        return None
    return dict(faceM=round(face, 3), paintM=round(offset, 3), slope=round(slope, 4), endM=round(min(end, 12), 2))


def continuous_shoulder(side, markings, cameras, color, hits):
    """Distinguish terrain filling a pillar view from an unclassified vehicle flank."""
    if any(h.get("box") and h["camera"] in (side+"-pillar", side+"-repeater")
           and -6 < h["p"][1] < 8 and abs(h["p"][0]) < 5 for h in hits):
        return False
    # Require the camera-facing shoulder material on both sides and out
    # beyond the stripe in the forward view. Never clear a discrete object.
    def fraction(image):
        sample = cv2.resize(image, (80, 45), interpolation=cv2.INTER_AREA)
        return np.mean(np.max(np.abs(sample.astype(np.float32) - color), axis=2) < 20)
    flank = cameras[side+"-pillar"]
    other = cameras[("right" if side == "left" else "left")+"-pillar"]
    if fraction(flank) < .38 or fraction(other) < .25:
        return False
    wide = cameras["front-wide"]
    edge = wide[95:157, :70] if side == "left" else wide[95:157, -70:]
    if not edge.size or fraction(edge) < .35:
        return False
    front, back = [], []
    sign = 1 if side == "right" else -1
    for mark in markings:
        if mark["kind"] != "white":
            continue
        (x, z), (xx, zz) = sorted(mark["points"], key=lambda p:p[1])
        if zz-z < 2.4 or abs(xx-x) > .18*(zz-z):
            continue
        if mark["view"] in ("front-main", "front-wide") and 0 < z < 7 and zz > 5:
            front.append(sign*x)
        if mark["view"] in (side+"-repeater", "rear") and z < -3 and -5 < zz < .8:
            back.append(sign*xx)
    return any(1.65 < a < 3 and 1.65 < b < 3 and abs(a-b) < .60 for a in front for b in back)
