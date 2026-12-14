"""Locate the near end of a tracked bus when its detector box clips out of view."""

import math

import cv2
import numpy as np

from .roadside_depth import stereo_samples
from .side_clearance import sample_planes


def painted(pixels, paint):
    rgb = pixels.astype(float)[..., ::-1]
    value = rgb.mean(axis=-1)
    chroma = rgb - value[..., None]
    return (np.max(abs(chroma - (paint - paint.mean())), axis=-1) < 9) & (abs(value - paint.mean()) < 52)


def measure_bus_face(cameras, rig, predicted, body, paint):
    side = "left" if predicted[0] < 0 else "right"
    pair = ("front-wide", side + "-pillar")
    points, _, a, b, _ = stereo_samples(cameras, rig, pair)
    x, y, z = points.T
    paint = np.asarray(paint)
    expected_z = predicted[1] - body["lengthM"] / 2
    seen = ((abs(x - predicted[0]) < 3.0) & (x * np.sign(predicted[0]) > 0.4)
            & (abs(z - expected_z) < 3) & (z > 1) & (z < 10)
            & (y > 0.35) & (y < 2.2) & painted(a, paint) & painted(b, paint))
    points = points[seen]
    if len(points) < 45:
        return None
    bins, edges = np.histogram(points[:, 2], np.arange(1, 10.4, 0.3))
    depth = edges[bins.argmax()] + 0.15
    px, py, pz = points[abs(points[:, 2] - depth) < 0.4].T
    if np.ptp(px) < 0.65 or np.ptp(py) < 0.75:
        return None
    slope, intercept = np.polyfit(px, pz, 1)
    fit = abs(pz - slope * px - intercept) < 0.13
    if fit.sum() < 35 or np.ptp(px[fit]) < 0.55:
        return None
    slope, intercept = np.polyfit(px[fit], pz[fit], 1)
    if abs(slope) > 0.30:
        return None
    # Stereo measures depth on the painted surface. Project that plane into
    # the wider lenses to measure its full width, including its nearer corner.
    xx, yy = np.meshgrid(np.arange(predicted[0] - 3.6, predicted[0] + 3.6, 0.055), np.linspace(0.55, 1.75, 22))
    zz = intercept + slope * xx
    coverage = []
    for view in (*pair, "front-main", "front-narrow"):
        pixels, visible = sample_planes(cv2.resize(cameras[view], (320, 180)), rig[view], xx, yy, zz)
        coverage.append(visible & painted(pixels, paint))
    columns = np.any(coverage, axis=0).mean(axis=0) > 0.46
    changes = np.diff(np.r_[False, columns, False].astype(int))
    for lo, hi in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        left, right = xx[0, lo], xx[0, hi - 1]
        width = (right - left) * math.hypot(1, slope)
        if not 2.15 < width < 2.85 or not left < np.median(px) < right:
            continue
        mid = (left + right) / 2
        nose = np.array([mid, intercept + slope * mid])
        axis = np.array([slope, -1]) / math.hypot(1, slope)
        center = nose - axis * body["lengthM"] / 2
        if np.linalg.norm(center - predicted) > 3.2:
            continue
        return {**body, "center": center.round(2).tolist(), "axisDeg": round(math.degrees(math.atan2(*axis)), 1),
                "widthM": round(max(body["widthM"], width), 2), "stereoFaceViews": list(pair),
                "source": "stereo depth and visible bus end panel", "cameraCount": 2,
                "boxIoU": 0.0, "worstViewIoU": 0.0}
    return None
