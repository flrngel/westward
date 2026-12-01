"""Measure thin road paint in the camera image before it is lost to BEV cell sampling."""

import math

import cv2
import numpy as np

from .surround_scene import RIG


def camera_markings(name, bgr, road, detections):
    h, w = bgr.shape[:2]
    support = cv2.resize(road.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    for (x, y, bw, bh), label, score in detections:
        if label not in (0, 1, 2, 3, 5, 7) or score < 0.30:
            continue
        scale = w / (640 if name in ("front-main", "front-wide") else 320)
        a, b, c, d = np.rint(np.array([x, y, x + bw, y + bh]) * scale).astype(int)
        support[max(0, b - 1) : min(h, d + 2), max(0, a - 1) : min(w, c + 2)] = 0
    blue, green, red = cv2.split(bgr.astype(np.int16))
    white = (np.minimum(np.minimum(blue, green), red) > 146) & (np.ptp(bgr, axis=2) < 38)
    yellow = (red > 146) & (green > 112) & (green - blue > 36) & (red - green < 82)
    spec = RIG[name]
    f = w / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    yaw, pitch = np.radians([spec["yaw"], spec["pitch"]])
    result = []
    for mask, kind in ((white, "white"), (yellow, "yellow")):
        count, labels, stats, _ = cv2.connectedComponentsWithStats((mask & (support > 0)).astype(np.uint8))
        for i, (left, top, wi, hi, area) in enumerate(stats[1:count], 1):
            if area < 4 or max(wi, hi) < 4 or area > w * h * 0.07:
                continue
            ys, xs = np.nonzero(labels[top : top + hi, left : left + wi] == i)
            up = (h / 2 - top - ys - 0.5) / f
            vertical = math.sin(pitch) + up * math.cos(pitch)
            valid = vertical < -0.04
            if np.count_nonzero(valid) < 4:
                continue
            depth = -spec["position"][1] / vertical[valid]
            forward = depth * (math.cos(pitch) - up[valid] * math.sin(pitch))
            side = (left + xs[valid] + 0.5 - w / 2) / f * depth
            points = np.column_stack(
                [
                    side * math.cos(yaw) + forward * math.sin(yaw) - spec["position"][0],
                    forward * math.cos(yaw) - side * math.sin(yaw) + spec["position"][2],
                ]
            )
            center = points.mean(0)
            offset = points - center
            _, _, axes = np.linalg.svd(offset, full_matrices=False)
            long, side = (offset @ axes.T).T
            low, high = np.quantile(long, [0.03, 0.97])
            span = high - low
            width = np.quantile(side, 0.94) - np.quantile(side, 0.06)
            if 0.42 <= span <= 22 and width <= 0.45 and span > 3.2 * max(0.06, width):
                result.append(
                    dict(
                        kind=kind,
                        points=np.round([center + low * axes[0], center + high * axes[0]], 2).tolist(),
                        view=name,
                    )
                )
    return result
