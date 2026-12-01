"""Read small vertical signal heads using their lamp stack and agreement across front lenses."""

import math

import cv2
import numpy as np

from .surround_scene import RIG


def lamp_bearings(image, name):
    height, width = image.shape[:2]
    spec = RIG[name]
    f = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    hsv = cv2.cvtColor(image[: height // 2], cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    active = (sat > 105) & (val > 115)
    value = image[: height // 2].max(2)
    dark = value < 78
    heads = []
    for aspect, color, index in (
        ("red", (hue < 9) | (hue > 173), 0),
        ("amber", (hue >= 10) & (hue < 32), 1),
        ("green", (hue >= 35) & (hue <= 94), 2),
    ):
        count, _, stats, centers = cv2.connectedComponentsWithStats((active & color).astype(np.uint8))
        for k in range(1, count):
            x, y, w, h, area = stats[k]
            if not (2 <= area <= 85 and 0.45 <= w / h <= 2.0 and max(w, h) < 13 and area >= 0.45 * w * h):
                continue
            u, v = centers[k]
            if abs(u - width / 2) > 0.36 * width or v < 2:
                continue
            # Only a three-lamp black housing can support a signal reading.
            # Test the dark rim as well as the two inactive lamp sockets.
            valid = False
            for pitch in (1.5, 2.0, 2.5):
                step = max(2.0, h * pitch)
                top = round(v - (index + 0.55) * step)
                bottom = round(v + (2.55 - index) * step)
                left = round(u - 0.85 * w)
                right = round(u + 0.85 * w) + 1
                if top < 1 or bottom > dark.shape[0] - 1 or left < 1 or right >= width:
                    continue
                panel = dark[top:bottom, left:right]
                if panel.mean() < 0.61:
                    continue
                sockets = [round(v + (i - index) * step) for i in range(3) if i != index]
                if not all(dark[q, round(u)] for q in sockets):
                    continue
                outside = np.concatenate(
                    [value[top:bottom, max(0, left - 2)], value[top:bottom, min(width - 1, right + 1)]]
                )
                if np.median(outside) < np.percentile(value[top:bottom, left:right], 30) + 9:
                    continue
                valid = True
                break
            if valid:
                heads.append(
                    (
                        aspect,
                        math.atan2(u - width / 2, f),
                        math.atan2(height / 2 - v, f) + math.radians(spec["pitch"]),
                    )
                )
    return heads


def small_signal(cameras):
    main = lamp_bearings(cameras["front-main"], "front-main")
    if not main:
        return None
    narrow = lamp_bearings(cameras["front-narrow"], "front-narrow")
    matches = [
        a for a, x, y in main if any(a == b and math.hypot(x - u, y - v) < 0.016 for b, u, v in narrow)
    ]
    if matches and len(set(matches)) == 1:
        return dict(aspect=matches[0], source="matched lamp housings", views=["front-main", "front-narrow"])
    return None
