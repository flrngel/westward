"""Measure an unlit vehicle rear from corresponding lamp housings in calibrated lenses."""

import math
from itertools import combinations

import cv2
import numpy as np


def rear_panels(image, spec, *, saturated=False):
    height, width = image.shape[:2]
    blue, green, red = cv2.split(image.astype(np.int16))
    excess = red - np.maximum(green, blue)
    lenses = (red > 22) & (red < 140) & (excess > 14)
    # In shade a tan van can satisfy the absolute red threshold over its
    # entire body. Separate saturated sockets from the warm paint before
    # checking the full three-lamp pattern in two independent lenses.
    if saturated:
        lenses &= excess * 2 > red
    _, _, stats, centers = cv2.connectedComponentsWithStats(lenses.astype(np.uint8))
    vertical, horizontal = [], []
    for (_, _, w, h, area), (u, v) in zip(stats[1:], centers[1:]):
        if area < 3 or area < 0.52 * w * h:
            continue
        if h >= 1.7 * w and v > 0.36 * height:
            vertical.append((u, v, w, h))
        elif w >= 2 * h:
            horizontal.append((u, v, w, h))

    focal = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    panels = []
    for first, second in combinations(vertical, 2):
        left, right = sorted((first, second))
        span = right[0] - left[0]
        if span < max(12, focal * 1.55 / 24) or abs(left[1] - right[1]) > 0.08 * span:
            continue
        if not (0.16 * span < min(left[3], right[3]) <= max(left[3], right[3]) < 0.46 * span):
            continue
        if min(left[3], right[3]) < 0.7 * max(left[3], right[3]) or max(left[2], right[2]) > 0.14 * span:
            continue
        u, v = (left[0] + right[0]) / 2, (left[1] + right[1]) / 2
        depth = focal * 1.55 / span
        side = (u - width / 2) * depth / focal - spec["position"][0]
        if abs(side) > 1.8:
            continue
        high = next((p for p in horizontal if abs(p[0] - u) < 0.08 * span
                     and 0.30 * span < v - p[1] < 0.75 * span and 0.07 * span < p[2] < 0.31 * span), None)
        if high is None:
            continue
        # Each red housing must stand out against the adjacent sheet metal.
        # The two inset areas must belong to one continuous, similarly painted panel.
        inside = []
        for lamp, direction in ((left, 1), (right, -1)):
            x, y = round(lamp[0]), round(lamp[1])
            inner = round(lamp[0] + direction * 0.15 * span)
            if excess[y, x] - excess[y, inner] < 21:
                break
            rows = np.linspace(high[1] + 0.17 * span, v, 5).round().astype(int)
            inside.append(image[rows, inner].astype(int))
        if len(inside) != 2 or np.median(np.max(abs(inside[0] - inside[1]), axis=1)) > 27:
            continue
        top = max(0, high[1] - 0.08 * span)
        bottom = min(height, v + 0.43 * span)
        x0, x1 = max(0, left[0] - 0.09 * span), min(width, right[0] + 0.09 * span)
        landmarks = [[round(float(k) * 320 / width, 2) for k in lamp] for lamp in (left, right)]
        panels.append(dict(imageBox=[round(float(k), 2) for k in (x0, top, x1 - x0, bottom - top)],
                           lamps=landmarks,
                           gapM=round(max(0., depth + spec["position"][2] - 2.33), 2),
                           rightM=round(float(side), 2)))
    return panels


def confirmed_rear_panel(cameras, rig, *, saturated=False):
    # Use the wide lens near clipping distance and the longer lenses farther out.
    candidates = {name: rear_panels(cameras[name], rig[name], saturated=saturated)
                  for name in ("front-main", "front-narrow", "front-wide")}
    confirmed = []
    for first, second in combinations(candidates, 2):
        for a in candidates[first]:
            for b in candidates[second]:
                if abs(a["rightM"] - b["rightM"]) > .23 or abs(a["gapM"] - b["gapM"]) > .25 + .06 * a["gapM"]:
                    continue
                confirmed.append((a["gapM"], first, second, a, b))
    if not confirmed:
        return None if saturated else confirmed_rear_panel(cameras, rig, saturated=True)
    _, first, second, a, b = min(confirmed, key=lambda pair: pair[0])
    return dict(gapM=a["gapM"], rightM=a["rightM"], boxes={first: a["imageBox"], second: b["imageBox"]},
                lamps={first: a["lamps"], second: b["lamps"]})
