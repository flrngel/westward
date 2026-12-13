"""Observe a braking vehicle that just overtook us while it is still outside the front lane."""

import math
from itertools import combinations

import cv2
import numpy as np


def brake_face(image, box):
    x, y, w, h = map(round, box)
    crop = image[max(y, 0) : y + h, max(x, 0) : x + w]
    if min(crop.shape[:2]) < 15 or h < 20 or w < 28:
        return False
    b, g, r = cv2.split(crop.astype(np.int16))
    red = (r > 133) & (r > g + 53) & (r > b + 49)
    _, _, stats, centers = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    lamps = []
    strips = []
    for (left, top, dx, dy, area), (u, v) in zip(stats[1:], centers[1:], strict=True):
        if area < 4 or dy > 0.32 * h or dx > 0.42 * w:
            continue
        peak = r[top : top + dy, left : left + dx].max()
        if peak >= 205 and area >= 9 and 0.23 * h < v < 0.74 * h:
            lamps.append((u, v))
        if dx >= 1.8 * dy and 0.08 * h < v < 0.48 * h:
            strips.append((u, v))
    for a, c in combinations(lamps, 2):
        width = abs(c[0] - a[0])
        if not 0.2 * w < width < 0.9 * w or abs(a[1] - c[1]) > 0.13 * h:
            continue
        mid = (a[0] + c[0]) / 2
        low = (a[1] + c[1]) / 2
        if any(abs(mid - u) < 0.24 * width and 0.12 * h < low - v < 0.48 * h for u, v in strips):
            return True
    return False


def update(history, tracks, now, image):
    current = {}
    for track in tracks:
        if (
            track["kind"] not in ("car", "truck", "bus")
            or track["ageS"] > 0.2
            or track.get("cycleAmbiguous")
        ):
            continue
        key = track["id"]
        x = track["rightM"]
        z = track["forwardM"]
        gain = track.get("relativeForwardMps")
        if not (1.5 < abs(x) < 5 and -7 < z < 12) or gain is None:
            continue
        last, lit = history.get(key, (-math.inf, -math.inf))
        box = track.get("imageBoxes", {}).get("front-wide")
        if (
            not track["ageS"]
            and gain >= 1.5
            and any("pillar" in v or "repeater" in v for v in track["views"])
        ):
            last = now
        if now - last > 1.5 and now - lit > 0.5:
            continue
        if not track["ageS"] and box and 2 < z < 10 and gain < 1 and brake_face(image, box):
            lit = now
        if now - lit <= 0.5:
            track["passingBrakeAgeS"] = round(now - lit, 2)
        current[key] = last, lit
    return current


def braking(track, speed):
    if "passingBrakeAgeS" not in track or speed < 2.5 or track["forwardM"] < 0:
        return
    # Predict a stop beside the rear quarter if a braking pass turns in.
    clearance = max(0.6, track["forwardM"] - 2.33)
    return {
        "actor": track["id"],
        "timeS": round(clearance / speed, 3),
        "decelMps2": min(6.0, speed * speed / (2 * clearance)),
        "brakeLampAgeS": track["passingBrakeAgeS"],
    }
