"""Compact forward-scene evidence from mounted images and reconstructed signal heads."""

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

CONTRACT = "mounted-driving-context-v2"
WEIGHTS = Path(__file__).with_name("upright-appearance.npz")
WINDOW_HEIGHTS = (25, 32, 40, 50, 62, 76, 92, 112, 136, 164, 194)
HORIZON_PX = 109
DESCRIPTION = (
    "forwardContext describes visual evidence in the forward view. An upright appearance match "
    "can be a person or scenery. Bearing is positive to the right; windowHeightPx is the matched "
    "window height in the 432-pixel-wide forward view. A near-axis light may face another lane. Check the image and its recent "
    "motion when choosing whether to brake, hold, or proceed.\n"
)


@lru_cache(maxsize=1)
def descriptor():
    return cv2.HOGDescriptor((24, 48), (12, 12), (6, 6), (6, 6), 9)


def appearance_features(front, center, height):
    width = round(height * 0.5)
    left = int(center) - width // 2
    top = round(HORIZON_PX - 0.25 * height)
    if left < 0 or left + width > front.shape[1] or top < 0:
        return None
    crop = front[top : top + height, left : left + width]
    small = cv2.resize(
        crop,
        (24, 48),
        interpolation=cv2.INTER_AREA if height >= 48 else cv2.INTER_LINEAR,
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    colors = cv2.resize(
        cv2.cvtColor(small, cv2.COLOR_BGR2LAB), (6, 12), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    colors[:, :, 0] = (colors[:, :, 0] - colors[:, :, 0].mean()) / 110
    colors[:, :, 1:] = (colors[:, :, 1:] - 128) / 48
    return np.concatenate((descriptor().compute(gray).ravel(), colors.ravel()))


def best_appearance(front, theta, bias):
    features, windows = [], []
    for h in WINDOW_HEIGHTS:
        for x in range(25, 422, max(5, int(0.13 * h))):
            sample = appearance_features(front, x, h)
            if sample is not None:
                features.append(sample)
                windows.append((x, h))
    scores = np.einsum("ij,j->i", np.asarray(features), theta) + bias
    i = int(scores.argmax())
    return float(scores[i]), windows[i]


@lru_cache(maxsize=1)
def weights():
    with np.load(WEIGHTS, allow_pickle=False) as data:
        return data["theta"], float(data["b"]), float(data["threshold"])


def source_hashes():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__), WEIGHTS)
    }


def forward_heads(heads):
    candidates = []
    for head in heads:
        x, z = head["xzM"]
        if z <= 0 or not {"front-main", "front-narrow"}.intersection(head["views"]):
            continue
        angle = math.degrees(math.atan2(x, z))
        if abs(angle) > 20:
            continue
        candidates.append(
            {
                "aspect": head["aspect"],
                "bearingDeg": round(angle, 1),
                "views": len(head["views"]),
            }
        )
    candidates.sort(key=lambda h: (abs(h["bearingDeg"]), -h["views"]))
    return candidates[:2]


def add_context(media, prompt):
    header, state_text = prompt.rsplit("\n", 1)
    state = json.loads(state_text)
    if "frontMotion" not in state or "forwardContext" in state:
        raise ValueError("Expected one mounted front-motion projection")
    mosaic = cv2.imdecode(np.frombuffer(media, np.uint8), cv2.IMREAD_COLOR)
    if mosaic is None or mosaic.shape != (540, 864, 3):
        raise ValueError("Expected the mounted-camera D1 mosaic")
    theta, bias, minimum = weights()
    score, (x, height) = best_appearance(mosaic[:243, :432], theta, bias)
    upright = None
    if score >= minimum:
        upright = {
            "margin": round(score, 2),
            "bearingDeg": round(math.degrees(math.atan2(x - 216, 463)), 1),
            "windowHeightPx": height,
        }
    state["forwardContext"] = {
        "uprightAppearance": upright,
        "nearAxisLights": forward_heads(state["signalHeads"]),
    }
    return media, header + "\n" + DESCRIPTION + json.dumps(
        state, separators=(",", ":"), allow_nan=False
    )
