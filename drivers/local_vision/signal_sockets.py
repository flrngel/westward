"""Register the lower socket across front cameras when a complete housing is unavailable in one view."""

import math
import cv2
import numpy as np
from drivers.local_vision.surround_scene import RIG

EYES = ("front-main", "front-narrow", "front-wide")


def lens(im, n):
    h, w = im.shape[:2]
    r = RIG[n]
    p = math.radians(r["pitch"])
    return (
        w,
        h,
        w / (2 * math.tan(math.radians(r["hfov"] / 2))),
        math.sin(p),
        math.cos(p),
        *r["position"],
    )


def project(opt, pos):
    w, h, f, s, c, ox, oy, oz = opt
    x, y, z = pos
    zz = (z - oz) * c + (y - oy) * s
    if zz < 1:
        return None
    return (
        w * 0.5 + f * (x + ox) / zz,
        h * 0.5 - f * ((y - oy) * c - (z - oz) * s) / zz,
        f / zz,
    )


def patch(im, u, v, size):
    x, y = round(u), round(v)
    r = max(0, round(size))
    h, w = im.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return None
    return im[max(0, y - r) : min(h, y + r + 1), max(0, x - r) : min(w, x + r + 1)]


def pattern(im, opt, pos):
    proj = project(opt, pos)
    if proj is None:
        return [-1.0] * 10
    u, v, scale = proj
    step = 0.42 * scale
    if not (0 <= u < opt[0] and -0.4 < v < opt[1] * 0.68):
        return [-1.0] * 10
    # Register the two inactive sockets to the currently lit one. The lower blue-green peak must sit on the housing.
    best = None
    for dx, dy in ((0, 0), (-0.8, 0), (0.8, 0), (0, -0.8), (0, 0.8)):
        x, y = u + dx, v + dy
        disc = patch(im, x, y, max(0.3, 0.104 * scale))
        mid = patch(im, x, y - step, 0.08 * scale)
        top = patch(im, x, y - 2 * step, 0.08 * scale)
        under = patch(im, x, y + 0.42 * step, 0.056 * scale)
        if disc is None:
            continue
        px = disc.reshape(-1, 3).astype(float)
        b, g, r = px.T
        quality = np.minimum.reduce([g - r, (g - b) * 1.2, (b - r) * 1.5 + 10])
        i = int(np.argmax(quality))
        b, g, r = px[i]
        mags = [np.mean(k.max(2)) if k is not None else -1 for k in (mid, top, under)]
        present = [q for q in mags[:2] if q >= 0]
        a = g - (max(present) if present else g)
        sides = [patch(im, x + si * 0.255 * scale, y, 0.03 * scale) for si in (-1, 1)]
        dark = min([np.mean(k.max(2)) for k in sides if k is not None] or [255])
        f = [g - r, g - b, b - r, g, a, *mags, dark, len(present)]
        rank = quality[i] + 0.5 * a - 0.18 * dark - 2 * (abs(dx) + abs(dy))
        if best is None or rank > best[0]:
            best = rank, f
    return best[1] if best else [-1.0] * 10


def candidates(cameras, line, tan):
    opt = {n: lens(cameras[n], n) for n in EYES}
    ans = []
    if line is None or tan is None or tan[1] < 0.68:
        return []
    for eye in EYES[:2]:
        im = cameras[eye]
        w, h, f, s, c, ox, oy, oz = opt[eye]
        b, g, r = im[: int(0.57 * h)].astype("i2").transpose(2, 0, 1)
        mask = (g > 122) & (g > r + 30) & (b > r + 5) & (g > b + 8)
        _, _, stats, cent = cv2.connectedComponentsWithStats(mask.astype("u1"))
        for (x, y, ww, hh, area), (u, v) in zip(stats[1:], cent[1:]):
            if not (
                3 <= area <= 690
                and 0.53 < ww / hh < 1.85
                and area >= 0.49 * ww * hh
                and y > 0
            ):
                continue
            d = math.sqrt(area * 4 / math.pi)
            rayY = (h * 0.5 - v) / f
            dz = c - rayY * s
            up = s + rayY * c
            if up < 0.022 or d < 1.75:
                continue
            size = 0.34 * f / d
            height = (5.2 - oy) / up
            if not 0.51 < height / size < 1.96:
                continue
            # Height and angular diameter provide independent noisy range measurements.
            axis = 0.6 * height + 0.4 * size
            pos = (axis * (u - w * 0.5) / f - ox, oy + axis * up, oz + axis * dz)
            xx, yy, zz = pos
            dx, dz0 = xx - line[0], zz - line[1]
            side = dx * tan[1] - dz0 * tan[0]
            ahead = dx * tan[0] + dz0 * tan[1]
            if not (5 < ahead < 41 and abs(side) < 4.25):
                continue
            shapes = [pattern(cameras[n], opt[n], pos) for n in EYES]
            # Reject anything showing no independent color evidence. A stopped ego cannot carry green forward in time.
            pair = sum(
                q[0] > 32 and q[1] > 10 and q[2] > 0 and q[3] > 115 for q in shapes
            )
            if pair < 2:
                continue
            fts = [
                float(eye == EYES[0]),
                d,
                ww / hh,
                area / (ww * hh),
                height / size,
                abs(side),
                ahead,
                zz,
                *sum(shapes, []),
            ]
            ans.append(
                (np.asarray(fts, "f4"), pos, (eye, [int(x), int(y), int(ww), int(hh)]))
            )
    return ans


from functools import lru_cache
import json
from pathlib import Path


@lru_cache(maxsize=1)
def weights():
    data = json.loads(Path(__file__).with_suffix(".json").read_text())
    if data["mode"] != "linear":
        raise ValueError("Invalid signal socket classifier")
    return (
        *(np.asarray(data[k]) for k in ("mean", "scale", "weight")),
        data["bias"],
        math.log(data["cut"] / (1 - data["cut"])),
    )


def observed(cameras, line, tangent, stop_distance):
    """Only a directly visible, registered lower socket can supply a new green."""
    if not -1 <= stop_distance <= 40:
        return None
    mean, scale, w, b, threshold = weights()
    best = None
    for v, pos, (eye, box) in candidates(cameras, line, tangent):
        logit = float((v - mean) / scale @ w + b)
        if logit < threshold or (best and logit <= best[0]):
            continue
        x, _, z = pos
        best = (
            logit,
            dict(
                at=[round(x, 2), round(z, 2)],
                aspect="green",
                onApproach=True,
                boxes={eye: box},
                discPx=round(float(v[1])),
                bearingDeg=round(math.degrees(math.atan2(x, z)), 2),
                tracked=True,
                registeredSockets=True,
            ),
        )
    return best[1] if best else None
