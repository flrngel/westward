"""Windshield strips for measuring forward occupancy along an observed travel lane."""

import math

import cv2
import numpy as np

from drivers.local_vision.surround_scene import RIG

DEPTH = np.array([3.2, 4.6, 6.4, 8.7, 11.5, 15.0, 19.5, 25.0, 32.0], dtype=float)
LENSES = ("front-main", "front-narrow", "front-wide")
W, H = 20, 10
lat, height = np.meshgrid(np.linspace(-1.9, 1.9, W), np.linspace(2.7, -0.22, H))


def corridor(lane, sides):
    if len(lane) < 3:
        return
    z = np.array([p[1] for p in lane])
    x = np.array([p[0] for p in lane])
    if np.any(np.diff(z) <= 0) or z[-1] < 24:
        return

    def axis(s):
        # Only a short extension of a visible tangent for the last sampled bin.
        return np.interp(s, z, x) + np.maximum(0, s - z[-1]) * np.clip(
            (x[-1] - x[-2]) / (z[-1] - z[-2]), -0.65, 0.65
        )

    sides = np.asarray(sides)

    def center(d):
        return axis(d)[None, :] + sides[:, None]

    return center


def strips(cameras, center):
    z = DEPTH + 2.33  # depths start at the ego front bumper
    x = center(z)[:, :, None, None] + lat
    images = []
    for name in LENSES:
        p = RIG[name]
        a = math.radians(p["pitch"])
        sn, cs = math.sin(a), math.cos(a)
        zd = (z - p["position"][2])[None, :, None, None]
        y = height - p["position"][1]
        depth = cs * zd + sn * y
        img = cameras[name]
        h, w = img.shape[:2]
        f = w / 2 / math.tan(math.radians(p["hfov"] / 2))
        u = (w / 2 + f * (x + p["position"][0]) / depth).astype("f4")
        v = np.broadcast_to(h / 2 - f * (cs * y - sn * zd) / depth, u.shape).astype(
            "f4"
        )
        image = cv2.remap(
            img,
            u.reshape(-1, W),
            v.reshape(-1, W),
            cv2.INTER_LINEAR,
            borderValue=(0, 0, 0),
        )
        images.append(image.reshape(len(x), len(z), H, W, 3))
    return np.concatenate(images, axis=-1)


def bounded_range(cameras, lane, bus, vision, actors, bands):
    """A distinct visual estimate may extend a weak range by at most three metres."""
    gap = vision["frontGapM"]
    speed = bus["wheelSpeedMps"]
    if (
        cameras is None
        or gap is None
        or not (1.5 < gap < 27 and speed > 1 and abs(bus["yawRateDegS"]) < 9)
    ):
        return None
    if any(
        d < gap + 2
        for k, d in vision["rangeSources"].items()
        if k not in ("frontMain", "frontWide")
    ):
        return None
    if any(
        o
        and abs(o["gapM"] - gap) < 1
        and (o.get("trackId") is not None or o["kind"] not in ("car", "truck", "bus"))
        for o in (vision["mainLead"], vision["wideLead"])
    ):
        return None
    if any(
        a["kind"] not in ("car", "truck", "bus")
        and abs(a["at"][0]) < 7
        and -5 < a["at"][1] < 40
        for a in actors
    ):
        return None
    axis = corridor(lane, (0.0,))
    if not axis:
        return None
    import mlx.core as mx

    from .depth_network import network

    net = network()
    x = strips(cameras, axis)
    centers = axis(np.array([7.0, 15.0, 27.0, 34.0]))[0]
    geometry = np.array(
        [[bus["pitchDeg"], 0.0, *centers]], dtype=np.float32
    ) / np.array([12, 3.2, 8, 8, 8, 8], dtype=np.float32)
    probs = np.array(
        mx.softmax(
            net(mx.array(x).astype(mx.float32) / 127.5 - 1, mx.array(geometry)), axis=-1
        )
    )[0]
    limits = DEPTH[np.cumsum(probs)[:-1] < 0.02]
    if not len(limits):
        return None
    lower = float(limits[-1])
    if lower <= max(7.0, gap + 3.0):
        return None
    return {
        "measuredGapM": gap,
        "clearThroughM": lower,
        "planningGapM": round(min(gap + 3.0, lower - 2.7), 2),
    }
