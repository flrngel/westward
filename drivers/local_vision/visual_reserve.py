"""Recheck an unconfirmed range against the front and narrow D1 images."""

import hashlib
import io
import math
from copy import deepcopy

import cv2
import numpy as np
from PIL import Image
from safetensors import safe_open

from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration


def image_features(main, narrow, vision, bus, path):
    g = vision["frontGapM"]
    v = bus["wheelSpeedMps"]
    lane = np.asarray(path)
    z = g + 2.33
    road = np.interp(z, lane[:, 1], lane[:, 0])
    near = np.interp(z * 0.55, lane[:, 1], lane[:, 0])
    row = [
        v,
        g,
        v - (vision["closingMps"] or 0),
        bus["longitudinalAccelMps2"],
        abs(bus["yawRateDegS"]),
        bus["pitchDeg"],
        abs(road),
        abs(near),
        float(vision["rangeAcquired"]),
        float(vision["provisionalRange"]),
        float(vision["rangeObserved"]),
    ]
    for obj, fc in [
        (vision["mainLead"], 160 / math.tan(math.radians(25))),
        (vision["wideLead"], 160 / math.tan(math.radians(60))),
    ]:
        if not obj:
            row.extend([0.0] * 7)
            continue
        _x, _y, w, h = obj["imageBox"]
        d = obj["gapM"] + 1.67
        row.extend(
            [
                min(20, abs(obj["gapM"] - g)),
                obj.get("confidence", 0),
                w * d / fc,
                h * d / fc,
                abs(obj["rightM"] - road),
                float("trackId" in obj),
                float(obj.get("clippedSide", False)),
            ]
        )
    for image, cx, cy, focal, angle, offset in [
        (main, 156, 88, 156 / math.tan(math.radians(25)), math.radians(1.5), 0),
        (narrow, 78, 44, 78 / math.tan(math.radians(17.5)), 0, -0.035),
    ]:
        # Sample a strip extending from the asphalt in front of the candidate up through the vehicle body.
        levels = np.linspace(-0.9, 1.8, 27)[:, None]
        side = np.linspace(-1.55, 1.55, 31)[None, :]
        depths = (1.36 - levels) * math.sin(angle) + (z - 0.66) * math.cos(angle)
        px = cx - 0.5 + focal * (side + road - offset) / depths
        py = (
            cy
            - 0.5
            + focal * ((1.36 - levels) * math.cos(angle) - (z - 0.66) * math.sin(angle)) / depths
            + np.zeros_like(side)
        )
        chip = cv2.remap(
            image, px.astype("f"), py.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).astype("f")
        lum = chip.mean(axis=2)
        chroma = chip.max(axis=2) - chip.min(axis=2)
        red = chip[:, :, 0] - chip[:, :, 1]
        ref = chip[:5, 10:21].mean(axis=(0, 1))
        diff = np.abs(chip - ref).mean(axis=2)
        for lo, hi in [(0, 8), (8, 16), (16, 25)]:
            for l, h in [(9, 22), (2, 29)]:
                zone = np.s_[lo:hi, l:h]
                grey = lum[zone]
                row.extend(
                    [
                        grey.mean(),
                        grey.std(),
                        grey.min(),
                        chroma[zone].mean(),
                        red[zone].max(),
                        diff[zone].mean(),
                        (diff[zone] < 15).mean(),
                        np.abs(np.diff(grey, axis=0)).mean(),
                        np.abs(np.diff(grey, axis=1)).mean(),
                    ]
                )
        row.extend(
            [
                np.abs(lum[8:22, 5:15] - lum[8:22, 16:26][:, ::-1]).mean(),
                min(red[9:20, 4:13].max(), red[9:20, 18:27].max()),
            ]
        )
    return np.asarray(row, dtype=float)


FILE = "visual-reserve.safetensors"
SCHEMA = "westward-d1-visual-reserve-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent, *, schema=SCHEMA, width=137):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != {**meta(parent), "schema": schema} or set(f.keys()) != {"nodes", "bias"}:
            raise ValueError("Wrong visual reserve model")
        w, b = f.get_tensor("nodes"), f.get_tensor("bias")
    return checked_model(w, b, width)


def checked_model(w, b, width):
    if w.shape != (100, 23, 5) or b.shape != (1,) or not np.isfinite(w).all() or not np.isfinite(b).all():
        raise ValueError("Invalid visual reserve weights")
    ix, _, left, right, _ = w.transpose(2, 0, 1)
    for child in (left, right):
        if np.any((ix != -1) & ((child <= np.arange(23)) | (child >= 23) | (child != np.floor(child)))):
            raise ValueError("Invalid visual reserve tree")
    if np.any((ix < -1) | (ix >= width) | (ix != np.floor(ix))):
        raise ValueError("Invalid camera input index")
    return w, float(b[0])


def raw_score(model, x):
    w, total = model
    for tree in w:
        index = 0
        while True:
            j, limit, left, right, value = tree[index]
            if j == -1:
                total += value
                break
            index = int(left if x[int(j)] <= limit else right)
    return total


def probability(model, x):
    return 1 / (1 + math.exp(-float(np.clip(raw_score(model, x), -60, 60))))


def crop(jpeg):
    with Image.open(io.BytesIO(jpeg)) as j:
        im = j.convert("RGB").resize((624, 264), Image.Resampling.BILINEAR)
    return np.asarray(im.crop((0, 0, 312, 176))), np.asarray(im.crop((468, 0, 624, 88)))


def proposal(q, bus, cap, p, blocked):
    v = bus["wheelSpeedMps"]
    g = q["frontGapM"]
    t = p["targetMps"]
    if (
        blocked
        or g is None
        or not 6 < g < 26
        or not v > 3
        or g <= 1.1 * v
        or v >= cap + 0.4
        or t >= v + 0.1
        or bus["gear"] != "D"
        or q["rearBrakeFaces"]
        or q["trackedRearPanel"]
        or p["name"] != "proceed"
        or not p["allowed"]
        or p["indicator"] != "off"
        or p.get("targetLaneSide")
        or p.get("turnApexAheadM") is not None
        or p.get("conflict")
    ):
        return
    m, w = q["mainLead"], q["wideLead"]
    if (
        any(a and a["kind"] not in ("car", "truck", "bus") for a in (m, w))
        or (m and w and abs(m["gapM"] - g) < 1 and abs(w["gapM"] - g) < 1)
        or any(k not in ("frontMain", "frontWide") and d < g + 5 for k, d in q["rangeSources"].items())
    ):
        return
    # Keep a one-metre margin to the classification boundary where possible.
    depth = min(28.0, g + 5)
    limit = following_speed_after_step(v, depth, 0, 0.2)
    offer = math.floor(100 * min(v + 0.35, cap, limit)) / 100
    if offer > t + 0.25 and v + 0.2 * pedal_acceleration(v, offer) <= limit:
        return offer, limit, depth


def inspect(packet, scene):
    v = packet["vision"]
    g = v["frontGapM"]
    if g is None:
        return
    j = scene["junction"]
    blocked = (
        scene["rule"]
        or scene["stopPositionM"] is not None
        or scene["occludedSides"]
        or scene.get("crosswalk")
        or packet["surround"]["cornerHazard"]
        or "laneEndAheadM" in scene
        or scene.get("inboundReserve")
        or scene["signal"]["aspect"] in ("red", "amber")
        or (j and abs(j["distanceM"]) < 20)
        or any(
            a["kind"] not in ("car", "truck", "bus") and abs(a["at"][0]) < 5 and -2 < a["at"][1] < g + 8
            for a in scene["actors"]
        )
    )
    return proposal(
        v, packet["vehicle"], packet["routeEstimate"]["curveSpeedMph"] * 0.44704, scene["plans"][1], blocked
    )


def recheck(model, planner, prior, packet, scene, harness, jpeg):
    alt = inspect(packet, scene)
    if not alt:
        return
    base = scene["plans"][1]
    x = image_features(*crop(jpeg), packet["vision"], packet["vehicle"], base["path"])
    score = probability(model, x)
    if score <= 0.91:
        return
    offer, limit, depth = alt
    sweep(
        planner,
        prior,
        packet,
        scene,
        harness,
        offer,
        limit,
        score,
        "two front images",
        stationaryDepthM=depth,
    )


def sweep(planner, prior, packet, scene, harness, offer, limit, score, source, **evidence):
    base = scene["plans"][1]
    trial = deepcopy(planner)
    trial.restore(prior)
    checked = trial.plan(
        packet,
        harness.route,
        harness.ground,
        harness.crossing,
        harness.edges,
        harness.time,
        False,
        harness.vectors,
        through_target=offer,
    )
    p = checked["plans"][1]
    if (
        p["allowed"]
        and not p["conflict"]
        and not checked["rule"]
        and checked["stopPositionM"] is None
        and p["targetMps"] == offer
        and all(p[k] == base[k] for k in ("name", "indicator", "path", "targetLaneSide"))
    ):
        scene["plans"][1] = {
            **p,
            "paceEvidence": {
                "source": source,
                "originalTargetMps": base["targetMps"],
                "ceilingMps": limit,
                **evidence,
                "score": score,
            },
        }
