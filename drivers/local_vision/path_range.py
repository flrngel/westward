"""Describe windshield detections relative to the curved lane the ego can actually follow."""

import math
from bisect import bisect_right


def curve(lane, z):
    i = max(0, min(len(lane) - 2, bisect_right([q[1] for q in lane], z) - 1))
    a, b = lane[i : i + 2]
    u = (z - a[1]) / max(0.1, b[1] - a[1])
    x = a[0] + min(2, max(-1, u)) * (b[0] - a[0])
    return x, (b[0] - a[0]) / max(0.1, b[1] - a[1])


def along(lane, shape):
    x, z = shape["center"]
    angle = math.radians(shape["axisDeg"] or 0.0)
    sn, cs = math.sin(angle), math.cos(angle)
    corners = []
    for e in (-shape["lengthM"] / 2, 0, shape["lengthM"] / 2):
        for w in (-shape["widthM"] / 2, shape["widthM"] / 2):
            px = x + sn * e + cs * w
            pz = z + cs * e - sn * w
            mid, sl = curve(lane, pz)
            corners.append(((px - mid) / math.hypot(1, sl), pz))
    ds = [p[0] for p in corners]
    lo = min(ds)
    hi = max(ds)
    return max(0.0, lo, -hi), min(p[1] for p in corners) - 2.33, (lo + hi) / 2


def features(lane, vision, actors, bus, bands):
    if len(lane) < 3 or lane[-1][1] < 22:
        return
    g = vision["frontGapM"]
    ego = bus["wheelSpeedMps"]
    main = vision["mainLead"]
    wide = vision["wideLead"]
    a = min(
        (k for k in (main, wide) if k and k["kind"] in ("car", "truck", "bus")),
        key=lambda k: k["gapM"],
        default=None,
    )
    if not (
        a
        and g is not None
        and 3.5 < g < 43
        and ego >= 0.05
        and abs(a["gapM"] - g) < 0.65
        and not a.get("clippedSide")
        and vision["rangeObserved"]
        and abs(bus["yawRateDegS"]) < 15
    ):
        return
    if any(
        z < g + 1.5
        for k, z in vision["rangeSources"].items()
        if k not in ("frontMain", "frontWide")
    ) or vision.get("provisionalRange"):
        return
    if any(
        q["kind"] not in ("car", "truck", "bus")
        and -6 < q["at"][1] < max(g + 10, 22.0)
        and abs(q["at"][0] - curve(lane, q["at"][1])[0]) < 4.2
        for q in actors
    ):
        return
    owner = next((q for q in actors if q["id"] == a.get("trackId")), None)

    def detection(d):
        if not d:
            return [65.0, 65.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        x, y, w, h = d["imageBox"]
        return [
            d["gapM"],
            d.get("monocularGapM", d["gapM"]),
            d["rightM"],
            x + w / 2,
            y + h,
            w,
            h,
            d["confidence"],
            float(bool(d.get("trackId"))),
        ]

    def body(q):
        if not q:
            return [0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        f = q["footprint"]
        c, front, center = along(lane, f)
        x, z = f["center"]
        obs = q.get("observedFootprint") or f
        d, of, oc = along(lane, obs)
        ev = q.get("trackEvidence") or {}
        return [
            c,
            front,
            center,
            d,
            of,
            oc,
            f["lengthM"],
            f["widthM"],
            math.sin(math.radians(f["axisDeg"] or 0.0)),
            f.get("boxIoU", 0.0),
            f.get("cameraCount", 0),
            float(ev.get("observedForS", 0.0)),
            float(q.get("stationaryObservedS", 0.0)),
        ]

    _, slope = curve(lane, g)
    center, _ = curve(lane, g)
    lead = max(
        0, ego - (vision["closingMps"] if vision["closingMps"] is not None else ego)
    )
    objects = []
    for q in actors:
        sh = q["footprint"]
        x, z = sh["center"]
        if 0 < z < 55 and abs(x) < 17 and q["ageS"] < 0.45:
            c, front, _ = along(lane, sh)
            if front > 0:
                objects.append((front, c))
    span = [
        min((f for f, c in objects if c < margin), default=65.0)
        for margin in (0.7, 1.12, 1.45, 1.90)
    ]
    surf = [v for v in bands if v["forwardRangeM"][0] < g + 2]
    if not surf:
        return
    return [
        ego,
        g,
        lead,
        center,
        slope,
        bus["yawRateDegS"],
        bus["pitchDeg"],
        bus["longitudinalAccelMps2"],
        float(a["kind"] != "car"),
        *detection(main),
        *detection(wide),
        *body(owner),
        *span,
        len(objects),
        min(p["livePavementFraction"] for p in surf),
        max(p["occludedFraction"] for p in surf),
        min(p["evidenceWeight"] for p in surf),
    ]


def candidate(x, cap, nominal, model=None):
    # Even if both fitted ranges are wrong, do not request a speed above
    # stopping for a stationary vehicle at the original measured distance.
    if x is None:
        return
    from .cruise import following_target, stopping_speed
    from .oncoming import estimate
    from pathlib import Path
    import json

    ego, g, lead = x[:3]
    near = x[43]
    if (
        g < 6
        or near < g + 2
        or (x[17] < 0.5 and g >= 30)
        or x[7] <= -2
        or (x[17] > 0.5 and x[38] < 0.4)
    ):
        return
    global _MODEL
    if model is None:
        if _MODEL is None:
            _MODEL = json.loads(Path(__file__).with_name("path-range.json").read_text())
        model = _MODEL
    d = min(
        7.0, 0.25 * g, near - g - 1.5, estimate(model["model"], x) - model["margin"]
    )
    if d < 0.45:
        return
    target = min(cap, following_target(cap, ego, lead, g + d), stopping_speed(g, 0))
    if target < nominal + 0.12:
        return
    # Stationary reaction at the *proposed* speed, from the original range.
    reserve = g - 2.7 - 0.55 * target - target**2 / 6.8
    return dict(
        targetMps=target,
        predictedReserveM=round(max(0.0, reserve), 2),
        pathRangeM=round(g + d, 2),
        measuredGapM=round(g, 2),
    )


_MODEL = None
