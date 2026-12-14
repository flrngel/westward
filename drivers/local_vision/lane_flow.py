"""Estimate the future speed of a visible lane leader from camera and instrument evidence."""

import math

import numpy as np


def extras(st, cam, side):
    users = st["nearbyRoadUsers"]
    v = st["vehicle"]["wheelSpeedMps"]
    g = cam["nearestClearanceM"]
    pace = cam["nearestPaceMps"]
    x0 = side * 3.2
    candidates = []
    for u in users:
        if (
            u["kind"] not in ("bus", "car", "truck")
            or (u.get("evidence") or {}).get("observationAgeS", 99) > 0.42
        ):
            continue
        x, z = u.get("bodyCenterM") or u["rightForwardM"]
        axis = u.get("bodyAxisDegMod180")
        if axis is None or abs(math.sin(math.radians(axis))) > 0.53:
            continue
        if 2 < z < 65 and abs(x - x0) < 2.0:
            e = u.get("evidence") or {}
            m = e.get("motionMps")
            candidates.append(
                (z, x, m[1] if m else None, e.get("observedForS", 0), len(u["views"]))
            )
    ranked = sorted(
        candidates, key=lambda q: abs(q[0] - g - 4.6) + 1.1 * abs(q[1] - x0)
    )
    matched = bool(ranked and abs(ranked[0][0] - g - 4.6) < 5)
    front = ranked[0] if matched else (g + 4.6, x0, None, 0, 0)
    others = sorted((q for q in candidates if q[0] > front[0] + 3), key=lambda r: r[0])
    nextcar = others[0] if others else (front[0] + 50, x0, None, 0, 0)
    t = st["temporal"]
    hist = [p for p in t["recent"] if p.get("secondsAgo", 0) > 0.3]
    past = hist[0] if hist else {}
    prev = past.get("gapM")
    now = t.get("frontGapM")
    road = st["road"]
    band = road.get("forwardStripSurface") or []
    surface = band[-1] if band else {}
    return [
        int(matched),
        front[2] if front[2] is not None else pace,
        min(front[3], 10),
        min(4, front[4]),
        int(bool(others)),
        min(50, nextcar[0] - front[0]),
        nextcar[2] if nextcar[2] is not None else pace,
        int(nextcar[2] is not None),
        sum(c[2] is not None and c[2] < 2 for c in candidates if c[0] > front[0] + 3),
        sum(1 for c in candidates if c[0] > front[0] + 3),
        min(15, max(-15, (now - prev) / max(0.3, past.get("secondsAgo", 1))))
        if prev is not None and now is not None
        else 0,
        (v - past.get("speedMph", v / 0.44704) * 0.44704)
        / max(0.3, past.get("secondsAgo", 1)),
        float(st["road"]["location"] == "intersection"),
        surface.get("occludedFraction", 0),
        abs(st["vehicle"]["pitchDeg"]),
    ]


def vector(st, pair, side):
    b = st["vehicle"]
    r = st["road"]
    v = b["wheelSpeedMps"]
    t = st["temporal"]
    own = pair["current"]
    other = pair["adjacent"]
    cam = other if side else own
    alternative = own if side else other
    if cam["nearestClearanceM"] is None or cam["nearestPaceMps"] is None:
        return

    def desc(a):
        g = a["nearestClearanceM"]
        u = a["nearestPaceMps"]
        return [
            min(3, a["observedVehicles"]),
            min(55, g) if g is not None else 55,
            max(-5, min(25, u)) if u is not None else -5,
        ]

    V = np.array(desc(cam) + desc(alternative))
    g, u = V[1:3]
    return [
        *V,
        v,
        b.get("longitudinalAccelMps2", 0),
        abs(b["yawRateDegS"]),
        min(40, st["navigation"]["limitMph"]) * 0.44704,
        float(side != 0),
        max(-8, min(14, t.get("closingMps") or 0)),
        min(90, r["stopLineAheadM"] if r["stopLineAheadM"] is not None else 90),
        float(r["signalForOurApproach"] == "green"),
        float(r["signalForOurApproach"] in ("red", "amber")),
        float(r["visibleCrosswalk"]),
        v - u,
        max(0, min(20, g / max(0.5, v - u))),
        float(st["temporal"].get("nearConflict", False)),
        *extras(st, cam, side),
    ]


def pack(model):
    trees = model["forest"]["trees"]
    nodes = np.zeros((len(trees), max(map(len, trees)), 4), dtype="f8")
    for i, tree in enumerate(trees):
        for j, node in enumerate(tree):
            nodes[i, j] = [-1, node[0], 0, 0] if len(node) == 1 else node
    return {
        "flowNodes": nodes,
        "flowConfig": np.array([model["forest"]["bias"], model["blend"]], dtype="f8"),
    }


def residual(x, model):
    # Feature capture is float32. Compare its exact value against the original
    # double-precision tree thresholds, including at a learned split boundary.
    values = np.asarray(x, "f4").astype("f8")
    total = model["flowConfig"][0]
    for tree in model["flowNodes"]:
        k = 0
        while tree[k, 0] >= 0:
            col, threshold, left, right = tree[k]
            k = int(left if values[int(col)] <= threshold else right)
        total += tree[k, 1]
    return total


def forecast(state, pair, side, model):
    x = vector(state, pair, side)
    if x is None:
        return None
    base = float(np.clip(x[2], 0, 24))
    return (
        float(np.clip(base + model["flowConfig"][1] * residual(x, model), 0, 24))
        if base > 2.2
        else base
    )


def comparison(name, state, model):
    pair = state["feasiblePaths"][name]["observedTraffic"]
    side = -1 if name == "change_left" else 1
    native = [pair[k]["nearestPaceMps"] for k in ("current", "adjacent")]
    expected = [forecast(state, pair, i, model) for i in (0, side)]
    known = [v is not None for v in expected]
    # An unseen lane has unknown flow. A missing leader is never evidence
    # that the adjacent lane will stay empty.
    current, adjacent = [v if v is not None else 0 for v in expected]
    return np.array(
        [
            *known,
            current,
            adjacent,
            current - (native[0] or 0) if known[0] else 0,
            adjacent - (native[1] or 0) if known[1] else 0,
            adjacent - current if all(known) else 0,
            float(known[0] and current < 2.4),
            float(known[1] and adjacent < 2.4),
        ]
    )
