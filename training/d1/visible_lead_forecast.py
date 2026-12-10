"""Camera-derived inputs for forecasting a visually associated, moving same-lane leader."""

from math import isfinite
import numpy as np


def features(s):
    t = s["temporal"]
    v = s["vehicle"]
    r = s["road"]
    speed = v["wheelSpeedMps"]
    gap = t.get("frontGapM")
    closing = t.get("closingMps")
    if (
        gap is None
        or closing is None
        or not 1.5 < speed < 22
        or not 6 < gap < 65
        or v["gear"] != "D"
        or r.get("visibleCrosswalk")
        or r.get("merging")
        or r.get("occludedSides")
        or r.get("plannedStopLineAheadM") is not None
        or r["signalForOurApproach"] in ("red", "amber")
    ):
        return
    cars = []
    for b in s["nearbyRoadUsers"]:
        ev = b.get("evidence") or {}
        pos = b.get("bodyCenterM") or b["rightForwardM"]
        if (
            b["kind"] not in ("car", "truck", "bus")
            or b["relation"] != "ahead in lane"
            or not ev.get("motionMps")
            or ev.get("observationAgeS", 1) > 0.21
        ):
            continue
        offset = abs(b["rightForwardM"][1] - gap - 3.8)
        if abs(pos[0]) <= 2.5 and offset <= max(4.0, gap * 0.19):
            cars.append((offset, b))
    if not cars:
        return
    cars.sort(key=lambda z: z[0])
    diff, b = cars[0]
    e = b["evidence"]
    pos = b.get("bodyCenterM") or b["rightForwardM"]
    lx, lead = e["motionMps"]
    rates = []
    for a in t.get("recent", ()):
        g = a["gapM"]
        dt = a["secondsAgo"]
        if g is None or not 0.45 <= dt <= 2.3:
            continue
        rates.append((gap - g) / dt + 0.5 * (speed + a["speedMph"] * 0.44704))
    rates = np.clip(rates, -25, 40) if rates else []
    f = [
        max(0, speed - closing),
        speed,
        gap,
        closing,
        v["longitudinalAccelMps2"],
        abs(v["yawRateDegS"]),
        abs(v["rackDeg"]),
        lead,
        abs(lx),
        diff,
        abs(pos[0]),
        e.get("geometryWeight") or 0,
        e.get("weight") or 0,
        e.get("observedForS") or 0,
        min(20, e.get("exposures") or 0),
        e["observationAgeS"],
        len(b["views"]),
        len(cars),
        float(bool(b.get("conflictsWith"))),
        abs((b.get("bodyAxisDegMod180") or 0) + 90) % 180 - 90
        if b.get("bodyAxisDegMod180") is not None
        else 90,
        float(np.median(rates)) if len(rates) else 0.0,
        float(np.ptp(rates)) if len(rates) else 50.0,
        len(rates),
    ]
    if not all(map(isfinite, f)):
        raise ValueError("Nonfinite optical features")
    return np.asarray(f, dtype="f4")
