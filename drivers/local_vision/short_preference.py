"""A native D1 residual for measured short commitments and their downstream value."""

import hashlib
import math
from pathlib import Path

import numpy as np

from .commitment_outcomes import CommitmentOutcomes, FILE as OUTCOME_FILE

FILE = "short-preference.safetensors"
SCHEMA = "westward.d1-short-preference.v1"
ACTIONS = (
    "proceed",
    "creep",
    "approach_stop",
    "approach_junction",
    "slow_for_traffic",
    "approach_crosswalk",
)
VULNERABLE = {"pedestrian", "bicycle", "motorcycle", "rider (bicycle or motorcycle)"}


def applies(names):
    return len(names) == 2 and names[0] == "yield" and names[1] in ACTIONS


def physical(names, s):
    name = names[1]
    car = s["vehicle"]
    r = s["road"]
    t = s["temporal"]
    p = s["feasiblePaths"][name]
    br = s["feasiblePaths"]["yield"]
    speed = max(0.0, car["wheelSpeedMps"])
    target = p["targetMph"] * 0.44704
    ex, ez = p["inThreeSecondsM"]
    bz = br["inThreeSecondsM"][1]
    gap = t.get("frontGapM")
    stop = r.get("plannedStopLineAheadM")
    close = t.get("closingMps")
    ttc = t.get("timeToContactS")
    accel = max(
        -3.2,
        min(3.55, (target - speed) * (2.4 if target >= 5 and target > speed else 1.2)),
    )
    # The driving policy sees an offered body path and camera motion estimates. Test a stationary and
    # a moving interpretation before representing the distance to each type of road user.
    trace = []
    for dt in (0, 0.4, 0.8, 1.4, 2.2):
        t1 = min(0.8, dt)
        vn = max(0.0, speed + t1 * accel)
        z = (speed + vn) * 0.5 * t1
        if dt > t1:
            more = min(dt - t1, vn / 3.2)
            z += vn * more - 1.6 * more * more
        z = min(max(0.0, ez), max(0.0, z))
        x = ex * min(1, (z / max(0.1, ez)) ** 1.6)
        trace.append((dt, x, z))
    numeric = [float(name == a) for a in ACTIONS] + [
        speed,
        target,
        target - speed,
        accel,
        car.get("longitudinalAccelMps2", 0),
        abs(car.get("rackDeg", 0)) / 20.0,
        abs(car.get("yawRateDegS", 0)),
        car.get("pitchDeg", 0),
        ez,
        bz,
        ez - bz,
        abs(ex),
        35 if gap is None else min(35, gap),
        float(gap is not None),
        close or 0,
        min(15, ttc) if ttc and ttc > 0 else 15,
        40 if stop is None else min(40, stop),
        float(stop is not None),
        (stop - ez) if stop is not None else 40,
        float(r["signalForOurApproach"] in ("amber", "red")),
        float(r["signalForOurApproach"] == "green"),
        float(r.get("visibleCrosswalk", False)),
        float(bool(r.get("occludedSides"))),
        float(bool(r.get("constraint"))),
    ]
    history = t.get("recent") or []
    speeds = [a["speedMph"] for a in history if a.get("speedMph") is not None]
    gaps = [a["gapM"] for a in history if a.get("gapM") is not None]
    numeric += [
        0 if not speeds else car["speedMph"] - speeds[0],
        0 if gap is None or not gaps else gap - gaps[0],
        sum(bool(a.get("nearConflict")) for a in history),
        float(t.get("previousManeuver") == "yield"),
    ]
    band = (r.get("forwardStripSurface") or [{}])[0]
    numeric += [
        band.get(k, 0)
        for k in ("evidenceWeight", "livePavementFraction", "occludedFraction")
    ]
    for vru in (False, True):
        margins = np.full((2, len(trace)), 18.0)
        closeBodies = []
        conflicts = 0
        stateLamp = 0
        for a in s.get("nearbyRoadUsers", ()):
            k = a["kind"]
            if k == "surface" or (k in VULNERABLE) != vru:
                continue
            x, z = a.get("bodyCenterM") or a["rightForwardM"]
            raw = a["rightForwardM"]
            forecast = a.get("inOneSecondM") or []
            vx, vz = (
                (forecast[0][0] - raw[0], forecast[0][1] - raw[1])
                if forecast
                else (0.0, 0.0)
            )
            angle = math.radians(a.get("bodyAxisDegMod180") or 0.0)
            L, W = (
                (0.65, 0.65)
                if k == "pedestrian"
                else (1.95, 0.78)
                if vru
                else (8.2, 2.32)
                if k in ("truck", "bus")
                else (4.65, 1.9)
            )
            width = 0.5 * (abs(math.cos(angle)) * W + abs(math.sin(angle)) * L)
            length = 0.5 * (abs(math.sin(angle)) * W + abs(math.cos(angle)) * L)
            for si, scale in enumerate((0.0, 1.0)):
                for ti, (dt, ex_, ez_) in enumerate(trace):
                    lat = abs(x + vx * dt * scale - ex_) - width - 0.99
                    lon = abs(z + vz * dt * scale - ez_) - length - 2.33
                    margins[si, ti] = min(margins[si, ti], max(lat, lon))
            if -3 < z < 22 and abs(x) < 7:
                closeBodies.append((z, x, vx, vz))
                lamp = a.get("rearLampObservation") or {}
                stateLamp += int(lamp.get("state") == "lit")
            conflicts += int(name in (a.get("conflictsWith") or []))
        numeric.extend(np.clip(margins, -3, 18).ravel())
        numeric.extend((len(closeBodies), conflicts, stateLamp))
    return np.clip(np.nan_to_num(np.asarray(numeric, "f8")), -70.0, 70.0)


class ShortPreference:
    def __init__(self, path):
        import mlx.core as mx

        raw, meta = mx.load(str(path / FILE), return_metadata=True)
        if (
            meta.get("schema") != SCHEMA
            or meta.get("base")
            != hashlib.sha256(
                (path / "maneuver-head.safetensors").read_bytes()
            ).hexdigest()
        ):
            raise ValueError(
                "Short preference and D1 reference checkpoint do not match"
            )
        self.outcomes = CommitmentOutcomes(path, path / FILE) if (path / OUTCOME_FILE).is_file() else None
        self.data = {k: np.asarray(v, dtype="f4") for k, v in raw.items()}
        if not all(np.isfinite(v).all() for v in self.data.values()):
            raise ValueError("Nonfinite preference head")

    def predict(self, names, hidden, state, prior):
        if not applies(names):
            return prior
        m = self.data
        v = np.asarray(hidden, dtype="f4")
        v = v / max(1e-8, np.linalg.norm(v))
        proj = (v - m["hiddenMean"]) @ m["basis"]
        lp = math.log(max(1e-8, prior[1]) / max(1e-8, prior[0]))
        features = np.r_[proj, physical(names, state), np.clip(lp, -9, 9)]
        x = np.clip((features - m["mean"]) / m["scale"], -4, 4)
        correction = np.tanh(x @ m["w"] + m["b"]) @ m["output"] + m["offset"][0]
        pred = 1 / (
            1 + math.exp(-float(np.clip(lp + m["mix"][0] * correction, -35, 35)))
        )
        candidate = np.array([1 - pred, pred])
        return self.outcomes.choose(features, prior, candidate) if self.outcomes else candidate
