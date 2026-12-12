"""One checked pedal interval before a complete stop on a blocked through path."""

import hashlib
import math

from safetensors import safe_open

from .cruise import following_speed_after_step

FILE = "short-approach.safetensors"
SCHEMA = "westward-short-approach-v1"
SIZE = 17


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return None
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Incompatible short approach weights")
        beta = f.get_tensor("beta")
    if beta.shape not in ((SIZE,), (2 * SIZE + 6,)) or not all(math.isfinite(v) for v in beta):
        raise ValueError("Invalid short approach coefficients")
    return tuple(map(float, beta))


def evidence(vehicle, vision, actor, time, target):
    v = vehicle["wheelSpeedMps"]
    g = vision["frontGapM"]
    c = vision["closingMps"]
    if not (
        2 < v < 16
        and 1.25 <= time <= 3
        and target > v + 0.1
        and vehicle["gear"] == "D"
        and actor["kind"] in ("car", "truck", "bus")
        and not actor.get("cycleAmbiguous")
        and not vision["rearBrakeFaces"]
        and not vision["trackedRearPanel"]
    ):
        return
    if g is not None:
        if c is None or g < max(5, 3 * c):
            return
        ceiling = following_speed_after_step(v, g, max(0.0, v - c), 0.2)
        if ceiling < v + 0.1:
            return
        target = min(target, ceiling)
    x, z = actor["footprint"]["center"]
    vx, vz = (u - w for u, w in zip(actor["forecast"][0], actor["at"])) if actor["forecast"] else (0.0, 0.0)
    return (
        [
            1.0,
            v / 12,
            vehicle["longitudinalAccelMps2"] / 3,
            min(1.0, abs(vehicle["yawRateDegS"]) / 12),
            time - 2.0,
            (target - v) / 6.0,
            min(1.0, (target - v) / 1.5),
            float(g is not None),
            min(1.0, (g or 0) / 30),
            max(-1.0, min(1.0, (c or 0) / 5)),
            float(z < 0),
            min(1.0, abs(x) / 5),
            min(1.0, max(-1.0, z / 25)),
            min(1.0, abs(vx) / 6),
            max(-1.0, min(1.0, vz / 14)),
            float(actor["relation"] == "ahead in lane"),
            min(1.0, actor["ageS"] / 0.6),
        ],
        v,
        target,
    )


def response(features, beta):
    return min(3.55, max(0.0, sum(x * w for x, w in zip(features, beta[:SIZE], strict=True))))


def proposal(reading, beta):
    if reading is None:
        return
    features, v, limit = reading
    # Restore acceleration gradually after a brake pulse. Never increase
    # demand by more than the normal onset step in a single exposure.
    change = min(response(features, beta), 3.0 * features[2] + 1.1)
    if change < 0.15:
        return
    # Both pedal gains are at most 2.4. Round down so the requested
    # velocity and the actual pedal estimate respect the measured bounds.
    goal = math.floor(min(limit, v + change / 2.4) * 100) / 100
    if goal >= v + 0.05:
        return goal


def design(reading, base):
    x, v, t = reading
    return [
        *x,
        base / 3.55,
        max(0.0, x[2]),
        max(0.0, x[2]) ** 2,
        float(v < 5),
        float(t - v >= 1.8),
        x[5] * x[2],
    ]


def settle(reading, beta, v, goal, gain):
    """Only temper a positive demand in the existing half-second approach."""
    if reading is None or not beta or len(beta) == SIZE or gain is None or goal < 5 or goal <= v:
        return
    base = min(3.55, (goal - v) * gain)
    adjustment = sum(x * w for x, w in zip(design(reading, base), beta[SIZE:], strict=True))
    candidate = max(0.8, (base + adjustment) / (goal - v))
    if (goal - v) * candidate < base - 0.05:
        return candidate
