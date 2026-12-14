"""Use a lower estimate of the oncoming body's near edge to verify a camera forecast."""

import hashlib
import math

from safetensors import safe_open

from . import motion_context
from .oncoming import reference
from .visual_reserve import checked_model, raw_score

FILE = "edge-motion.safetensors"


def meta(parent):
    return {"schema": "westward-edge-motion-v1", "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or set(f.keys()) != {"edge", "bias"}:
            raise ValueError("Invalid approaching body model")
        return checked_model(f.get_tensor("edge"), f.get_tensor("bias"), 1 + motion_context.WIDTH)


def supported(x):
    return (
        x
        and 8 < x[1] <= 46
        and -6.5 < x[2] < -2.2
        and abs(x[3]) < 0.35
        and abs(x[4]) < 23
        and x[8] < -2
        and x[42] < -1.5
        and abs(x[43]) < 3
        and x[14] > 0
        and x[15] > 0.6
        and x[22] >= 2
        and (not x[10] or x[14] >= 2)
    )


def proposal(x, lane, model):
    x0, z0, side, slope, yaw = x[:5]
    sign = math.copysign(1.0, side)
    # Keep the measured range rate and length. Bound the near edge by
    # both the observed center line and the calibrated lower quantile.
    result = []
    initial = abs(side) * math.cos(math.atan(slope)) - x[16] / 2
    for k in range(1, 13):
        t = k * 0.25
        z = z0 + t * x[8]
        ref = reference(lane, z)
        if not ref:
            return
        g = math.atan(ref[1])
        edge = min(initial, raw_score(model, [t, *x]))
        # Preserve more space for a possible continuing yaw than for an
        # aligned body. The measured angular error decays only gradually.
        angle = yaw * max(0.0, 1.0 - t / 1.5)
        center = ref[0] + sign * (edge + x[16] / 2) / math.cos(g)
        turn = math.degrees(g - math.atan(slope)) + angle - yaw
        result.append([center - x0, z - z0, turn])
    return result


def verify(collision, actors, lane, hist, zone, model, path, forecast):
    if collision["timeS"] < 0.75:
        return
    key = collision["actor"]
    a = next((a for a in actors if a["id"] == key), None)
    if not a:
        return
    x = motion_context.encode(a, lane, hist.get(key, ()), zone, actors)
    if not supported(x):
        return
    return check(collision, actors, lane, model, path, forecast, x)


def check(collision, actors, lane, model, path, forecast, x):
    if collision["timeS"] < 0.75 or not supported(x):
        return
    a = next((a for a in actors if a["id"] == collision["actor"]), None)
    if not a or not forecast(path, [a]):
        return
    # An adjacent vehicle turning toward our lane can be the actual
    # threat when a more distant oncoming forecast triggers first.
    for other in actors:
        if other is a:
            continue
        u, v = other["footprint"]["center"]
        if not (-3 < v < max(16, 1.6 * x[5]) and abs(u) < 5):
            continue
        if other["kind"] not in ("car", "truck", "bus") or other.get("cycleAmbiguous"):
            return
        if u > 1.5 and (not other["forecast"] or other["forecast"][0][0] - other["at"][0] < -0.3):
            return
    dense = [(0.0, 0.0, 0.0, 0.0)]
    for q in path:
        dense.extend([tuple((p + c) / 2 for p, c in zip(dense[-1], q, strict=True)), q])
    if forecast(dense[:5], [a]):
        return
    seq = proposal(x, lane, model)
    if not seq:
        return
    updated = {**a, "poseAllowanceM": max(0.5, a.get("poseAllowanceM", 0.0)), "motionQuarterSeconds": seq}
    if forecast(dense, [updated if actor is a else actor for actor in actors]):
        return
    return {
        "actor": a["id"],
        "originalConflictS": collision["timeS"],
        "samples": 1 + int(x[22]),  # One current observation and each aligned history point.
        "motionQuarterSeconds": seq,
        "poseAllowanceM": updated["poseAllowanceM"],
        "source": "camera body edge quantile",
    }
