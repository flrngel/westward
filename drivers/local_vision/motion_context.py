"""Estimate a vehicle's next body position relative to the lane observed by the ego car."""

import hashlib
import math

from safetensors import safe_open

from .oncoming import reference
from .visual_reserve import checked_model, raw_score


def wrap(degrees):
    return (degrees + 90) % 180 - 90


def encode(a, lane, hist, zone, actors):
    b = a["footprint"]
    x, z = b["center"]
    if (
        a["kind"] not in ("car", "truck", "bus")
        or a.get("cycleAmbiguous")
        or a["ageS"]
        or b["axisDeg"] is None
        or len(hist) < 2
        or abs(x) > 20
        or z < 3
        or z > 55
        or a.get("unimpededForecast")
        or a.get("sideCameraFootprint")
    ):
        return
    origin = reference(lane, z)
    if not origin:
        return
    baseline, slope = origin
    if abs(slope) > 0.6:
        return
    angle = wrap(b["axisDeg"] - math.degrees(math.atan(slope)))
    side = x - baseline
    vx, vz = [u - w for u, w in zip(a["forecast"][0], a["at"])] if a["forecast"] else (0.0, 0.0)
    v, yaw = hist[-1][-2:]
    turn = ex = ez = 0.0
    points = []
    for q, t in zip(hist[::-1], hist[-2::-1]):
        dt = (q[0] - t[0]) / 60
        if not 0.1 <= dt <= 0.41:
            break
        theta = math.radians((q[7] + t[7]) * 0.5 * dt)
        distance = (q[6] + t[6]) * 0.5 * dt
        ex -= math.sin(turn - 0.5 * theta) * distance
        ez -= math.cos(turn - 0.5 * theta) * distance
        turn -= theta
        tx = ex + math.cos(turn) * t[1] + math.sin(turn) * t[2]
        tz = ez - math.sin(turn) * t[1] + math.cos(turn) * t[2]
        ref = reference(lane, tz)
        if not ref:
            break
        elapsed = (hist[-1][0] - t[0]) / 60
        points.append(
            (
                (z - tz) / elapsed,
                (side - tx + ref[0]) / elapsed,
                (x - tx) / elapsed,
                wrap((t[3] or 0) + math.degrees(turn - math.atan(ref[1]))),
                t[4],
                t[5],
                elapsed,
            )
        )
    if not points:
        return
    near = points[0]
    far = points[-1]
    middle = points[len(points) // 2]
    mean = [sum(c) / len(points) for c in zip(*points)]
    spread = [max(c) - min(c) for c in list(zip(*points))[:4]]
    speeds = [
        other["footprint"]["center"][1] - z
        for other in actors
        if other["id"] != a["id"]
        and other["kind"] in ("car", "bus", "truck")
        and abs(other["footprint"]["center"][0] - x) < 2.3
    ]
    front = min((w for w in speeds if w > 0), default=50.0)
    rear = max((w for w in speeds if w < 0), default=-50.0)
    idx = min(5, len(a.get("motionQuarterSeconds") or []) - 1)
    old = a["motionQuarterSeconds"][idx] if idx >= 0 else [vx * 1.5, vz * 1.5, 0.0]
    return [
        x,
        z,
        side,
        slope,
        angle,
        v,
        yaw,
        vx,
        vz,
        vx - slope * vz,
        float(zone),
        abs(angle),
        abs(side),
        a["confidence"],
        b.get("cameraCount", 0),
        b.get("boxIoU", 0),
        b["widthM"],
        b["lengthM"],
        float("front-main" in a["views"]),
        float("front-wide" in a["views"]),
        float("front-narrow" in a["views"]),
        b.get("worstViewIoU", 0),
        len(points),
        front,
        rear,
        *old,
        *near,
        *middle,
        *far,
        *mean,
        *spread,
        far[0] - vz,
        abs(far[0] - vz),
        far[1] - vx + slope * vz,
        abs(far[1] - vx + slope * vz),
        abs(mean[1]),
        abs(mean[0]),
        abs(mean[3]),
        wrap(far[3] - angle),
    ]


def trajectory(x, lane, estimate):
    # Tie motion to the observed pose and the observed lane. Extrapolate
    # the predicted translation at bounded speed past the learned horizon.
    x0, z0, side, slope, angle = x[:5]
    lateral, forward, yaw = estimate
    if abs(lateral) > 12 or abs(forward) > 50 or abs(yaw) > 65:
        return
    sequence = []
    for i in range(1, 13):
        factor = i * 0.25 / 1.6
        z = z0 + factor * forward
        ref = reference(lane, z)
        if not ref:
            return
        target = ref[0] + side + factor * lateral
        turn = math.degrees(math.atan(ref[1]) - math.atan(slope)) + min(1.0, factor) * wrap(yaw - angle)
        sequence.append([round(float(target - x0), 3), round(float(z - z0), 3), round(float(turn), 2)])
    return sequence


def sweep(actor, actors, lane, path, row, estimate, pad, forecast):
    seq = trajectory(row, lane, estimate)
    if not seq:
        return
    other = {
        **actor,
        "motionQuarterSeconds": seq,
        "poseAllowanceM": max(pad, actor.get("poseAllowanceM", 0)),
    }
    dense = [(0.0, 0.0, 0.0, 0.0)]
    for q in path:
        dense.extend([tuple((u + v) / 2 for u, v in zip(dense[-1], q, strict=True)), q])
    if forecast(dense[:9], [actor]) or forecast(dense, [other if a is actor else a for a in actors]):
        return
    return other


WIDTH = 68
SCHEMA = "westward-joint-motion-v1"
FILE = "motion-context.safetensors"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or set(f.keys()) != {
            f"{prefix}{i}" for prefix in ("", "b") for i in range(3)
        }:
            raise ValueError("Mismatched motion estimators")
        return [checked_model(f.get_tensor(str(i)), f.get_tensor(f"b{i}"), WIDTH) for i in range(3)]


def supported(x):
    # Only a confirmed opposing vehicle can benefit from a change in speed.
    # Require agreement between current and historical motion across the lane.
    return (
        x[2] < -2.35
        and x[1] <= 38
        and x[22] >= 2
        and abs(x[4]) <= 26
        and x[14] >= (2 if x[10] else 1)
        and x[8] < -2
        and x[42] < -2
        and abs(x[43]) < 2.5
    )


def verify(collision, actors, lane, hist, zone, trees, path, forecast):
    if collision["timeS"] < 1.2:
        return
    key = collision["actor"]
    a = next(a for a in actors if a["id"] == key)
    row = encode(a, lane, hist.get(key, ()), zone, actors)
    if not row or not supported(row):
        return
    estimate = [float(raw_score(tree, row)) for tree in trees]
    lateral, forward, axis = estimate
    if abs(lateral) > 1.1 or abs(axis) > 14 or forward >= -5:
        return
    # The old speed and the learned one must both leave a margin over all
    # twelve poses and their midpoints. Preserve the first second unchanged.
    if not sweep(a, actors, lane, path, row, [lateral, 1.6 * row[8], axis], 0.55, forecast):
        return
    other = sweep(a, actors, lane, path, row, estimate, 0.55, forecast)
    if not other:
        return
    return {
        "actor": key,
        "originalConflictS": collision["timeS"],
        "samples": len(hist[key]),
        "motionQuarterSeconds": other["motionQuarterSeconds"],
        "poseAllowanceM": other["poseAllowanceM"],
        "estimateAt1p6S": estimate,
        "initialForwardMps": row[8],
    }
