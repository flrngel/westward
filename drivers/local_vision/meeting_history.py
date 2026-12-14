"""Estimate lateral travel and orientation at closest approach using six camera observations."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

from .oncoming import reference

FILE = "meeting-history.safetensors"
SCHEMA = "westward-meeting-history-v1"
SIZE = 32
FOREST_SCHEMA = "westward-meeting-forest-v1"
FOREST_WIDTH = SIZE + 8


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    from . import edge_motion, motion_context
    edge = path.with_name(edge_motion.FILE)
    if edge.exists():
        if path.exists() or path.with_name(motion_context.FILE).exists():
            raise ValueError("Select one opposing motion model")
        return {"edge": edge_motion.load(edge, parent)}
    alternate = path.with_name(motion_context.FILE)
    if alternate.exists():
        if path.exists():
            raise ValueError("Select one opposing motion model")
        return {"joint": motion_context.load(alternate, parent)}
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() == {**meta(parent), "schema": FOREST_SCHEMA}:
            from .visual_reserve import checked_model

            if set(f.keys()) != {"offset", "offsetBias", "axis", "axisBias"}:
                raise ValueError("Unknown meeting parameters")
            return {
                k: checked_model(f.get_tensor(k), f.get_tensor(k + "Bias"), FOREST_WIDTH)
                for k in ("offset", "axis")
            }
        if f.metadata() != meta(parent) or list(f.keys()) != ["beta"]:
            raise ValueError("Incompatible meeting model")
        beta = f.get_tensor("beta")
    if beta.shape != (4 * SIZE + 2,) or not np.isfinite(beta).all() or min(beta[SIZE : 2 * SIZE]) <= 0:
        raise ValueError("Invalid meeting coefficients")
    return tuple(beta.tolist())


def history(previous, actors, vehicle, frame):
    rows = {int(i): list(seq) for i, seq in previous.items() if seq and 0 < frame - seq[-1][0] < 60}
    for a in actors:
        if a["kind"] not in ("car", "bus", "truck") or a.get("cycleAmbiguous") or a["ageS"]:
            continue
        b = a["footprint"]
        x, z = b["center"]
        e = rows.setdefault(a["id"], [])
        e.append(
            [
                frame,
                x,
                z,
                b.get("axisDeg"),
                b.get("cameraCount", 0),
                b.get("boxIoU", 0),
                vehicle["wheelSpeedMps"],
                vehicle["yawRateDegS"],
            ]
        )
        del e[:-6]
    return rows


def observation(a, v, lane, hist, zone):
    b = a["footprint"]
    if (
        not a["forecast"]
        or a.get("cycleAmbiguous")
        or a.get("unimpededForecast")
        or a.get("sideCameraFootprint")
        or a["ageS"] > 0
        or len(hist) < 3
        or b.get("axisDeg") is None
    ):
        return
    x, z = b["center"]
    vx, vz = [u - w for u, w in zip(a["forecast"][0], a["at"])]
    if not (4 < z < 51 and -33 < vz < -3 and 1 < v < 19 and abs(vx) < 12):
        return
    q = reference(lane, z)
    if not q:
        return
    base, slope = q
    side = x - base
    drift = vx - vz * slope
    theta = (b["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    if not (-9 < side < -1.6 and abs(slope) < 0.45 and abs(theta) < 50):
        return
    # IMU rotation over the track history. Express older locations in today's camera coordinates.
    delta = 0.0
    ex = ez = 0.0
    points = []
    for r, t in zip(hist[::-1], hist[-2::-1]):
        dt = (r[0] - t[0]) / 60
        if not 0.1 <= dt <= 0.41:
            break
        turn = math.radians((r[7] + t[7]) * 0.5 * dt)
        dist = 0.5 * (r[6] + t[6]) * dt
        ex -= math.sin(delta - turn * 0.5) * dist
        ez -= math.cos(delta - turn * 0.5) * dist
        delta -= turn
        px = ex + t[1] * math.cos(delta) + t[2] * math.sin(delta)
        pz = ez - t[1] * math.sin(delta) + t[2] * math.cos(delta)
        w = reference(lane, pz)
        if w is None:
            break
        points.append((px - w[0], pz, (hist[-1][0] - t[0]) / 60, t[4], t[5]))
    if len(points) < 2:
        return
    prev, depth, dt, _, _ = points[-1]
    mid = points[len(points) // 2 - 1]
    avg = sum(p[0] for p in points) / len(points)
    spread = max(abs(p[0] - side) for p in points)
    rate = (z - depth) / dt
    feature = [
        side,
        drift,
        theta,
        slope,
        vx,
        vz,
        z,
        v,
        zone,
        b.get("cameraCount", 0),
        b.get("boxIoU", 0),
        b["lengthM"],
        b["widthM"],
        a["confidence"],
        dt,
        rate,
        rate - vz,
        avg - side,
        (side - prev) / dt,
        (side - mid[0]) / mid[2],
        spread,
        sum(p[3] > 1 for p in points),
        sum(p[4] for p in points) / len(points),
        a["at"][0] - x,
        a["at"][1] - z,
        float(bool(a.get("motionQuarterSeconds"))),
        float("front-wide" in a["views"]),
        hist[-1][7],
        abs(theta),
        abs(drift),
        abs(rate - vz),
        abs(avg - side),
    ]
    return feature


def supported(row):
    (
        side,
        drift,
        theta,
        _slope,
        _vx,
        vz,
        _z,
        _v,
        zone,
        count,
        _iou,
        _lg,
        _w,
        _confidence,
        _dt,
        rate,
        _err,
        _avg,
        trend,
        _short,
        spread,
        stereo,
    ) = row[:22]
    return (
        -7 < side < -2.1
        and vz < -5
        and rate < -3
        and abs(theta) < 30
        and abs(trend) < 2.6
        and spread < 1.8
        and abs(drift) < 3.8
        and (stereo or count > 1)
        and (not zone or abs(drift) < 1.9 and abs(theta) < 21 and abs(trend) < 1.7)
    )


def model_path(row, lane, pred):
    _side, _drift, theta, slope, _vx, vz, z, v = row[:8]
    pos = reference(lane, z)[0]
    lateral, yaw = pred
    motion = []
    for j in range(1, 13):
        t = j * 0.25
        w = reference(lane, z + vz * t)
        if not w:
            return
        phase = min(1, t / max(0.5, min(2.5, z / (v - vz))))
        dx = w[0] - pos + phase * max(-0.85, min(0.85, lateral))
        ang = math.degrees(math.atan(w[1]) - math.atan(slope)) + phase * (max(-7, min(7, yaw)) - theta)
        motion.append([round(float(dx), 3), round(vz * t, 3), round(float(ang), 2)])
    return motion


def encounter_features(row):
    _, drift, angle, _, _, vz, z, speed = row[:8]
    duration, long_rate, short_rate, stereo = row[14], row[18], row[19], row[21]
    return [
        *row,
        z / max(1.0, speed - vz),
        drift + math.tan(math.radians(angle)) * abs(vz),
        abs(drift - long_rate),
        abs(drift - short_rate),
        stereo * 0.2 / duration,
        abs(vz),
        abs(long_rate),
        abs(short_rate),
    ]


def linear_encounter(row):
    side, drift, angle, _, _, vz, _, _, junction, cameras = row[:10]
    rate, spread, stereo, curved = row[15], row[20], row[21], row[25]
    # A longitudinal approach must be visible in two time windows. At
    # junctions at least one exposure must also resolve a second view.
    return (
        side < -2
        and cameras > 0
        and abs(angle) <= 30
        and -23 < vz < -3
        and rate < -2
        and abs(drift) < 5
        and spread < 2.5
        and not curved
        and (not junction or stereo > 0 or cameras >= 2)
    )


def predict(row, weights):
    if isinstance(weights, dict):
        from .visual_reserve import raw_score

        features = encounter_features(row)
        return [raw_score(weights[k], features) for k in ("offset", "axis")]
    mean, std, b = np.split(np.asarray(weights), [SIZE, 2 * SIZE])
    return np.r_[1, np.clip((row - mean) / std, -4, 4)] @ b.reshape(-1, 2)


def alternative(actor, speed, lane, hist, zone, weights):
    row = observation(actor, speed, lane, hist, zone)
    if actor.get("motionQuarterSeconds") or row is None or row[5] < -23:
        return
    support = linear_encounter if isinstance(weights, dict) else supported
    if not support(row):
        return
    motion = model_path(row, lane, predict(row, weights))
    if not motion:
        return
    return {
        **actor,
        "motionQuarterSeconds": motion,
        "poseAllowanceM": max(0.35, actor.get("poseAllowanceM", 0.0)),
    }


def verify(collision, actors, speed, lane, history, zone, weights, path, forecast):
    if isinstance(weights, dict) and "edge" in weights:
        from . import edge_motion
        return edge_motion.verify(collision, actors, lane, history, zone, weights["edge"], path, forecast)
    if isinstance(weights, dict) and "joint" in weights:
        from . import motion_context
        return motion_context.verify(collision, actors, lane, history, zone, weights["joint"], path, forecast)
    # No change to any range or longitudinal rate. Keep the primary forecast for
    # the immediate approach and the full original sweeps of all other actors.
    if collision["timeS"] < 0.75:
        return
    key = collision["actor"]
    a = next(a for a in actors if a["id"] == key)
    other = alternative(a, speed, lane, history.get(key, ()), zone, weights)
    if not other:
        return
    dense = [(0.0, 0.0, 0.0, 0.0)]
    for pose in path:
        dense.extend((tuple((x + y) / 2 for x, y in zip(dense[-1], pose, strict=True)), pose))
    if forecast(dense[:6], [a]) or forecast(dense, [other if b is a else b for b in actors]):
        return
    return {
        "actor": key,
        "originalConflictS": collision["timeS"],
        "samples": len(history[key]),
        "motionQuarterSeconds": other["motionQuarterSeconds"],
        "poseAllowanceM": other["poseAllowanceM"],
    }
