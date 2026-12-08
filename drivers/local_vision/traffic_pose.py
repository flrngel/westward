"""Correct ambiguous vehicle poses using camera geometry and a short lane-relative motion forecast."""

import json
import math
from pathlib import Path

from drivers.local_vision.oncoming import estimate, reference

MODELS = None
TEMPORAL = None


def wrap(deg):
    return (deg + 90) % 180 - 90


def predictors(a, shape, lane, junction, speed, velocity):
    x, z = shape["center"]
    if (
        a["kind"] not in ("car", "bus", "truck")
        or a.get("cycleAmbiguous")
        or a["ageS"] > 0.61
        or not -12 < z < 45
        or abs(x) > 14
        or shape["axisDeg"] is None
    ):
        return None
    pose = reference(lane, z)
    if not pose or abs(pose[1]) > 0.5:
        return None
    center, slope = pose
    yaw = wrap(shape["axisDeg"] - math.degrees(math.atan(slope)))
    vx, vz = velocity or (0.0, 0.0)
    dx, dz = a["at"]
    return [
        x,
        z,
        x - center,
        yaw,
        vx,
        vz,
        vx - slope * vz,
        slope,
        shape["lengthM"],
        shape["widthM"],
        shape.get("cameraCount", 0),
        shape.get("boxIoU", 0),
        shape.get("worstViewIoU", 0),
        dx - x,
        dz - z,
        float(junction),
        speed,
        a["ageS"],
        min(a.get("stationaryObservedS", 0), 3.0),
        a["confidence"],
        int(velocity is not None),
        int(bool(shape.get("wheelViews"))),
        int("front-main" in a["views"]),
        int("front-wide" in a["views"]),
        int("rear" in a["views"]),
        int("left-pillar" in a["views"] or "right-pillar" in a["views"]),
        int("left-repeater" in a["views"] or "right-repeater" in a["views"]),
        float(abs(yaw)),
        abs(vx - slope * vz),
        math.hypot(vx, vz),
    ]


def correction(models, features):
    """Retain raw cross traffic, close leads and converging two-view tracks."""
    _, z, side, yaw, _, vz, drift = features[:7]
    if abs(side) <= 2.15 or abs(yaw) >= 55 or z <= -4 or z >= 38:
        return None
    if features[15] and (abs(yaw) >= 22 or abs(drift) >= 1.4):
        return None
    if side * drift < 0 and abs(drift) > 0.55 and features[10] >= 2 and abs(yaw) > 5 and vz * yaw * drift > 0:
        return None
    risk = estimate(models["intrusion"], features)
    if risk > 0.15:
        return None
    angle = estimate(models["yaw"], features)
    rate = estimate(models["drift"], features)
    if abs(wrap(yaw + angle)) >= 18 or abs(rate) >= 0.95:
        return None
    lateral = estimate(models["x"], features)
    margin = 0.22 if risk <= 0.025 else 0.49
    if len(features) == 50 and risk > .03:
        margin += .03
    return (max(-0.7, min(0.7, lateral)), max(-45.0, min(45.0, angle)), rate, margin)


def forecast_traffic(actors, lane, junction, speed, windows=None):
    """Calibrate apparent lateral drift and yaw, keeping the measured longitudinal range."""
    global MODELS, TEMPORAL
    for a in actors:
        if a.get("motionQuarterSeconds") or a.get("unimpededForecast") or a.get("cycleAmbiguous"):
            continue
        shape = a["footprint"]
        velocity = [v - q for v, q in zip(a["forecast"][0], a["at"])] if a["forecast"] else None
        if windows is None:
            features = predictors(a, shape, lane, junction, speed, velocity)
            if MODELS is None:
                MODELS = json.loads(Path(__file__).with_suffix(".json").read_text())
            models = MODELS
        else:
            features = windows.get(a["id"])
            if TEMPORAL is None:
                TEMPORAL = json.loads(Path(__file__).with_name("lane_history.json").read_text())
            models = TEMPORAL
        if not features:
            continue
        adjust = correction(models, features)
        if not adjust:
            continue
        offset, angle, rate, margin = adjust
        x, z = shape["center"]
        slope = features[7]
        vz = features[5]
        # Never create motion for an untracked or stationary observation.
        if not velocity or math.hypot(*velocity) < 0.35:
            rate, vz = 0.0, 0.0
        motion = []
        for i in range(1, 13):
            t = i / 4
            pose = reference(lane, z + vz * t)
            if not pose:
                break
            dx = pose[0] - (x - features[2]) + t * rate
            turn = math.degrees(math.atan(pose[1]) - math.atan(slope))
            motion.append([round(dx, 3), round(vz * t, 3), round(turn, 2)])
        if len(motion) != 12:
            continue
        a["footprint"] = dict(
            shape, center=[round(x + offset, 3), z], axisDeg=round(wrap(shape["axisDeg"] + angle), 2)
        )
        a["poseAllowanceM"] = margin
        a["motionQuarterSeconds"] = motion
        a["forecast"] = [[round(a["at"][0] + dx, 2), round(a["at"][1] + dz, 2)] for dx, dz, _ in motion[3::4]]
        a["forecastSource"] = "camera traffic pose regression"
