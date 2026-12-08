"""Estimate where opposing vehicles pass relative to the reconstructed travel lane."""
import json
import math
from pathlib import Path

from .lane_motion import lane_pose

MODEL = None


def reference(lane, z):
    end = min(30., lane[-1][1])
    if end < 10:
        return None
    section = min(end, max(0., z))
    pose = lane_pose(lane, section)
    if pose is not None:
        center, slope = pose
        return center + (z-section) * slope, slope


def predictors(shape, vx, vz, lane, junction):
    x, z = shape["center"]
    if shape["axisDeg"] is None or not (6 <= z <= 47 and vz < -2 and abs(vx) < 2 + .55 * abs(vz)):
        return None
    pose = reference(lane, z)
    if not pose:
        return None
    center, slope = pose
    yaw = (shape["axisDeg"] - math.degrees(math.atan(slope)) + 90) % 180 - 90
    side = x - center
    drift = vx - slope * vz
    if not (-9 < side < -1.45 and abs(slope) < .4 and abs(yaw) < 28):
        return None
    if junction and (abs(yaw) > 12 or abs(drift) > 1.6):
        return None
    return [side, drift, yaw, z, vz, shape.get("cameraCount", 0), shape.get("boxIoU", 0),
            shape["widthM"], int(junction), slope, x, vx, int(bool(shape.get("wheelViews")))]


def estimate(forest, values):
    total = forest["bias"]
    for tree in forest["trees"]:
        i = 0
        while len(node := tree[i]) > 1:
            col, threshold, left, right = node
            i = left if values[col] <= threshold else right
        total += node[0]
    return total


def predict_oncoming(actors, lane, junction):
    global MODEL
    for a in actors:
        if (a["kind"] not in ("car", "bus", "truck") or a["ageS"] > .21 or not a["forecast"]
                or a.get("motionQuarterSeconds") or a.get("cycleAmbiguous") or a["relation"].startswith("blocking")):
            continue
        vx, vz = (v - p for v, p in zip(a["forecast"][0], a["at"]))
        shape = a["footprint"]
        features = predictors(shape, vx, vz, lane, junction)
        if not features:
            continue
        side, drift, yaw, z = features[:4]
        # Don't move a close, crossing or independently corroborated intruder
        # out of the path. Keep every actor in the swept-volume test.
        if (z < 12 and side > -2.6) or (drift > .8 and yaw < -6 and shape.get("cameraCount", 0) >= 2):
            continue
        if MODEL is None:
            MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
        predicted = estimate(MODEL, features)
        x = shape["center"][0]
        motion = []
        for i in range(1, 13):
            t = i / 4
            pose = reference(lane, z + vz*t)
            if not pose:
                break
            # Blend over the next second. The footprint at time zero is the
            # actual camera fit, even if the one-second prediction disagrees.
            weight = min(1., t)
            dx = pose[0] + side + weight * max(-1.4, min(1.4, predicted-side)) - x
            turn = math.degrees(math.atan(pose[1])-math.atan(features[9])) - yaw * weight
            motion.append([round(dx, 3), round(vz*t, 3), round(turn, 2)])
        if len(motion) != 12:
            continue
        a["motionQuarterSeconds"] = motion
        a["forecast"] = [[round(a["at"][0]+dx, 2), round(a["at"][1]+dz, 2)] for dx,dz,_ in motion[3::4]]
        a["forecastSource"] = "camera oncoming lane forecast"
