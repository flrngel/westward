"""Short-term camera track motion in road coordinates. No route IDs or world coordinates."""

import json
import math
from pathlib import Path

WEIGHTS = tuple(json.loads(Path(__file__).with_suffix(".json").read_text())["weights"])


def lane_pose(lane, z):
    stations = [lane[0]]
    for point in lane[1:]:
        if point[1] <= stations[-1][1]:
            break
        stations.append(point)
    def value(d):
        for a, b in zip(stations, stations[1:]):
            if d <= b[1]:
                return a[0] + (b[0]-a[0]) * max(0., (d-a[1]) / (b[1]-a[1]))
        return stations[-1][0]
    lo, hi = max(0., z-5), min(stations[-1][1], z+5)
    if hi - lo < 3:
        return None
    return value(z), (value(hi)-value(lo)) / (hi-lo)


def motion_features(shape, velocity, lane, junction):
    """Resolve measured transverse speed and the direction implied by the body fit."""
    x, z = shape["center"]
    axis = shape["axisDeg"]
    if not velocity or axis is None or not -1 < z < 35:
        return None
    pose = lane_pose(lane, z)
    if pose is None:
        return None
    center, slope = pose
    vx, vz = velocity
    yaw = (axis - math.degrees(math.atan(slope)) + 90) % 180 - 90
    drift = vx - slope * vz
    if (abs(x - center) < 2.45 or abs(x - center) > 10 or abs(yaw) > 26 or
            abs(vz) < 2 or abs(drift) > 0.46 * abs(vz) + 1.5 or abs(slope) > .35):
        return None
    # Strong nonparallel motion at a junction could signal an actual turn.
    if junction and (abs(yaw) > 12 or abs(drift) > 1.65):
        return None
    aligned = math.tan(math.radians(yaw)) * vz
    reliable = shape.get("cameraCount", 0) >= 2 and shape.get("boxIoU", 0) >= .7
    features = [drift, aligned, drift * reliable, aligned * reliable,
                drift * (abs(yaw) > 12), drift * junction, aligned * junction]
    return features, center, slope


def predict_tracks(actors, lane, junction):
    """Use learned transverse displacement for lane-parallel vehicles only."""
    for actor in actors:
        if (actor["kind"] not in ("car", "truck", "bus") or actor["ageS"] > .21
                or actor.get("motionQuarterSeconds") or not actor["forecast"]
                or actor["relation"].startswith("blocking") or actor.get("cycleAmbiguous")):
            continue
        at = actor["at"]
        vx, vz = (v - a for v, a in zip(actor["forecast"][0], at))
        shape = actor["footprint"]
        info = motion_features(shape, (vx, vz), lane, junction)
        if not info:
            continue
        features, center, slope = info
        x, z = shape["center"]
        side = x - center
        # Preserve an observed cut-in and short-range corner threats. Do not
        # project an uncertain distant sideways velocity for three seconds.
        if abs(side) < shape["widthM"]/2 + 1.35 or (z < 8 and abs(features[0]) > .8):
            continue
        if (abs(features[0]) > .8 and abs(features[1]) > .55 and features[0]*features[1] > 0
                and features[0]*side < 0 and abs(features[0] - features[1]) < .65):
            continue
        drift = sum(w*f for w, f in zip(WEIGHTS, features))
        motion = []
        for i in range(1, 13):
            t = i/4
            nxt = lane_pose(lane, z + vz*t)
            if nxt and 0 <= z + vz*t <= lane[-1][1]:
                dx = nxt[0] - center
                turn = math.degrees(math.atan(nxt[1]) - math.atan(slope))
            else:
                dx = slope*vz*t
                turn = 0.
            motion.append([round(dx + drift*t, 3), round(vz*t, 3), round(turn, 2)])
        actor["motionQuarterSeconds"] = motion
        actor["forecast"] = [[round(at[0]+dx, 2), round(at[1]+dz, 2)] for dx,dz,_ in motion[3::4]]
        actor["forecastSource"] = "camera lane drift regression"
