"""Estimate the speed of a visually confirmed vehicle in the forward corridor."""
import json
import math
from pathlib import Path

from .oncoming import estimate

MODEL = None
MOVING = None


def predictors(tracks, main, wide, gap, ego, speed):
    if gap is None or speed is None or gap < 3 or ego < 0:
        return None
    lead = next((obj for obj in (main, wide) if obj and "trackId" in obj and abs(obj["gapM"]-gap)<.2), None)
    if not lead:
        return None
    track = next((t for t in tracks if t["id"] == lead["trackId"]), None)
    if (not track or track["kind"] not in ("car","truck","bus") or track.get("cycleAmbiguous")
            or track["ageS"] > 0 or "body" not in track or track.get("relativeForwardMps") is None):
        return None
    body = track["body"]
    x,z = body["center"]
    yaw = abs((body["axisDeg"] + 90) % 180 - 90)
    if yaw > 20 or abs(x) > 2.1 or body["cameraCount"] < 2 or body["boxIoU"] < .68:
        return None
    observed = track["relativeForwardMps"] + ego
    return [speed, observed, ego, gap, abs(x), yaw, abs(track.get("relativeRightMps") or 0),
            body["boxIoU"], body["cameraCount"], track["confidence"], body["lengthM"],
            min(2.,track.get("stationaryObservedS", 0)), int(bool(body.get("wheelViews"))),
            min(30.,abs(main["gapM"]-wide["gapM"])) if main and wide else 30.]


def velocity(features):
    global MODEL, MOVING
    if MODEL is None:
        MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
    speed, observed = features[:2]
    # A forward-velocity estimate cannot release a stationary obstacle.
    if observed < .6 or features[11] > .3 or features[6] > 1.6:
        return min(speed, max(0., observed))
    baseline = min(max(speed, observed), max(0., estimate(MODEL, features)))
    if baseline < 2.5 or observed < 2.5 or speed <= 2.:
        return baseline
    # Only apply the higher-resolution moving fit where optical range,
    # body tracking and the conservative estimator all indicate motion.
    if MOVING is None:
        MOVING = json.loads(Path(__file__).with_name("moving_lead.json").read_text())
    return min(baseline + 1.5, max(speed, observed), max(0., estimate(MOVING, features)))
