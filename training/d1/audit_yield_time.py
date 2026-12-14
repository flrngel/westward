"""Account for waiting and rolling time after a full drive, using detached traffic replay only.

node scripts/nike-commute/reconstruction-reference.mjs drive.jsonl --traffic-motion | gzip > poses.gz
python training/d1/audit_yield_time.py drive.jsonl poses.gz
"""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

from measure_corridor import clearance, sweep

STEP = 12
HZ = 60
WINDOW = 1 + HZ // STEP
RANGE_M = 8.0


def traffic(sample):
    """Recover world coordinates once. Sweep all six samples from the initial ego pose."""
    pose = sample["observerPose"]
    x, z, yaw = pose["x"], pose["z"], pose["yawRad"]
    c, s = math.cos(yaw), math.sin(yaw)
    boxes = {}
    for a in sample["actors"]:
        right, forward = a["center"]
        k = a["actorId"]
        boxes[k] = (
            k,
            a["kind"],
            x - right * c + forward * s,
            z + forward * c + right * s,
            yaw - math.radians(a["axisDeg"]),
            a["widthM"],
            a["lengthM"],
        )
    return (x, z, yaw), boxes


def classify(curve, poses, distance, actor):
    if curve is None or len(poses) < WINDOW:
        return "unmeasured"
    origin, cars = poses[0]
    if distance > RANGE_M:
        for _, others in poses[1:]:
            if clearance(curve, others, origin)[0] <= RANGE_M:
                return "entersWithinOneSecond"
        return "clearForOneSecond"
    box = cars[actor]
    if box[1] not in {"car", "truck", "van", "bus"}:
        return "otherRoadUser"
    if any(actor not in others for _, others in poses):
        return "lostTrack"
    displacement = max(math.dist(box[2:4], others[actor][2:4]) for _, others in poses)
    return "nearStationaryVehicle" if displacement < 1.0 else "nearMovingVehicle"


def read_pairs(camera, replay, stats, digest):
    with camera.open("rb") as rows, gzip.open(replay) as targets:
        for i, (line, raw) in enumerate(zip(rows, targets, strict=True)):
            digest.update(line)
            r, t = json.loads(line), json.loads(raw)
            f = i * STEP
            if t["frame"] != f or r["observationFrame"] != f:
                raise ValueError(f"Discontinuous recording at {f}")
            if ref := r.get("operatorReference"):
                pose, boxes = traffic(ref)
                actual, replay_boxes = traffic(t)
                if (
                    ref["frame"] != f
                    or math.dist(pose, actual) > 0.001
                    or boxes.keys() != replay_boxes.keys()
                    or any(
                        box[1] != replay_boxes[k][1] or math.dist(box[2:], replay_boxes[k][2:]) > 0.001
                        for k, box in boxes.items()
                    )
                ):
                    raise ValueError(f"Wrong traffic tape at {f}")
                stats["anchors"] += 1
            stats["ticks"] += 1
            yield r, traffic(t)


def seconds(frames):
    return {key: round(value / HZ, 3) for key, value in sorted(frames.items())}


def audit(camera, replay):
    receipt = json.loads(camera.with_suffix(".result.json").read_text())
    if (
        receipt["startFrame"]
        or receipt["routeStartM"]
        or receipt["branchedFrom"]
        or not receipt["final"]["atGoal"]
        or receipt["controlHz"] != HZ / STEP
    ):
        raise ValueError("Expected a complete 5 Hz drive from departure")
    stats = Counter()
    waits = defaultdict(Counter)
    clock = defaultdict(Counter)
    detail = defaultdict(Counter)
    low_speed = Counter()
    digest = hashlib.sha256()
    pairs = read_pairs(camera, replay, stats, digest)
    window = deque()
    odometer = 0.0
    while True:
        while len(window) < WINDOW and (pair := next(pairs, None)):
            window.append(pair)
        if not window:
            break
        r, (origin, actors) = window[0]
        op = r["operator"]
        scene = r["roadScene"]
        plan = scene["plans"][1]
        dt = op["frame"] - r["observationFrame"]
        if not 0 < dt <= STEP or (dt != STEP and len(window) > 1) or op["trafficSeed"] != receipt["seed"]:
            raise ValueError("Inconsistent control interval")
        only_yield = list(r["modelInput"]["feasiblePaths"]) == ["yield"]
        if only_yield != (r["decisionInterval"]["authority"] == "guard"):
            raise ValueError("Ambiguous maneuver authority")
        curve = sweep(plan["path"])
        if curve is None:
            curve = sweep([p[:2] for p in scene["lane"]])
            stats["laneFallbacks"] += 1
        d, actor = clearance(curve, actors, origin) if curve is not None else (None, None)
        signal = scene["signal"]["aspect"] in ("red", "amber")
        if abs(op["speedMph"]) < 1:
            bucket = "mandatoryYield" if only_yield else "choiceAvailable"
            low_speed[bucket] += dt
            kind = classify(curve, [p for _, p in window], d, actor)
            reason = plan["reason"] if only_yield else "choice available"
            waits[reason or "unspecified"][kind] += dt
            if only_yield:
                waits["allMandatory"][kind] += dt
                if signal:
                    waits["mandatoryWithRedOrAmberEstimate"][kind] += dt
        elif only_yield:
            bucket = "rollingYieldOnly"
        elif signal or scene["stopPositionM"] is not None:
            bucket = "rollingSignalOrStop"
        elif d is None:
            bucket = "rollingUnmeasured"
        elif d <= RANGE_M:
            bucket = "rollingWithin8m"
        elif d <= 20:
            bucket = "rolling8to20m"
        else:
            bucket = "rollingBeyond20m"
        meters = op["odometerM"] - odometer
        odometer = op["odometerM"]
        nav = r["observation"]["routeEstimate"]
        mph = min(nav["curveSpeedMph"], nav["limitMph"])
        if mph <= 0:
            raise ValueError("Invalid navigation pace")
        # Disjoint attribution within a bucket. These are simultaneous
        # measurements, not an estimate of the time a different policy saves.
        if bucket == "mandatoryYield":
            key = "redOrAmber" if signal else kind
        elif bucket == "rollingBeyond20m" and scene["selected"] == "proceed":
            delta = r["targetMph"] - op["speedMph"]
            gap = r["observation"]["vision"]["frontGapM"]
            key = (
                "proceedTargetAboveSpeed"
                if delta >= 2
                else (
                    "proceedTargetBelowSpeedShortGap"
                    if delta < -2 and gap is not None and gap < 18
                    else "proceedTargetBelowSpeed"
                    if delta < -2
                    else "proceedTargetNearSpeed"
                )
            )
        else:
            key = scene["selected"]
        detail[bucket][key] += dt
        clock[bucket]["frames"] += dt
        clock[bucket]["meters"] += meters
        clock[bucket]["pace"] += meters / (mph * 0.44704)
        window.popleft()
    if (
        not stats["anchors"]
        or stats["ticks"] != receipt["controlTicks"]
        or sum(row["frames"] for row in clock.values()) != receipt["final"]["frame"]
        or abs(odometer - receipt["final"]["odometerM"]) > 0.001
    ):
        raise ValueError("Incomplete drive")
    return dict(
        version=receipt["simulatorVersion"],
        seed=receipt["seed"],
        sourceSHA256=digest.hexdigest(),
        **stats,
        belowOneMphSeconds=seconds(low_speed),
        waitSeconds={k: seconds(v) for k, v in sorted(waits.items())},
        timeBudget={
            k: {
                "seconds": round(v["frames"] / HZ, 3),
                "meters": round(v["meters"], 3),
                "breakdownSeconds": seconds(detail[k]),
                "relativeToNavPaceSeconds": round(v["frames"] / HZ - v["pace"], 3),
            }
            for k, v in sorted(clock.items())
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", type=Path)
    parser.add_argument("replay", type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2))
