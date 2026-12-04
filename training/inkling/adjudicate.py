"""Offline-only evidence for conservative progress labels in an unobstructed lane."""

import math

import cv2
import numpy as np


def to_start(x, z, pose, base):
    s, c = math.sin(pose["yawRad"]), math.cos(pose["yawRad"])
    dx = pose["x"] - base["x"] - c * x + s * z
    dz = pose["z"] - base["z"] + s * x + c * z
    ss, cc = math.sin(base["yawRad"]), math.cos(base["yawRad"])
    return -cc * dx + ss * dz, ss * dx + cc * dz


def reference_labels(row, future, teacher):
    """Abstain outside a short straight path with independent two-second observations.

    Clearance is a conservative swept envelope for actors visible at the endpoints.
    This is a replay-based label, not a rollout of an alternative driving policy.
    """
    ref = row.get("operatorReference")
    if not ref or not future or future["frame"] != ref["frame"] + 120:
        return None
    plans = {p["name"]: p for p in row["roadScene"]["plans"] if p["allowed"]}
    if (
        teacher not in {"yield", "creep", "proceed"}
        or not {"yield", "proceed"} <= plans.keys()
    ):
        return None
    road = row["modelInput"]["road"]
    if (
        road["location"] != "road segment"
        or road["visibleCrosswalk"]
        or road["occludedSides"]
        or road["clearingIntersection"]
        or road["plannedStopLineAheadM"] is not None
        or road["constraint"]
        or road["stopLineAheadM"] is not None
        and road["stopLineAheadM"] < 50
    ):
        return None
    plan = plans["proceed"]
    path = [(x, z) for t, x, z in plan["timed"] if t <= 2]
    end = path[-1][1]
    if not 3 <= end <= 22 or any(abs(x) > 0.7 for x, _ in path):
        return None
    if plan["targetMps"] * 2.23694 > row["modelInput"]["navigation"]["limitMph"] + 0.1:
        return None
    if plan["approachingFromRear"] or any(
        a["conflictsWith"] for a in row["modelInput"]["nearbyRoadUsers"]
    ):
        return None
    # Any actor bounding box that could sweep the corridor invalidates the label.
    tracks = {}
    for exposure in (ref, future):
        pose = exposure["observerPose"]
        for light in exposure["signals"]:
            x, z = to_start(*light["stopLine"], pose, ref["observerPose"])
            if light["onRoute"] and abs(x) < 7 and -4 < z < end + 16:
                return None
        for actor in exposure["actors"]:
            point = to_start(*actor["center"], pose, ref["observerPose"])
            tracks.setdefault(actor["actorId"], []).append(
                (point, math.hypot(actor["lengthM"], actor["widthM"]) / 2)
            )
    for samples in tracks.values():
        xs, zs = zip(*(point for point, _ in samples))
        radius = max(r for _, r in samples)
        if (
            min(xs) - radius < 2.3
            and max(xs) + radius > -2.3
            and min(zs) - radius < end + 6
            and max(zs) + radius > -5
        ):
            return None

    polygons = [np.array(p, np.float32) for p in ref["pavement"]]
    # Check both sides of the body, including the front overhang, against the recorded road.
    for x, z in [(0, 0), *path]:
        for corner in (
            (x - 1.12, z - 2.4),
            (x + 1.12, z - 2.4),
            (x - 1.12, z + 2.4),
            (x + 1.12, z + 2.4),
        ):
            if not any(
                cv2.pointPolygonTest(poly, corner, False) >= 0 for poly in polygons
            ):
                return None
    return {
        "action": "proceed",
        "kind": "reference_progress",
        "futureFrame": future["frame"],
        "progressAt2sM": round(end, 2),
    }
