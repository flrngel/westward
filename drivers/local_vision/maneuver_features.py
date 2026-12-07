"""Camera and vehicle features shared by the local and Halo maneuver heads."""

import math

import numpy as np

SCHEMA = "westward.d1-maneuver-head.v2"
WEIGHTS = "maneuver-head.safetensors"
LEGACY_SCHEMA = "westward.d1-maneuver-head.v1"
RESTART = ("yield", "creep")


def legacy_representation(hidden, state):
    """Combine the image-conditioned D1 representation with continuous onboard measurements."""
    proximity = [0.0, 0.0]
    for actor in state["nearbyRoadUsers"]:
        kind = actor["kind"]
        if kind == "surface":
            continue
        vulnerable = kind in ("pedestrian", "bicycle", "rider (bicycle or motorcycle)")
        x, z = actor["rightForwardM"]
        score = math.exp(-0.5 * ((x / 3) ** 2 + (z / 6) ** 2))
        proximity[vulnerable] = max(proximity[vulnerable], score)
    # Different length scales for the unit answer embedding, speed, vehicle
    # proximity, vulnerable-user proximity and the observed crossing.
    vector = np.asarray(hidden, dtype=np.float64)
    return np.r_[vector / (np.linalg.norm(vector) * 0.065),
                 state["vehicle"]["speedMph"] / 5, 1.5 * proximity[0], 5 * proximity[1],
                 2 * float(state["road"]["visibleCrosswalk"])]


def restart_representation(hidden, state):
    """Compare the swept strip separately from the appearance of a clipped side view."""
    road = state["road"]
    strip = road["forwardStripSurface"][0]
    proposal = state["feasiblePaths"]["creep"]
    stop = road["plannedStopLineAheadM"]
    gap = state["temporal"]["frontGapM"]
    # A longer visual length scale transfers short, clear restart examples
    # across changes of background. Keep traffic and crossing cues local.
    x = legacy_representation(hidden, state)
    x[:-4] *= 0.065 / 0.18
    return np.r_[x, 3 * strip["occludedFraction"], 2 * (1 - strip["livePavementFraction"]),
                 2 * (1 - strip["evidenceWeight"]), proposal["inThreeSecondsM"][1] / 3,
                 3 * max(0, 1 - gap / 10) if gap is not None else 0,
                 3 * max(0, 1 - stop / 15) if stop is not None else 0,
                 3 * float(road["signalForOurApproach"] in ("amber", "red"))]


def activations(x, centers):
    return np.exp(-0.5 * np.sum((centers - x) ** 2, axis=1))


def representation(hidden, state):
    """Compare open lanes across different backgrounds while separating close hazards."""
    if set(state["feasiblePaths"]) != {"yield", "proceed"}:
        return legacy_representation(hidden, state)
    road = state["road"]
    gap = state["temporal"]["frontGapM"]
    stop = road["plannedStopLineAheadM"]
    bands = road["forwardStripSurface"][:2]
    pavement = min(b["livePavementFraction"] for b in bands) if len(bands) == 2 else 0.0
    proximity = [0.0, 0.0]
    conflict = False
    for actor in state["nearbyRoadUsers"]:
        if actor["kind"] == "surface":
            continue
        conflict |= "proceed" in actor["conflictsWith"]
        x, z = actor["rightForwardM"]
        vulnerable = actor["kind"] in ("pedestrian", "bicycle", "motorcycle", "rider (bicycle or motorcycle)")
        # Lateral separation matters more than visual proximity to the side of the car.
        score = math.exp(-0.5 * ((x / 1.55) ** 2 + ((z - 3) / 5) ** 2))
        proximity[vulnerable] = max(proximity[vulnerable], score)
    vector = np.asarray(hidden, dtype=np.float64)
    return np.r_[vector / (np.linalg.norm(vector) * 0.15), state["vehicle"]["speedMph"] / 6,
                 2 * proximity[0], 5 * proximity[1], 3 * float(road["visibleCrosswalk"]),
                 3 * max(0, 1 - gap / 15) if gap is not None else 0,
                 3 * max(0, 1 - stop / 25) if stop is not None else 0,
                 3 * float(road["signalForOurApproach"] in ("amber", "red")),
                 3 * (1 - pavement), 3 * bool(road["occludedSides"]), 3 * conflict]
