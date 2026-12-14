"""Derive conservative stopping boundaries from the current camera and onboard route."""

import math


def approach(scene, ob, st):
    sig = scene["signal"]
    v = ob["vehicle"]["wheelSpeedMps"]
    if not -0.015 <= v < 8.0:
        return
    active = {p["name"] for p in scene["plans"] if p["allowed"]}
    stop = scene["stopPositionM"]
    green = (
        sig["associated"]
        and sig["aspect"] == "green"
        and sig.get("observed") == "green"
        and (sig.get("observationAgeS") or 0) <= 0.21
    )
    line_values = [
        s for s in (sig.get("mappedLineM"), sig.get("stopLineM")) if s is not None
    ]
    line = min(line_values, default=math.inf)
    kind = None
    if (
        stop is not None
        and 5.0 < stop < 48
        and active & {"approach_stop", "approach_crosswalk", "approach_junction"}
    ):
        kind = "approach to a stopping boundary"
    elif green and "proceed" in active and -6 < line < 40:
        kind = "observed green approach"
    elif v <= 0.25 and "proceed" in active and not scene.get("junction") and line > 28:
        kind = "stationary departure"
    if not kind:
        return
    # A new acceleration must never be a way around a waiting lane, an occupied junction,
    # an ambiguous side, or a stopping boundary already too close for this vehicle.
    rule = scene.get("rule") or ""
    if (
        rule
        and not (
            kind == "approach to a stopping boundary"
            and rule.startswith(("stop at ", "approach stop", "yield at "))
        )
        and not (
            kind != "approach to a stopping boundary"
            and rule.startswith("slow for predicted")
        )
    ):
        return
    limits = [stop] if stop is not None else []
    if scene["crosswalk"]:
        limits.append(scene["crosswalk"]["nearM"] - 0.5)
    junction = scene.get("junction")
    if junction and not green and stop is None:
        return
    if not green and -4 < line < 65:
        limits.append(line - 0.8)
    if any(not math.isfinite(z) or z <= 3.45 for z in limits):
        return
    # On green, retain an immediate full stop before an uncrossed bar in case the next
    # exposure withdraws clearance. A bar already behind the entire vehicle is irrelevant.
    if green and -2.33 < line <= 3.45:
        return
    brake_limit = min(
        [
            *limits,
            *([line - 0.45] if green and line > 3.45 and not sig["committed"] else []),
        ],
        default=math.inf,
    )
    return dict(kind=kind, limit=min(limits, default=math.inf), brakeLimit=brake_limit)
