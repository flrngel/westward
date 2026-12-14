"""Measure where legal camera proposals can reproduce a clean demonstrated trajectory."""

import hashlib
import math

from motion_preferences import closest_distance

from drivers.local_vision.recovery_control import maneuver_command
from drivers.local_vision.wheel_forecast import xstate


def record(q, arc, row, camera, applied):
    if arc is None or len(arc) != 15:
        return
    obs, scene, state = row["observation"], row["roadScene"], row["modelInput"]
    names = set(state["feasiblePaths"])
    opts = []
    for plan in scene["plans"]:
        if plan["name"] not in names or not plan["allowed"]:
            continue
        cmd = maneuver_command(
            plan["name"],
            plan,
            obs["vehicle"],
            obs["vision"],
            obs["routeEstimate"],
            scene,
            obs["surround"]["cornerHazard"],
        )
        if plan["name"] == row["decisionInterval"]["maneuver"] and cmd != applied:
            raise ValueError("Current named maneuver has a different applied command")
        opts.append(
            {
                "name": plan["name"],
                "allowed": True,
                "path": plan["path"],
                "timed": plan["timed"],
                "targetMps": plan["targetMps"],
                "control": cmd,
                "corridorErrorM": max(closest_distance(pt, plan["path"]) for pt in arc)
                if plan["name"] not in ("yield", "back_off") and len(plan["path"]) >= 2
                else None,
                "future1": plan["timed"][3][1:],
                "future3": plan["timed"][11][1:],
            }
        )
    if {o["name"] for o in opts} != names:
        raise ValueError("Unrecorded eligible maneuver")
    y = q["evaluator"]
    if any(
        math.dist(arc[k][:2], y[n][:2]) > 0.012
        for k, n in ((4, "future1"), (14, "future3"))
    ):
        raise ValueError("Demonstrated travel is not aligned to the observation")
    return {
        "schema": "westward.checked-motion.v2",
        "selected": row["decisionInterval"]["maneuver"],
        "frame": q["frame"],
        "cameraSHA256": hashlib.sha256(camera).hexdigest(),
        "state": state,
        "x": xstate(state).tolist(),
        "options": opts,
        "refused": [
            {
                "name": p["name"],
                "reason": p["reason"],
                "targetMps": p["targetMps"],
                "conflict": p.get("conflict"),
            }
            for p in scene["plans"]
            if not p["allowed"]
        ],
        "source": {
            "future1": arc[4],
            "future3": arc[14],
            "arc": arc,
            "command": q["command"],
        },
        "nearStraight": max(abs(p[0]) for p in arc) <= 0.65
        and q["command"].get("indicator", "off") == "off",
    }
