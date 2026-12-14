"""A measured pedal response for D1's already selected low-speed through path."""

import hashlib
import math

from safetensors import safe_open

from .cruise import following_speed_after_step
from .trajectory_planner import pedal_acceleration

FILE = "queue-tracking.safetensors"
SCHEMA = "westward-queue-tracking-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    with safe_open(path, framework="numpy") as f:
        if f.metadata() != meta(parent) or list(f.keys()) != ["sustain"]:
            raise ValueError("Incompatible queue tracking checkpoint")
        gain = f.get_tensor("sustain")
    if gain.shape not in ((1,), (2,), (3,)) or not 0 < gain[0] <= 1:
        raise ValueError("Invalid queue tracking gain")
    if len(gain) >= 2:
        if gain[1] != 4.0 or (len(gain) == 3 and not 0 < gain[2] <= 1):
            raise ValueError("Invalid opening queue range")
        return tuple(map(float, gain))
    return float(gain[0])


def room(packet, scene, plan, *, opening=False, approach=False):
    """Return the unused acceleration inside a checked low speed path."""
    bus, vis = packet["vehicle"], packet["vision"]
    v, target = bus["wheelSpeedMps"], plan["targetMps"]
    gap, closing = vis["frontGapM"], vis["closingMps"]
    if approach:
        # A distant mapped light still requires a checked stop. Only sustain
        # existing motion when the vehicle ahead is already pulling away.
        line = scene["stopPositionM"]
        if (
            not opening
            or line is None
            or line <= 18
            or scene["signal"]["aspect"] != "unknown"
            or scene["signal"]["clearingIntersection"]
            or "laneEndAheadM" in scene
            or any(a.get("cycleAmbiguous") for a in scene["actors"])
        ):
            return 0.0
    if (
        plan["name"] != ("approach_stop" if approach else "proceed")
        or not plan["allowed"]
        or plan["conflict"]
        or plan["indicator"] != "off"
        or "stopBeforeM" in plan
        or plan.get("targetLaneSide")
        or plan.get("turnApexAheadM") is not None
        or plan.get("brakeReserveAfterS")
        or any(
            k in plan for k in ("releaseEvidence", "paceEvidence", "corridorEvidence", "receivingLimitMps")
        )
        or (not approach and scene["stopPositionM"] is not None)
        or scene["occludedSides"]
        or scene.get("inboundReserve")
        or scene["rule"]
        or scene["crosswalk"]
        or scene["signal"]["aspect"] in ("red", "amber")
        or packet["surround"]["cornerHazard"]
        or bus["gear"] != "D"
        or v < 0
        or not v + 0.08 < target < 5
        or gap is None
        or closing is None
        or closing >= 0
        or not vis["rangeObserved"]
        or vis["provisionalRange"]
        or vis["rangeAcquired"]
        or vis["rearBrakeFaces"]
        or vis["trackedRearPanel"]
        or (opening and (gap < 4.0 or target <= 1.25))
        or (
            (not opening or (approach and v >= 2.0))
            and any(not a or abs(a["gapM"] - gap) >= 0.8 for a in (vis["mainLead"], vis["wideLead"]))
        )
        or any(
            a["kind"] not in ("car", "bus", "truck") and abs(a["at"][0]) < 4 and -2 < a["at"][1] < gap + 5
            for a in scene["actors"]
        )
    ):
        return 0.0
    # Keep the next wheel speed within the first swept interval, both
    # with a stopped lead and with the original slow maneuver target.
    dt, _, forward = plan["timed"][0]
    if dt != 0.25 or not math.isfinite(forward):
        return 0.0
    preview = 2 * (forward - 0.005 - v * dt) / dt**2
    stationary = following_speed_after_step(v, gap, 0.0, 0.2)
    current = pedal_acceleration(v, target)
    ceiling = min(bus["longitudinalAccelMps2"], 2.4 * (target - v), 3.55, preview, (stationary - v) / 0.2)
    headroom = min(1.0, ceiling - current)
    # More gradual releases can be smaller than 0.12. Keep the current
    # measured acceleration and the stationary-leader envelope as ceilings.
    return headroom if headroom > (0.03 if opening else 0.12) else 0.0
