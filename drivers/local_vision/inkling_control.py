"""The decision is one maneuver plus one wheel target, produced together by the local model."""

import math
from .navigation_policy import ACTIONS, DESCRIPTION

# The longitudinal servo requests 1.5 m/s² for each m/s of speed error.
# Retain the original 0.7 m/s error exactly for existing checkpoints.
APPROACH_SPEED_DROP = {"legacy": 0.7, "service-1.6": 1.6 / 1.5}

WHEEL = dict(
    zip(
        "abcdefghijklm",
        (
            -1.0,
            -0.55,
            -0.28,
            -0.13,
            -0.06,
            -0.02,
            0.0,
            0.02,
            0.06,
            0.13,
            0.28,
            0.55,
            1.0,
        ),
        strict=True,
    )
)
WHEEL_INSTRUCTION = (
    " Return two characters together: the maneuver letter followed by the desired steering rack "
    "target. Negative turns left, positive turns right. Normalized rack targets: "
    + ", ".join(f"{k}={v:g}" for k, v in WHEEL.items())
    + ". Example format: Eg.\n"
)
CONTROL_QUESTION = (
    "Read the forward-mounted cameras. Which traffic control is visible for the pictured "
    "approach? A facing STOP sign, B no facing STOP sign or governing light visible, C red traffic light, "
    "D amber traffic light, E green traffic light. Reply with one letter."
)


def joint_prompt(prompt):
    if not prompt.startswith(DESCRIPTION):
        raise ValueError("Unexpected driving contract")
    return (
        DESCRIPTION.replace("Reply with one letter:", "Maneuver choices:").rstrip()
        + WHEEL_INSTRUCTION
        + prompt[len(DESCRIPTION) :]
    )


def wheel_code(target):
    return min(WHEEL, key=lambda k: abs(WHEEL[k] - target))


def actuate(decision, state, *, actuator="legacy"):
    if actuator not in APPROACH_SPEED_DROP:
        raise ValueError(f"Unknown driving actuator {actuator!r}")
    if len(decision) != 2 or decision[0] not in ACTIONS or decision[1] not in WHEEL:
        raise ValueError(f"Invalid maneuver/rack decision {decision!r}")
    action = ACTIONS[decision[0]]
    bus = state["instruments"]
    v = abs(bus["wheelSpeedMps"])
    limit = state["navigation"]["limitMph"] * 0.44704
    lead = min(
        (
            a["xzM"][1]
            for a in state["roadUsers"]
            if abs(a["xzM"][0]) < 2.1 and a["xzM"][1] > 0
        ),
        default=None,
    )
    target = {
        "hold": 0.0,
        "approach_stop": max(0, v - APPROACH_SPEED_DROP[actuator]),
        "creep": 1.5,
        "follow": min(
            limit, max(0, (lead - 4) / 2) if lead is not None else min(7, v + 0.2)
        ),
        "proceed": limit,
        "ease_left": min(limit, 5.0),
        "ease_right": min(limit, 5.0),
        "reverse": 1.0,
    }[action]
    sign = state["stopSign"]
    intervention = None
    if sign["state"] == "approaching" and action != "reverse":
        room = max(0.0, sign["signAheadM"] - 3.4 - 0.2 * v)
        cap = math.sqrt(2 * 2.5 * room)
        if target > cap:
            target = cap
            intervention = "visual_stop_envelope"
    if lead is not None and action != "reverse":
        cap = math.sqrt(2 * 3 * max(0.0, lead - 4.5 - 0.35 * v))
        if target > cap:
            target = cap
            intervention = "visual_road_user_envelope"
    gear = "R" if action == "reverse" else "D"
    steer = WHEEL[decision[1]]
    # The body controller slews the rack at the physical steering motor's rate.
    if bus["gear"] != gear:
        return {
            "steer": 0,
            "brake": 1,
            "throttle": 0,
            **({"gear": gear} if v < 0.1 else {}),
        }, intervention
    acc = max(-7.5, min(2.0, 1.5 * (target - v)))
    if target == 0:
        acc = -max(3.2, min(7.5, v * 2))
    force = (
        acc
        + 0.92
        + 0.0024 * v * v
        - 9.81 * math.sin(math.radians(bus["pitchDeg"])) * (1 if gear == "D" else -1)
    )
    return {
        "steer": steer,
        "throttle": min(0.78, max(0, force / 5.0)) if target > 0 else 0.0,
        "brake": 0.92 if v < 0.2 and target == 0 else min(1.0, max(0, -force / 8.5)),
    }, intervention
