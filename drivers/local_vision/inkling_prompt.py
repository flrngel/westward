"""Shared observation contract for Inkling training and local inference."""

import hashlib
import json


def fields(data, names):
    return {name: data[name] for name in names.split() if name in data}


def driving_prompt(observation, image_digest):
    """Accept only the pre-action onboard message. Return text and the letter decoder."""
    state = {
        "vehicle": fields(
            observation["vehicle"],
            "speedMph wheelSpeedMps yawRateDegS pitchDeg rackDeg gear throttle brake",
        ),
        "navigation": fields(observation["navigation"], "limitMph"),
        "road": fields(
            observation["road"],
            "location signalForOurApproach signalEvidence stopLineAheadM clearingIntersection continueOnAmber visibleCrosswalk plannedStopLineAheadM occludedSides",
        ),
        "roadUsers": [
            fields(a, "kind relation rightForwardM conflictsWith inOneSecondM")
            for a in observation["nearbyRoadUsers"]
        ],
    }
    turn = observation["navigation"].get("nextTurn")
    if turn:
        state["navigation"]["nextTurn"] = fields(turn, "direction distanceM angleDeg")
    plans = observation["feasiblePaths"]
    order = sorted(
        plans,
        key=lambda name: hashlib.sha256(f"{image_digest}/{name}".encode()).digest(),
    )
    letters = {chr(65 + i): name for i, name in enumerate(order)}
    state["choices"] = {
        letter: {
            "maneuver": name,
            **fields(
                plans[name],
                "targetMph inThreeSecondsM fasterTrafficApproachingFromBehind",
            ),
        }
        for letter, name in letters.items()
    }
    prompt = (
        "Choose the next driving maneuver. The image shows synchronized vehicle cameras and their ego-forward "
        "reconstruction. Coordinates are metres right and forward. Use the instruments, navigation and checked "
        "paths below. Obey the governing signal, protect road users, and make progress when clear. "
        "Reply with exactly one offered letter.\n"
        + json.dumps(state, separators=(",", ":"), allow_nan=False)
    )
    return prompt, letters
