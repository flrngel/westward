"""Model-facing traffic, motion and route summary for simple checked maneuvers."""


def number(x):
    if x is None:
        return "?"
    if isinstance(x, (list, tuple)):
        return ",".join(map(number, x))
    return str(round(x, 2)).removesuffix(".0")


def brief(state):
    road = state["road"]
    vehicle = state["vehicle"]
    history = state["temporal"]
    nav = state["navigation"]
    path = state["feasiblePaths"]
    turn = nav["nextTurn"]
    lines = [
        "Stay in lane. Check the front image and reconstructed traffic. Choose one feasible motion.",
        f"{nav['street']} limit {nav['limitMph']} mph. Speed {number(vehicle['speedMph'])} mph. Accel {number(vehicle['longitudinalAccelMps2'])} m/s2. Yaw {number(vehicle['yawRateDegS'])} deg/s.",
        f"{road['location']}. Signal {road['signalForOurApproach']} ({road['signalEvidence']}). Line {number(road['stopLineAheadM'])} m. Planned stop {number(road['plannedStopLineAheadM'])} m.",
        f"Crosswalk {road['visibleCrosswalk']}. Clearing intersection {road['clearingIntersection']}. Constraint {road['constraint'] or 'none'}.",
        f"Lead gap {number(history['frontGapM'])} m. Closing {number(history['closingMps'])} m/s. Contact {number(history['timeToContactS'])} s.",
        f"Previous {history['previousManeuver']} for {number(history['intentAgeS'])} s. {history['trigger']}.",
    ]
    if turn:
        lines.append(f"Turn {turn['direction']} in {number(turn['distanceM'])} m.")
    bands = road.get("forwardStripSurface") or ()
    if bands:
        lines.append("Pavement visibility by distance (m, road, sidewalk, hidden, confidence)")
        for b in bands:
            lines.append(
                number(
                    [
                        *b["forwardRangeM"],
                        b["livePavementFraction"],
                        b["liveSidewalkFraction"],
                        b["occludedFraction"],
                        b["evidenceWeight"],
                    ]
                )
            )
    lines.append("Traffic (right,forward m now > 1s | age s, confidence | blocked paths)")
    for a in state["nearbyRoadUsers"]:
        ev = a.get("evidence") or {}
        future = a.get("inOneSecondM") or ()
        lines.append(
            f"{a['kind']} {a['relation']} {number(a['rightForwardM'])} > {number(future[0] if future else None)} | {number([ev.get('observationAgeS'), ev.get('weight')])} | {','.join(a['conflictsWith']) or '-'}"
        )
    lines.append("Feasible (mph, right,forward m at 3s, brake reserve s)")
    for name, p in path.items():
        lines.append(
            f"{name} {number([p['targetMph'], *p['inThreeSecondsM'], p.get('brakeReserveAfterS')])}"
            + (" rear closing" if p.get("fasterTrafficApproachingFromBehind") else "")
        )
    return "\n".join(lines)
