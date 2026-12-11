"""D1 chooses a maneuver from reconstructed road observations and vehicle instruments."""

import copy
import io
import hashlib
import math
import base64
from pathlib import Path

from PIL import Image
from huggingface_hub import snapshot_download
import mlx.core as mx
from mlx_vlm import load

from .drive import MODEL, REVISION
from .cruise import MPS_PER_MPH, following_speed_after_step
from .sensor_harness import SensorHarness
from .brake_observation import describe_lamps
from .memory_pressure import require_headroom
from .maneuver_head import WEIGHTS, attach

from .road_scene import CODES
from .trajectory_planner import DESCRIPTIONS, SERVICE_DECEL, TrajectoryPlanner, pedal_acceleration, signal_speed_after_step
from .trajectory_tracking import STEERING_LOCK_DEG, requested_rack
from .scene_view import draw_scene
from .temporal_scene import RoadUserHistory
from .decision_interval import DecisionInterval


def queue_hold(previous, gap, speed, lead_speed):
    if gap is None or gap > 4.7 or lead_speed > 1.25:
        return False
    if gap < 3.4 and speed < 1.3 and lead_speed < 0.8:
        return True
    return previous


def open_lane_range(inputs, scene, vision, corner):
    """Extent of live pavement supporting the checked lane, in metres. Zero means inconclusive."""
    road, paths = inputs["road"], inputs["feasiblePaths"]
    turn = inputs["navigation"]["nextTurn"]
    if (set(paths) != {"yield", "proceed"} or road["location"] != "road segment"
            or road["constraint"] or road["visibleCrosswalk"] or road["occludedSides"]
            or road["plannedStopLineAheadM"] is not None or road["signalForOurApproach"] in ("red", "amber")
            or road["governingHeads"] or road.get("merging") or corner or scene["conflicts"]
            or vision["frontGapM"] is not None or vision["timeToContactS"] is not None
            or (turn and turn["distanceM"] < 40)
            or (road["stopLineAheadM"] is not None and road["stopLineAheadM"] < 45)):
        return 0
    speed = abs(inputs["vehicle"]["wheelSpeedMps"])
    x, z = paths["proceed"]["inThreeSecondsM"]
    if abs(x) > 1.5 or z < 4:
        return 0
    required = max(18, z + 2.33, speed * .5 + speed**2 / (2 * SERVICE_DECEL) + 3)
    visible = 0
    for band in road["forwardStripSurface"]:
        if (band["livePavementFraction"] < .93 or band["occludedFraction"] > .02
                or band["liveSidewalkFraction"] > .02 or band["evidenceWeight"] < .55):
            return 0
        visible = band["forwardRangeM"][1]
        if visible >= required:
            break
    if visible < required:
        return 0
    # Use every camera track here, including ones outside the short language summary.
    for actor in scene["actors"]:
        lateral, ahead = actor["at"]
        if -2 <= ahead <= visible + 3 and (
            actor["relation"] in ("ahead in lane", "in crosswalk", "crossing path")
            or actor["relation"].startswith("blocking")
            or abs(lateral) < (4 if actor["kind"] in ("pedestrian", "bicycle", "motorcycle") else 2)
        ):
            return 0
    return visible


def describe_open_lane(inputs, query, visible):
    inputs["road"]["forwardCorridor"] = dict(visiblePavementM=visible, predictedConflicts=0, stopRequired=False)
    query["maneuver"].update(
        instructions="Which action maintains progress in our travel lane? The cameras see continuous pavement "
                     "ahead. The checked path has no predicted conflict. Keep moving past traffic outside "
                     "the lane. Brake if you see someone entering the path.",
        criteria={"yield": "Stop here for an immediate obstruction in our lane.",
                  "proceed": "Continue in our open lane, accelerating smoothly from a stop."},
    )


def maneuver_command(choice, plan, vehicle, vision, nav, scene, corner):
    """Convert a feasible D1 maneuver into the next 200 ms of physical controls."""
    speed, closing, signal = vehicle["wheelSpeedMps"], vision["closingMps"], scene["signal"]
    target = plan["targetMps"]
    gear = vehicle["gear"]
    # Come to rest before shifting; continue to hold the brake during a shift.
    wanted = "R" if choice == "back_off" else "D"
    shifting = gear != wanted
    if shifting and abs(speed) > 0.055:
        wanted = gear
    path = plan["path"]
    if choice == "back_off" or shifting or (choice == "yield" and abs(speed) < 0.1):
        steer = 0.0
    else:
        steer = requested_rack(path, speed, apex_ahead=plan.get("turnApexAheadM")) / STEERING_LOCK_DEG
    uphill = -9.81 * math.sin(math.radians(vehicle["pitchDeg"])) * (-1 if wanted == "R" else 1)
    acceleration = pedal_acceleration(abs(speed), abs(target))
    if choice == "track_lane":
        acceleration = plan["firstAccelerationMps2"]
    if choice == "yield":
        ttc = vision["timeToContactS"]
        imminent = (ttc is not None and 0 <= ttc < 1.25) or any(
            p["conflict"] and p["conflict"]["timeS"] <= 1 for p in scene["plans"] if p["name"] == "proceed"
        )
        acceleration = -8.5 if imminent else -SERVICE_DECEL
        # For distant predicted vehicle conflicts, start braking now,
        # with margin for a stronger stop after the next camera exposure.
        primary = scene["plans"][1]
        conflict = primary["conflict"]
        if (not imminent and conflict and conflict["timeS"] >= 1.5 and not corner
                and not signal["continueOnAmber"] and scene["stopPositionM"] is None
                and (ttc is None or ttc > 3.) and speed > 3.5):
            car = next(a for a in scene["actors"] if a["id"] == conflict["actor"])
            if car["kind"] in ("car", "truck", "bus") and not car.get("cycleAmbiguous"):
                travel = next((z for t, _, z in primary["timed"] if t >= conflict["timeS"]), 0)
                available = travel - .4 * speed - 2.7
                if available > 0 and speed**2 / (2*available) < 4.5:
                    acceleration = -max(1.55, min(SERVICE_DECEL, speed**2 / (2*available)))
    line = plan.get("stopBeforeM", scene["stopPositionM"])
    # A fluctuating distant range can otherwise turn a throttle command
    # into full service braking on a single exposure. Ease into braking
    # only when the available distance still covers a stationary lead
    # after the next sample. Keep stop lines and the independent
    # confirmed-lead reserve below as hard acceleration bounds.
    gap = vision["frontGapM"]
    if (choice in ("proceed", "follow", "slow_for_traffic") and target > 1.25 and speed > 2
            and target < speed and not corner and not plan.get("brakeReserveAfterS")
            and gap is not None and line is None and speed < nav["curveSpeedMph"] * MPS_PER_MPH
            and gap > 2.7 + .65 * speed + speed**2 / (2*4.5)):
        onset = min(-.85, vehicle["longitudinalAccelMps2"] - 1.1)
        acceleration = max(acceleration, onset)
    if wanted == "D" and speed > 0 and line is not None:
        # Tracking a falling speed target with proportional feedback leaves
        # a speed error throughout braking. Apply the deceleration needed to
        # preserve the stop-line envelope during this actual pedal interval.
        next_speed = signal_speed_after_step(line, speed, 0.2)
        acceleration = min(acceleration, (next_speed - speed) / 0.2)
    if wanted == "D" and speed > .5 and closing is not None and closing > .5:
        gap = vision["frontGapM"]
        main = vision["mainLead"]
        wide = vision["wideLead"]
        confirmed = (main and wide and abs(main["gapM"]-gap)<1 and abs(wide["gapM"]-gap)<1)
        if confirmed and not choice.startswith("change_"):
            reserve = following_speed_after_step(speed, gap, max(0., speed-closing), .2)
            acceleration = min(acceleration, max(-8.5, (reserve-speed)/.2))
    if plan.get("observedQueueDeparture") is not None:
        # Retain stopping room even if the photographed leader immediately stops.
        vbound = following_speed_after_step(max(0., speed), gap, 0., .2)
        acceleration = min(acceleration, (vbound - max(0., speed)) / .2)
    force = acceleration + uphill + 0.92 + 0.0024 * speed**2
    throttle = (
        min(0.95, max(0.0, force / (0.92 + 4.8 * max(0.18, 1 - abs(speed) / 54))))
        if abs(target) > 0.10
        else 0.0
    )
    brake = min(1.0, max(0.0, -force / 8.5)) if abs(target) > 0.10 or abs(speed) > 0.15 else 0.92
    if shifting:
        throttle, brake = 0.0, 0.92
    command = dict(steer=round(steer, 4), throttle=round(throttle, 4), brake=round(brake, 4))
    if plan["indicator"] != "off":
        command["indicator"] = plan["indicator"]
    if wanted != gear:
        command["gear"] = wanted
    return command


class SensorPolicy:
    decision_input_schema = "road-and-brake-lamps"

    def __init__(self, itinerary, *, harness=None, checkpoint=None, decision_input_schema="road-and-brake-lamps"):
        if decision_input_schema not in ("road", "road-and-brake-lamps", "road-lane-horizon", "road-taper-return", "road-corner-envelope"):
            raise ValueError("Unknown D1 decision input schema")
        self.decision_input_schema = decision_input_schema
        self.describe_passing_lanes = decision_input_schema in ("road-lane-horizon","road-corner-envelope")
        require_headroom()
        # MLX otherwise sizes its reusable Metal pool against the whole device.
        mx.set_memory_limit(4 * 1024**3)
        mx.set_cache_limit(128 * 1024**2)
        self.harness = harness if harness is not None else SensorHarness(itinerary)
        self.queue_hold = False
        self.planner = TrajectoryPlanner()
        self.planner.protect_unresolved_corner = decision_input_schema == "road-corner-envelope"
        self.planner.observe_taper_returns = decision_input_schema == "road-taper-return"
        self.road_users = RoadUserHistory()
        self.intent = DecisionInterval()
        self.clear_since = None
        self.recent_context = []
        self.initial_alternative = None
        adapter = checkpoint is not None and (Path(checkpoint) / WEIGHTS).is_file()
        path = str(checkpoint) if checkpoint is not None and not adapter else snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
        )
        self.model = load(path)[0]
        self.queue_departure = None
        self.following_calibration = None
        self.learned_preview = None
        if adapter:
            from .queue_departure import FILE as QUEUE_FILE, QueueDeparture
            if (Path(checkpoint) / QUEUE_FILE).is_file():
                self.queue_departure = QueueDeparture(Path(checkpoint) / QUEUE_FILE)
            from .inertial_calibration import WEIGHTS as IMU_WEIGHTS, CalibratedGyro
            imu = Path(checkpoint) / IMU_WEIGHTS
            if imu.is_file():
                self.harness.inertial_calibration = CalibratedGyro(imu)
            from .learned_preview import FILE as PREVIEW_FILE, PreviewForest
            learned = Path(checkpoint) / PREVIEW_FILE
            if learned.is_file():
                self.learned_preview = PreviewForest(learned)
        if adapter:
            from .visible_lead_forecast import FILE, LeadClearance
            info = Path(checkpoint) / FILE
            if info.is_file():
                self.following_calibration = LeadClearance(info)
            attach(self.model, Path(checkpoint))
            # Only new checkpoints trained with this schema receive its extra context.
            lanes = self.model.engine.adapter.lanes
            self.planner.bound_recovery_lane = self.model.engine.adapter.recovery is not None
            self.describe_passing_lanes |= bool(lanes is not None and "horizonInput" in lanes.model)
            self.planner.compare_visible_lanes = lanes is not None and "entryVetoOnly" not in lanes.model and "nativeMenuOnly" not in lanes.model
            self.planner.compare_route_return = self.planner.compare_visible_lanes and getattr(lanes, "route_returns", False)

    def restore(self, state):
        self.planner.restore(state)
        self.road_users.restore(state.get("roadUserHistory", {}))
        self.intent.active = state.get("activeIntent", {})
        self.clear_since = state.get("clearSince")
        self.recent_context = state.get("recentContext", [])
        if getattr(self, "queue_departure", None):
            self.queue_departure.restore(state.get("queueCameraHistory", []))
        if getattr(self.harness, "inertial_calibration", None) and "appliedRackRequest" in state:
            self.harness.applied_rack_request = state["appliedRackRequest"]

    def decide(self, jpeg, samples):
        packet = self.harness.observe(jpeg, samples)
        if getattr(self, "queue_departure", None):
            probability = self.queue_departure.update(self.harness.time, packet["vehicle"], packet["vision"])
            if probability is not None:
                packet["vision"]["observedQueueDeparture"] = probability
        out = self._decide_packet(jpeg, packet)
        if getattr(self.harness, "inertial_calibration", None) is not None:
            self.harness.applied_rack_request = 450.0 * out[0]["steer"]
            out[3]["plannerState"]["appliedRackRequest"] = self.harness.applied_rack_request
        if getattr(self, "queue_departure", None):
            out[3]["plannerState"]["queueCameraHistory"] = self.queue_departure.state()
        return out

    def _decide_packet(self, jpeg, packet, original=None):
        vehicle, vision, nav = packet["vehicle"], packet["vision"], packet["routeEstimate"]
        speed = vehicle["wheelSpeedMps"]
        closing = vision["closingMps"]
        calibrated = getattr(self, "following_calibration", None)
        baseline = None
        if (original is None and calibrated is not None and vision.get("rangeObserved") and
                not vision.get("provisionalRange") and not vision.get("rearBrakeFaces") and
                not vision.get("trackedRearPanel") and not packet["surround"]["cornerHazard"] and
                closing is not None and vision["frontGapM"] is not None and 6 < vision["frontGapM"] < 65 and
                1.5 < speed < 22 and abs(vehicle["yawRateDegS"]) < 5):
            baseline = copy.deepcopy((self.planner,self.road_users,self.queue_hold))
        self.queue_hold = queue_hold(
            self.queue_hold,
            vision["frontGapM"],
            max(0.0, speed),
            max(0.0, speed - closing) if closing is not None else 0.0,
        )
        grid, crossing, edges = self.harness.ground, self.harness.crossing, self.harness.edges
        scene = self.planner.plan(
            packet,
            self.harness.route,
            grid,
            crossing,
            edges,
            self.harness.time,
            self.queue_hold,
            self.harness.vectors,
        )
        allowed = {p["name"]: p for p in scene["plans"] if p["allowed"]}
        if original is not None:
            # A second sweep may only add one physically distinct following option.
            # Preserve every original free choice and all mandatory stops.
            option = allowed.get("follow")
            if (not option or set(allowed) != set(original) | {"follow"} or
                    any(allowed[k]["targetMps"] != p["targetMps"] or allowed[k]["timed"] != p["timed"] for k,p in original.items()) or
                    option["timed"][-1][2] - allowed["proceed"]["timed"][-1][2] < .25):
                return None
        criteria = {k: DESCRIPTIONS[k] for k in allowed}
        # All local tracks remain in the visual scene and collision checks.
        # Bound the language context while preserving forward and crossing risks.
        conflicts = {c["actor"] for c in scene["conflicts"]}

        def relevance(actor):
            x, z = actor["at"]
            priority = actor["id"] in conflicts or actor["relation"] in (
                "ahead in lane",
                "in crosswalk",
                "crossing path",
            )
            return (not priority, abs(x) + abs(z))

        now = self.harness.time
        urgent = {a["id"] for a in scene["actors"] if a["relation"].startswith("blocking")
                  or (a["relation"] in ("in crosswalk", "crossing path") and -2 < a["at"][1] < 18)}
        corner = packet["surround"]["cornerHazard"]
        if corner:
            urgent.add(corner["id"])
        # The guard above uses current sensor geometry, including a sudden intrusion.
        # Perception memory feeds the deliberative policy and the reconstructed display.
        self.road_users.update(scene["actors"], self.harness.route.inertial_pose(), now, urgent)
        described = sorted(scene["actors"], key=relevance)[:6]

        signal = scene["signal"]
        inputs = {
            "task": "Drive the indicated lane toward Nike. Read the front camera and the ego-forward "
            "reconstruction. Each candidate is a checked path for the next control interval.",
            "vehicle": vehicle,
            "navigation": {k: nav[k] for k in ("street", "limitMph", "nextTurn")},
            "road": {
                "location": scene["location"],
                "signalForOurApproach": signal["aspect"],
                "signalEvidence": signal["source"],
                "observedAspect": signal["observed"],
                "signalObservationAgeS": (round(now-self.harness.signals.seen_at, 2)
                                          if math.isfinite(self.harness.signals.seen_at) else None),
                "governingHeads": [
                    {"rightForwardM": h["at"], "views": list(h["boxes"]), "aspect": h["aspect"]}
                    for h in signal["heads"]
                    if h.get("onApproach")
                ],
                "stopLineAheadM": signal.get("stopLineM", signal["mappedLineM"]),
                "clearingIntersection": signal["clearingIntersection"],
                "continueOnAmber": signal["continueOnAmber"],
                "visibleCrosswalk": bool(scene["crosswalk"]),
                "forwardStripSurface": scene["map"]["cameraSurfaceBands"],
                "plannedStopLineAheadM": scene["stopPositionM"],
                "constraint": scene["rule"],
                "occludedSides": list(scene["occludedSides"]),
            },
            "nearbyRoadUsers": [
                {
                    "trackId": a["id"],
                    **({"rearLampObservation": a["rearLampObservation"]} if self.decision_input_schema == "road-and-brake-lamps" and "rearLampObservation" in a else {}),
                    "kind": "rider (bicycle or motorcycle)" if a.get("cycleAmbiguous") else a["kind"],
                    "relation": a["relation"],
                    "rightForwardM": a["at"],
                    "conflictsWith": next(
                        (c["maneuvers"] for c in scene["conflicts"] if c["actor"] == a["id"]), []
                    ),
                    "inOneSecondM": a["forecast"][:1],
                    "bodyCenterM": a["footprint"]["center"],
                    "bodyAxisDegMod180": a["footprint"]["axisDeg"],
                    "views": a["views"],
                    "evidence": a.get("trackEvidence"),
                }
                for a in described
            ],
            "feasiblePaths": {
                name: {
                    "targetMph": round(p["targetMps"] / MPS_PER_MPH, 1),
                    "inThreeSecondsM": p["timed"][-1][1:],
                    "fasterTrafficApproachingFromBehind": bool(p["approachingFromRear"]),
                }
                for name, p in allowed.items()
            },
        }
        if allowed.get("follow", {}).get("observedQueueDeparture") is not None:
            inputs["feasiblePaths"]["follow"]["observedQueueDeparture"] = allowed["follow"]["observedQueueDeparture"]
        if original is not None:
            inputs["feasiblePaths"]["follow"]["cameraVerifiedLeadMotion"] = True
        if (baseline is not None and "proceed" in allowed and "follow" not in allowed and
                not (scene["crosswalk"] or scene["junction"] or scene["rule"] or scene["stopPositionM"] is not None or
                     scene["occludedSides"] or self.planner.change_from is not None) and
                not any(a["kind"] in ("pedestrian","bicycle","motorcycle") and
                    (a["relation"] in ("crossing path","in crosswalk") or a["id"] in conflicts) for a in described)):
            from .visible_lead_forecast import features as lead_features
            sensed = {**inputs, "temporal": {"frontGapM": vision["frontGapM"], "closingMps": closing,
                       "recent": [dict(secondsAgo=round(now-t,2),**v) for t,v in self.recent_context]}}
            estimate = calibrated.forecast(lead_features(sensed))
            if estimate:
                after = self.planner,self.road_users,self.queue_hold
                self.planner,self.road_users,self.queue_hold = baseline
                option = self._decide_packet(jpeg,{**packet,"vision":{**vision,"candidateLeadClearance":estimate}},original=allowed)
                if option is not None:
                    return option
                self.planner,self.road_users,self.queue_hold = after
        # D1 accepts a single image with all camera tiles and an orthographic
        # reconstruction. The reconstruction contains no operator pixels.
        with Image.open(io.BytesIO(jpeg)) as sheet:
            media = Image.new("RGB", (864, 360), (20, 27, 33))
            media.paste(sheet.convert("RGB").resize((624, 264), Image.Resampling.BILINEAR), (0, 48))
        texture = self.harness.surface.texture
        view = Image.fromarray(draw_scene(grid, scene, texture=texture))
        media.paste(view.resize((240, 360), Image.Resampling.BILINEAR), (624, 0))
        if signal["continueOnAmber"]:
            signal_instruction = (
                "Green just changed to amber inside the measured braking distance. "
                "Continue through on a feasible path when it is clear of road users."
            )
        elif signal["clearingIntersection"]:
            signal_instruction = (
                "Your front bumper entered with a permissive signal. Continue clearing the junction on a feasible "
                "path. The next stop line is a separate approach. Yield to a road user in your path."
            )
        elif signal["mappedLineM"] is not None and (signal["associated"] or signal["mappedLineM"] <= 18):
            signal_instruction = (
                "Use the matched approach light. On green, depart when the path is clear. "
                "For red, amber or unknown, use the offered braking speed toward the line and hold there."
            )
        else:
            signal_instruction = "Continue toward the next junction when your path is clear."
        query = {
            "maneuver": {
                "type": "choice",
                "instructions": signal_instruction
                + " Select the available path that safely advances the route. "
                "Keep lane and pace for traffic alongside or approaching from behind. "
                "A conflict listed for a different maneuver does not block your selected path. "
                "A painted crosswalk can be empty. Yield for a person or vehicle entering your swept path. "
                "Follow a moving lead at the offered gap. Creep for limited visibility or pass a slow queue "
                "when a verified lane change is offered.",
                "criteria": criteria,
            }
        }
        if "brakeReserveAfterS" in allowed.get("slow_for_traffic", {}):
            candidate = inputs["feasiblePaths"]["slow_for_traffic"]
            candidate["brakeReserveAfterS"] = allowed["slow_for_traffic"]["brakeReserveAfterS"]
            criteria["slow_for_traffic"] = (
                f"Continue at up to {candidate['targetMph']} mph. The checked path ends at rest before the conflict."
            )
            query["maneuver"]["instructions"] += (
                " The cruising trajectory conflicts farther ahead. Use slow_for_traffic to make progress "
                "on the checked shorter path. Creep only for obscured road and yield for an immediate threat."
            )
        meeting = allowed.get("slow_for_traffic", {}).get("oncomingSideMarginM")
        forward = next((p for p in scene["plans"] if p["name"] == "proceed"), None)
        if (set(allowed) == {"yield", "creep"} and forward and scene["stopPositionM"] is None
                and scene["crosswalk"] is None and forward["reason"] in ("front corner occupied", "path occupied")):
            conflict = forward["conflict"] or {}
            corner = packet["surround"]["cornerHazard"] or {}
            actor = next((a for a in scene["actors"] if a["id"] == conflict.get("actor", corner.get("id"))), None)
            if (actor and actor["kind"] in ("car", "truck", "bus") and actor["ageS"] <= 0.21
                    and actor["relation"] in ("alongside left", "alongside right", "blocking front left", "blocking front right")
                    and not corner.get("crossing")):
                reach = allowed["creep"]["timed"][-1][2]
                inputs["road"]["constraint"] = f"The {actor['kind']} restricts the faster path."
                criteria["creep"] = f"Advance {reach:.1f} m in the next three seconds beside this vehicle at walking speed."
                query["maneuver"]["instructions"] += (
                    " The faster path conflicts with nearby traffic. Assess the slower candidate on its own "
                    "predicted arrival times. Hold if someone is entering that short passage."
                )
        if allowed.get("proceed", {}).get("checkedTurnPastQueue"):
            inputs["feasiblePaths"]["proceed"]["checkedTurnPastQueue"] = True
            criteria["proceed"] = "Continue the turn at walking speed along the open lane."
            criteria["yield"] = "Brake for traffic entering the turn."
            query["maneuver"]["instructions"] = signal_instruction + (
                " You are partway through the turn. The queue in the windshield is outside the "
                "curved path. Choose whether to continue the turn or stop for a new conflict."
            )
        if "back_off" in allowed:
            retreat = allowed["back_off"]
            inputs["feasiblePaths"]["back_off"]["visibleReverseDistanceM"] = abs(retreat["timed"][-1][2])
            inputs["road"]["frontBlockedSeconds"] = scene["blockedForS"]
            query["maneuver"]["instructions"] += (
                " Your rear cameras show room for the offered short reverse maneuver. Decide whether backing "
                "away gives the vehicle across your front enough room to move. Stop if the rear becomes occupied."
            )
        if meeting is not None:
            inputs["feasiblePaths"]["slow_for_traffic"]["extraSideMarginM"] = meeting
            inputs["road"]["constraint"] = "Oncoming vehicle beside the left front corner"
            query["maneuver"]["instructions"] += (
                " Two cameras located the approaching vehicle. The slow_for_traffic path stays in your lane "
                "with extra room beside it at the offered speed. Yield if another road user enters your path."
            )
        for name, plan in allowed.items():
            opening = (name in ("ease_left", "ease_right") and corner
                       and ("right" if name == "ease_left" else "left") == corner["side"]
                       and corner["id"] in plan["verifiedFlanks"])
            if ((scene["checkedPassageS"] < 10 and not opening) or name not in ("creep", "ease_left", "ease_right")
                    or not plan["verifiedFlanks"]):
                continue
            alongside = [
                {"kind": a["kind"], "side": "right" if a["at"][0] > 0 else "left"}
                for a in scene["actors"] if a["id"] in plan["verifiedFlanks"]
            ]
            reach = plan["timed"][-1][2]
            path = [x for x, z in plan["path"] if 0 <= z <= max(4, reach)]
            motion = "straight" if max(map(abs, path)) < 0.1 else (
                "slightly right" if path[-1] > 0 else "slightly left"
            )
            inputs["feasiblePaths"][name]["checkedPassage"] = {
                "stationaryTrafficBesidePath": alongside, "travel": motion, "distanceM": reach,
                "repeatedlyObservedS": scene["checkedPassageS"],
            }
            criteria[name] = (
                f"Drive {motion} at walking speed. The next {reach:.1f} m fit beside the stopped vehicle "
                "on camera-visible pavement."
            )
            criteria["yield"] = "Hold if a person, a vehicle, or a stop line blocks the passage itself."
        if any("checkedPassage" in p for p in inputs["feasiblePaths"].values()):
            query["maneuver"]["instructions"] += (
                " Decide whether the measured passage beside stationary traffic is clear to drive. "
                "A vehicle beside the passage restricts steering toward it. Each checked passage fits the "
                "car body and leaves stopping room at the stated speed."
            )
        if (corner and len(allowed) == 2 and not corner["crossing"]
                and corner["kind"] in ("car", "truck", "bus") and scene["stopPositionM"] is None):
            away = "left" if corner["side"] == "right" else "right"
            name = "ease_" + away
            if name in allowed and allowed[name]["timed"][-1][2] > 1:
                inputs["road"]["constraint"] = f"Vehicle close on the {corner['side']}. Leave space on that side."
                query["maneuver"]["instructions"] = (
                    "Assess the offered walking-speed path away from the adjacent vehicle. "
                    "Continue when the swept path is clear. Stop for anyone entering it."
                )
                criteria[name] = f"Open the gap by moving slightly {away} within our lane."
                criteria["yield"] = "Hold for a hazard inside the offered path."
        if "abort_change" in allowed:
            continuation = next(
                p for p in scene["plans"]
                if p["name"] in ("proceed", "approach_stop", "approach_crosswalk", "approach_junction")
            )
            if not continuation["allowed"]:
                recovery = allowed["abort_change"]
                side = recovery["indicator"]
                inputs["road"]["merge"] = {
                    "intendedLaneBlockedBy": continuation["reason"],
                    "originalLane": side,
                    "clearReturnDistanceM": recovery["timed"][-1][2],
                }
                criteria["abort_change"] = (
                    f"Drive forward at {recovery['targetMps'] / MPS_PER_MPH:.1f} mph, "
                    f"steering {side} to center the car in its original lane."
                )
                criteria["yield"] = "Remain stopped if traffic occupies the return path."
                query["maneuver"]["instructions"] += (
                    " The attempted lane change is blocked. Your original lane has a checked return path. "
                    "Decide whether to resume forward travel in that lane or wait for a conflict on the return path."
                )
        walls = {
            side: round(v["stereoWall"]["faceM"] - 0.99, 2)
            for side, v in scene["occludedSides"].items() if "stereoWall" in v
        }
        if walls:
            inputs["road"]["wallClearanceFromBodyM"] = walls
            query["maneuver"]["instructions"] += (
                " Overlapping cameras measured the side wall beyond the lane edge. Follow a clear offered path "
                "inside the stripe while checking traffic ahead."
            )
        margins = {side: round(v["observedMargin"]["bodySideLimitM"] - .99, 2)
                   for side, v in scene["occludedSides"].items() if "observedMargin" in v}
        if margins:
            inputs["road"]["verifiedSideMarginFromBodyM"] = margins
            query["maneuver"]["instructions"] += (
                " Cameras verified room beside the car inside the painted edge. Choose a checked "
                "in-lane path if the way ahead is clear."
            )
        if "clear_rear" in allowed:
            query["maneuver"]["instructions"] += (
                " The vehicle beside your rear bumper is stationary. The clear_rear path stays straight "
                "and increases separation from it. Use that path to open space when the road ahead is clear."
            )
        if "approach_stop" in allowed and not signal["clearingIntersection"]:
            remaining = round(max(0.0, scene["stopPositionM"] - 3.0), 1)
            if not scene["rule"] or scene["rule"].startswith(("stop at ", "approach mapped stop line")):
                inputs["road"]["constraint"] = f"Stopping position is {remaining} m ahead"
            criteria["yield"] = "Brake at the current position for a traffic conflict immediately ahead."
            criteria["approach_stop"] = f"Close the remaining {remaining} m to the stop line, then wait behind it."
            query["maneuver"]["instructions"] = (
                "Choose where to stop. The planned stopping position is ahead at the bar. If the approach "
                "is open, advance toward that position. Stop here immediately if a road user blocks the approach."
            )
        if "approach_crosswalk" in allowed:
            remaining = max(0.0, scene["stopPositionM"] - 3.0)
            criteria["approach_crosswalk"] = f"Approach the occupied crossing and stop {remaining:.1f} m ahead."
            query["maneuver"]["instructions"] += (
                " Wait behind the crossing for a road user with priority. If its stopping position is still ahead "
                "and your approach is clear, close the distance at the offered braking speed."
            )
        if "approach_junction" in allowed:
            remaining = max(0.0, scene["stopPositionM"] - 3.0)
            if scene.get("yieldForLeftTurn"):
                criteria["approach_junction"] = f"Drive the clear {remaining:.1f} m up to the waiting position."
                criteria["yield"] = "Brake at the current position if the approach itself is blocked or the wait point is reached."
                query["maneuver"]["instructions"] = (
                    "Choose where to wait for oncoming traffic. The offered approach ends before the turn. "
                    "When the waiting position is still ahead and the approach is clear, advance to it. "
                    "Enter the turn only after the opposing lanes clear."
                )
            else:
                criteria["approach_junction"] = f"Advance to the near curb {remaining:.1f} m ahead and wait outside."
                query["maneuver"]["instructions"] += (
                    " A stopped vehicle occupies your path through the intersection. Keep the junction clear "
                    "until there is space for your whole vehicle beyond it."
                )
        for name, plan in allowed.items():
            if "laneTraffic" in plan:
                inputs["feasiblePaths"][name]["observedTraffic"] = plan["laneTraffic"]
                criteria[name] = ("Change into the checked " + plan["indicator"]
                                  + " lane if its visible traffic will make better progress. "
                                  "A lane with no tracked vehicle may still contain unseen traffic.")
            if plan.get("returnToRouteLane"):
                inputs["feasiblePaths"][name]["returnToRouteLane"] = True
                criteria[name] = "Return to the continuing route lane through the checked gap, if its traffic makes that worthwhile."
            if "slowerLeadM" in plan:
                side = plan["indicator"]
                inputs["feasiblePaths"][name]["overtake"] = dict(
                    slowerLeadM=plan["slowerLeadM"], continuingLane=side)
                criteria[name] = f"Enter the clearer continuing lane on the {side} before catching the slower queue."
                query["maneuver"]["instructions"] += (
                    " There is a slower vehicle in your lane. Consider an offered overtake while the adjacent "
                    "lane has more room. Defer if another road user conflicts with the maneuver."
                )
        if self.planner.bound_recovery_lane:
            from .merge_recovery import describe as recovery_context
            recovery_context(inputs,query,allowed,self.planner.change_from,self.planner.lane_side)
        if getattr(self, "describe_passing_lanes", False):
            from .passing_horizon import describe
            describe(inputs, query, allowed, self.harness.route)
        if "laneEndAheadM" in scene:
            side = "left" if self.planner.lane_side > 0 else "right"
            merge = "change_" + side
            inputs["road"]["merging"] = {
                "laneEndsInM": scene["laneEndAheadM"], "continuingLane": side,
                "gapCheckedClear": merge in allowed,
            }
            if merge in allowed:
                # The faster three-second path can lead directly into a stopped
                # merge queue. Give D1 the downstream outcome of each candidate.
                line = signal["mappedLineM"]
                before_light = line is not None and 0 < line < scene["laneEndAheadM"] < line + 65
                destination = "before the upcoming signal" if before_light else "before the lane ends"
                for name, candidate in inputs["feasiblePaths"].items():
                    candidate["routeLane"] = "continues to destination" if name == merge else "ends ahead"
                criteria[merge] = f"Merge {side} through the verified opening now, into the continuing travel lane."
                if "proceed" in allowed:
                    criteria["proceed"] = "Stay in the ending lane and defer the required merge to a later gap."
                query["maneuver"]["instructions"] = (
                    f"Navigation requires the {side} lane {destination}. Which path puts you in position for "
                    "the route ahead? The adjacent gap and swept path have just been checked. Use an open gap "
                    "for the required merge. Defer if a road user or traffic control conflicts with entry."
                )
            else:
                query["maneuver"]["instructions"] += (
                    f" Your lane tapers out ahead. Merge {side} when the checked gap is open. "
                    "If the gap is occupied, stay on the approach and wait before the road narrows."
                )
        # Three consecutive camera exposures before asserting clearance. Withdraw
        # immediately on conflicting evidence. D1 still chooses between both paths.
        visible = open_lane_range(inputs, scene, vision, corner)
        if not visible:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = now
        elif now - self.clear_since >= .4 - 1e-6:
            describe_open_lane(inputs, query, visible)
        if self.decision_input_schema == "road-and-brake-lamps":
            describe_lamps(inputs, query)
        forced, context, trigger = self.intent.event(now, inputs, urgent, vision["frontGapM"], vision["timeToContactS"])
        previous = self.intent.active
        inputs["temporal"] = dict(previousManeuver=previous.get("choice"),
                                  intentAgeS=round(now-previous["start"], 2) if previous else None,
                                  trigger=trigger, frontGapM=vision["frontGapM"], closingMps=closing,
                                  timeToContactS=vision["timeToContactS"],
                                  recent=[dict(secondsAgo=round(now-t, 2), **v) for t, v in self.recent_context])
        observer = getattr(self, "observe_planning_input", None)
        if observer is not None:
            observer(inputs, query, scene, packet, grid, self.planner.change_from is not None or bool(self.planner.tight_flank), media)
        preview_model = getattr(self, "learned_preview", None)
        if preview_model is not None:
            from .learned_preview import checked
            fitted = checked(preview_model, inputs, scene, packet, grid, self.planner.change_from is not None or bool(self.planner.tight_flank))
            if fitted is not None:
                name = fitted["name"]
                allowed[name] = fitted
                scene["plans"].append(fitted)
                from .learned_preview import describe
                describe(inputs, query, fitted)
                forced, context, trigger = self.intent.event(now, inputs, urgent, vision["frontGapM"], vision["timeToContactS"])
                inputs["temporal"]["trigger"] = trigger
        answers, preference, scores = {}, None, {}
        if forced:
            choice = "yield"
        elif trigger:
            answers = self.model.system_one(inputs, query, media=[media])["answers"]
            preference = answers["maneuver"]["choice"]
            choice, scores = self.planner.rank(allowed, answers, scene)
        else:
            choice = previous["choice"]
        intervention = self.initial_alternative is not None
        if intervention:
            if not preference or self.initial_alternative not in allowed:
                raise ValueError("A paired intervention needs a feasible choice at the first model event")
            choice, self.initial_alternative = self.initial_alternative, None
        interval = self.intent.commit(now, choice, trigger, context, forced, inputs)
        if intervention:
            self.intent.active["intervention"] = True
        if self.intent.active.get("intervention"):
            interval["authority"] = "experiment"
        if not self.recent_context or now - self.recent_context[-1][0] >= 0.6 - 1e-6:
            snapshot = dict(speedMph=vehicle["speedMph"], maneuver=choice, signal=signal["aspect"],
                            gapM=vision["frontGapM"], nearConflict=bool(urgent))
            self.recent_context = (self.recent_context + [(now, snapshot)])[-3:]
        plan = allowed[choice]
        self.planner.accept(choice, self.harness.time, nav["stationM"])
        target = plan["targetMps"]
        command = maneuver_command(choice, plan, vehicle, vision, nav, scene, corner)
        label = choice.replace("_", " ").title()
        summary = scene["rule"] or ("Follow " + nav["street"])
        png = io.BytesIO()
        Image.fromarray(draw_scene(grid, scene, choice, texture=texture)).save(png, format="PNG")
        camera_ground = io.BytesIO()
        Image.fromarray(texture).save(camera_ground, format="PNG")
        scene["groundTexturePng"] = base64.b64encode(camera_ground.getvalue()).decode("ascii")
        scene["surfaceRows"] = ["".join(CODES[v] for v in row) for row in grid]
        scene["selected"] = choice
        scene["modelPreference"] = preference
        scene["decisionSource"] = ("paired intervention" if interval["authority"] == "experiment" else
                                   "single feasible safety hold" if forced else
                                   "model maneuver" if preference else "continued model maneuver")
        scene["trajectoryScores"] = scores
        scene["gridSpec"] = {
            "cellM": 0.30,
            "topLeftCellCenter": [-14.25, 33.45],
            "columnAxis": "right",
            "rowAxis": "backward",
            "classes": dict(
                zip(
                    CODES,
                    ("unknown", "road", "sidewalk", "occluded", "white paint", "yellow paint", "crosswalk"),
                )
            ),
        }
        scene["forecastSeconds"] = [1, 2, 3]
        detail = dict(
            modelInput=inputs,
            modelQuery=query if interval["modelCalled"] else {},
            modelViewSHA256=hashlib.sha256(media.tobytes()).hexdigest(),
            answers=answers,
            observation=packet,
            roadScene=scene,
            decisionInterval=interval,
            plannerState={**self.planner.state(), "roadUserHistory": self.road_users.tracks.copy(),
                          "activeIntent": self.intent.active, "recentContext": self.recent_context,
                          "clearSince": self.clear_since},
            guard=scene["rule"] if len(allowed) == 1 else None,
            targetMph=target / MPS_PER_MPH,
        )
        self.scene_png = png.getvalue()
        return command, label, summary, detail
