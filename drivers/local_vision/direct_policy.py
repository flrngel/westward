"""D1 chooses a maneuver from reconstructed road observations and vehicle instruments."""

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


def maneuver_query(signal, criteria):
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
    return query, signal_instruction


def track_control(choice, plan, packet, scene):
    """Apply one D1 choice using exactly the current onboard observation and its checked plan."""
    vehicle, vision, nav = packet["vehicle"], packet["vision"], packet["routeEstimate"]
    corner = packet["surround"]["cornerHazard"]
    speed = vehicle["wheelSpeedMps"]
    closing = vision["closingMps"]
    signal = scene["signal"]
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
    acceleration = pedal_acceleration(abs(speed), abs(target), reserve_gain=plan.get("reserveGain"))
    if choice == "proceed" and "queuePreviewMps2" in plan and not shifting:
        acceleration = plan["queuePreviewMps2"]
    elif choice in ("proceed", "approach_stop") and "queueTracking" in plan and not shifting:
        acceleration += plan["queueTracking"]["additionalMps2"]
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
        if not imminent and "yieldProfile" in plan:
            acceleration=max(acceleration,-plan["yieldProfile"]["initialDecelMps2"])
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
    if "receivingLimitMps" in plan:
        acceleration = min(acceleration,(plan["receivingLimitMps"]-speed)/.2)
    if "paceEvidence" in plan:
        acceleration = min(acceleration, (plan["paceEvidence"]["ceilingMps"] - speed) / .2)
    if "corridorEvidence" in plan:
        bound=plan["corridorEvidence"]["stationaryMaximumMps"]
        acceleration=min(acceleration,(bound-speed)/.2)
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
            lead = max(0., speed-closing)
            if choice == "proceed" and "arcLead" in plan:
                gap, lead = plan["arcLead"]["staticArcGapM"], 0.
            reserve = following_speed_after_step(speed, gap, lead, .2)
            acceleration = min(acceleration, max(-8.5, (reserve-speed)/.2))
    if choice == "proceed" and "arcLead" in plan:
        acceleration = min(acceleration, -.85, (plan["arcLead"]["ceilingMps"] - speed) / .2)
    if wanted == "D" and speed > 0 and scene.get("inboundReserve"):
        acceleration = min(acceleration, -scene["inboundReserve"]["decelMps2"])
    if wanted == "D" and speed > 0 and scene.get("passingReserve"):
        acceleration = min(acceleration, -scene["passingReserve"]["decelMps2"])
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
    def __init__(self, itinerary, *, harness=None, checkpoint=None, passing_lane_horizon=False, checked_upstream_return=False, registered_rear_divider=False):
        self.passing_lane_horizon = passing_lane_horizon
        require_headroom()
        # MLX otherwise sizes its reusable Metal pool against the whole device.
        mx.set_memory_limit(4 * 1024**3)
        mx.set_cache_limit(128 * 1024**2)
        self.harness = harness if harness is not None else SensorHarness(itinerary)
        self.queue_hold = False
        self.planner = TrajectoryPlanner()
        self.planner.checked_upstream_return = checked_upstream_return
        self.planner.registered_rear_divider = registered_rear_divider
        self.road_users = RoadUserHistory()
        self.intent = DecisionInterval()
        self.clear_since = None
        self.recent_context = []
        self.initial_alternative = None
        self.bend_geometry = None
        self.queue_model = None
        self.corridor_model = None
        self.optical_departure = None
        self.departure_history = []
        self.arc_lead = None
        self.brake_onset = None
        self.pacing_residual = None
        self.yield_profile = None
        self.pace_model = None
        self.release_model = None
        self.queue_tracking = None
        self.receiver_cut = None
        self.receiver_history = []
        adapter = checkpoint is not None and (Path(checkpoint) / WEIGHTS).is_file()
        path = str(checkpoint) if checkpoint is not None and not adapter else snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=["*.safetensors", "*.json", "*.jinja"],
        )
        self.model = load(path)[0]
        if adapter:
            attach(self.model, Path(checkpoint))
            from . import bend_geometry, queue_consensus, corridor_motion, approaching_arc, rolling_pace, receiver_evidence, rolling_release
            from .through_interval import load as load_interval
            self.intent.extension = load_interval(Path(checkpoint))
            from . import arc_lead
            self.arc_lead = arc_lead.load(Path(checkpoint)/arc_lead.FILE, Path(checkpoint)/WEIGHTS)
            self.receiver_cut = receiver_evidence.load(Path(checkpoint)/receiver_evidence.FILE, Path(checkpoint)/WEIGHTS)
            if self.receiver_cut is not None and not registered_rear_divider:
                raise ValueError("A rolling return needs the rear-divider camera checks")
            self.pace_model = rolling_pace.load(Path(checkpoint)/rolling_pace.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.arc_model = approaching_arc.load(Path(checkpoint)/approaching_arc.FILE, Path(checkpoint)/WEIGHTS)
            self.corridor_model = corridor_motion.load(Path(checkpoint)/corridor_motion.FILE, Path(checkpoint)/WEIGHTS)
            from . import queue_tracking, reserve_response, trailing_response, oblique_motion, outer_lane, depth_rate, flank_fusion
            self.planner.outer_gain = outer_lane.load(Path(checkpoint)/outer_lane.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.flank_model = flank_fusion.load(Path(checkpoint)/flank_fusion.FILE, Path(checkpoint)/WEIGHTS)
            from . import lane_curvature, opening_lane, pacing_residual, optical_departure
            self.optical_departure = optical_departure.load(Path(checkpoint)/optical_departure.FILE, Path(checkpoint)/WEIGHTS)
            from . import brake_onset
            self.brake_onset = brake_onset.load(Path(checkpoint)/brake_onset.FILE, Path(checkpoint)/WEIGHTS)
            self.pacing_residual = pacing_residual.load(Path(checkpoint)/pacing_residual.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.opening_reserve = opening_lane.load(Path(checkpoint)/opening_lane.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.curvature_gain = lane_curvature.load(Path(checkpoint)/lane_curvature.FILE, Path(checkpoint)/WEIGHTS)
            from . import optical_approach, scale_motion
            self.planner.scale_gain = scale_motion.load(Path(checkpoint)/scale_motion.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.optical_gain = optical_approach.load(Path(checkpoint)/optical_approach.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.depth_gain = depth_rate.load(Path(checkpoint)/depth_rate.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.oblique_gain = oblique_motion.load(Path(checkpoint)/oblique_motion.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.trailing_gain = trailing_response.load(Path(checkpoint)/trailing_response.FILE, Path(checkpoint)/WEIGHTS)
            from . import short_approach, pedal_preview, parallel_clearance, meeting_history, queue_preview
            from . import clearance_budget, cut_in, follow_window
            self.clearance_model = clearance_budget.load(Path(checkpoint))
            self.follow_window = follow_window.load(Path(checkpoint))
            if self.clearance_model is not None and self.follow_window is not None:
                raise ValueError("Choose a single longitudinal window")
            self.planner.cut_in = cut_in.load(Path(checkpoint), Path(checkpoint)/WEIGHTS)
            from . import moving_reserve, yield_profile, rate_recovery
            self.rate_recovery = rate_recovery.load(Path(checkpoint), Path(checkpoint)/WEIGHTS)
            from . import conflict_braking
            self.conflict_braking = conflict_braking.load(Path(checkpoint))
            self.yield_profile = yield_profile.load(Path(checkpoint))
            if self.conflict_braking is not None and self.yield_profile is not None:
                raise ValueError("Competing yield profiles")
            self.moving_reserve = moving_reserve.load(Path(checkpoint), Path(checkpoint)/WEIGHTS)
            from . import visual_reserve
            self.visual_reserve = visual_reserve.load(
                Path(checkpoint)/visual_reserve.FILE, Path(checkpoint)/WEIGHTS
            )
            self.queue_preview = queue_preview.load(Path(checkpoint)/queue_preview.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.meeting_model = meeting_history.load(
                Path(checkpoint)/meeting_history.FILE, Path(checkpoint)/WEIGHTS
            )
            self.planner.parallel_clearance = parallel_clearance.load(
                Path(checkpoint)/parallel_clearance.FILE, Path(checkpoint)/WEIGHTS
            )
            self.pedal_preview = pedal_preview.load(Path(checkpoint)/pedal_preview.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.short_approach = short_approach.load(Path(checkpoint)/short_approach.FILE, Path(checkpoint)/WEIGHTS)
            self.planner.reserve_gain = reserve_response.load(Path(checkpoint)/reserve_response.FILE, Path(checkpoint)/WEIGHTS)
            self.queue_tracking = queue_tracking.load(Path(checkpoint)/queue_tracking.FILE, Path(checkpoint)/WEIGHTS)
            self.release_model = rolling_release.load(Path(checkpoint)/rolling_release.FILE, Path(checkpoint)/WEIGHTS)
            if (self.pacing_residual is not None or self.brake_onset is not None) and any(m is not None for m in
                    (self.pace_model, self.corridor_model, self.release_model)):
                raise ValueError("Conflicting pacing residuals")
            if self.release_model is not None and (self.pace_model is not None or self.corridor_model is not None):
                raise ValueError("Conflicting forward pace readouts")
            self.queue_model = queue_consensus.load(Path(checkpoint)/queue_consensus.FILE, Path(checkpoint)/WEIGHTS)
            if self.optical_departure and self.queue_model is not None:
                raise ValueError("Conflicting queue departure models")
            if self.queue_model is not None:
                self.queue_evidence = queue_consensus.Evidence()
            self.bend_geometry = bend_geometry.load(Path(checkpoint)/bend_geometry.FILE,Path(checkpoint)/WEIGHTS)
            self.planner.compare_visible_lanes = bool(getattr(self.model.engine.adapter,"new_lane_opportunities",False))

    def restore(self, state):
        self.planner.restore(state)
        self.road_users.restore(state.get("roadUserHistory", {}))
        self.intent.active = state.get("activeIntent", {})
        self.clear_since = state.get("clearSince")
        self.departure_history = state.get("departureHistory", [])
        self.receiver_history = state.get("receiverHistory", [])
        if getattr(self,"queue_model",None) is not None:
            self.queue_evidence.restore(state.get("queueEvidence", {}))
        self.recent_context = state.get("recentContext", [])

    def decide(self, jpeg, samples):
        packet = self.harness.observe(jpeg, samples)
        if (self.planner.flank_model is not None and "uncertainty" in self.planner.flank_model
                and not self.planner.lane_side and self.planner.change_from is None
                and not any(start-18<=self.harness.route.station<=end+6 for start,_,end in self.harness.route.sharp_turns)):
            from .flank_fusion import refine_corner
            refine_corner(self.planner.flank_model, packet, self.harness.surround.corner_candidates)
        vehicle, vision, nav = packet["vehicle"], packet["vision"], packet["routeEstimate"]
        speed = vehicle["wheelSpeedMps"]
        closing = vision["closingMps"]
        self.queue_hold = queue_hold(
            self.queue_hold,
            vision["frontGapM"],
            max(0.0, speed),
            max(0.0, speed - closing) if closing is not None else 0.0,
        )
        grid, crossing, edges = self.harness.ground, self.harness.crossing, self.harness.edges
        bend_model=getattr(self,"bend_geometry",None)
        queue_model=getattr(self,"queue_model",None)
        corridor_model=getattr(self,"corridor_model",None)
        pace_model = getattr(self, "pace_model", None)
        release_model = getattr(self, "release_model", None)
        departure = getattr(self, "optical_departure", None)
        residual = getattr(self, "pacing_residual", None)
        brake_model = getattr(self, "brake_onset", None)
        arc_lead_model = getattr(self, "arc_lead", None)
        preview = getattr(self, "pedal_preview", None)
        rate_model = getattr(self, "rate_recovery", None)
        clearance = getattr(self, "clearance_model", None)
        follow = getattr(self, "follow_window", None)
        moving_model = getattr(self, "moving_reserve", None)
        visual_model = getattr(self, "visual_reserve", None)
        rolling_preview = getattr(self, "queue_preview", None)
        prior=self.planner.state() if any(m is not None for m in (bend_model,queue_model,corridor_model,pace_model,release_model,residual,departure,arc_lead_model,brake_model,preview,rolling_preview,visual_model,moving_model,rate_model,clearance,follow)) else None
        if getattr(self, "receiver_cut", None) is not None:
            from .receiver_evidence import observe as receive, reserve as rear_reserve
            record = None
            if self.planner.lane_side and self.planner.change_from is None and abs(speed) <= .45:
                record = receive(self.harness, packet)
            self.receiver_history = (self.receiver_history + [record])[-6:] if record else []
            support = rear_reserve(self.receiver_history)
            self.planner.entry_reserve = support if support is not None and support >= self.receiver_cut else None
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
        if departure:
            from .optical_departure import observe as observe_departure, limit
            self.departure_history, reading = observe_departure(self.harness.time, packet, scene, self.departure_history)
            ceiling = limit(reading, packet, departure)
            if (ceiling and self.queue_hold and not self.planner.lane_side
                    and self.planner.change_from is None and vehicle["gear"] == "D"):
                from copy import deepcopy
                trial = deepcopy(self.planner)
                trial.restore(prior)
                # Only re-evaluate the standstill latch. Keep the detector's
                # complete range/velocity packet, stop lines and sweep.
                cap = min(ceiling, nav["curveSpeedMph"] * MPS_PER_MPH)
                bounded = {**packet, "routeEstimate": {**nav, "curveSpeedMph": cap/MPS_PER_MPH}}
                checked = trial.plan(bounded, self.harness.route, grid, crossing, edges,
                                     self.harness.time, False, self.harness.vectors)
                p = checked["plans"][1]
                if (p["name"] == "proceed" and p["allowed"] and not p["conflict"] and not checked["rule"]
                        and .1 < p["targetMps"] <= cap and "turnApexAheadM" not in p
                        and p["path"] == scene["plans"][1]["path"]):
                    scene["plans"][1] = {**p, "opticalDepartureLimitMps": ceiling}
        if ((residual is not None or brake_model is not None) and self.planner.change_from is None and not self.queue_hold
                and not scene["plans"][1].get("reserveGain")):
            from . import brake_onset, pacing_residual
            offer = None
            source = "paired camera pacing residual"
            if residual is not None:
                evidence = pacing_residual.features(packet, scene, balanced=len(residual) == 46)
                if evidence is not None:
                    offer = pacing_residual.proposal(evidence, residual)
            if brake_model is not None and offer is None:
                evidence = brake_onset.features(packet, scene)
                if evidence is not None:
                    offer = brake_onset.proposal(evidence, brake_model)
                    source = "sustained instructor braking"
            if offer is not None:
                # Retain the actual actors, lane, stop constraints and gap.
                # Only the first pedal target changes in this second sweep.
                from copy import deepcopy
                trial = deepcopy(self.planner)
                trial.restore(prior)
                checked = trial.plan(packet, self.harness.route, grid, crossing, edges,
                                     self.harness.time, False, self.harness.vectors, through_target=offer)
                p, base = checked["plans"][1], scene["plans"][1]
                if (p["name"] == "proceed" and p["allowed"] and not p["conflict"] and not checked["rule"]
                        and p["targetMps"] == offer and p["path"] == base["path"]):
                    scene["plans"][1] = {**p, "paceEvidence": {
                        "originalTargetMps": base["targetMps"], "ceilingMps": evidence[-1],
                        "source": source}}
        if ((pace_model is not None or release_model is not None)
                and self.planner.change_from is None and not self.queue_hold):
            from .rolling_pace import observation, confidence, supported, infer, project
            reading = observation(packet, scene)
            if reading is not None:
                features, bound = reading
                base = scene["plans"][1]
                old = base["targetMps"]
                offer = old
                if release_model is not None:
                    from .rolling_release import release
                    if "step" in release_model:
                        from .rolling_release import discontinuity
                        reserve = discontinuity(release_model, features[4], pedal_acceleration(speed, old))
                        prediction = "stepScore"
                    else:
                        reserve = infer(release_model, features)
                        prediction = "predictedReserveMps"
                    offer = release(features, speed, old, reserve, *release_model["policy"])
                else:
                    probability = confidence(pace_model, features)
                    if supported(features, probability, pace_model["threshold"][2]):
                        delta = infer(pace_model, features)
                        offer = project(speed, old, bound, delta, pace_model["parameters"][2])
                if abs(offer-old) > .05:
                    trial = TrajectoryPlanner()
                    trial.restore(prior)
                    trial.arc_model = self.planner.arc_model
                    trial.oblique_gain = self.planner.oblique_gain
                    trial.depth_gain = self.planner.depth_gain
                    trial.curvature_gain = self.planner.curvature_gain
                    trial.opening_reserve = self.planner.opening_reserve
                    trial.flank_model = self.planner.flank_model
                    trial.outer_gain = self.planner.outer_gain
                    trial.checked_upstream_return = self.planner.checked_upstream_return
                    trial.registered_rear_divider = self.planner.registered_rear_divider
                    trial.compare_visible_lanes = self.planner.compare_visible_lanes
                    checked = trial.plan(packet, self.harness.route, grid, crossing, edges,
                                         self.harness.time, False, self.harness.vectors, through_target=offer)
                    path = checked["plans"][1]
                    if (path["name"]=="proceed" and path["allowed"] and not path["conflict"]
                            and not checked["rule"] and path["path"]==base["path"]):
                        if release_model is not None and speed <= path["targetMps"] < old-.04:
                            scene["plans"][1] = {**path, "releaseEvidence": {
                                "originalTargetMps": old, prediction: reserve}}
                        elif pace_model is not None and old+.04 < path["targetMps"] <= bound:
                            scene["plans"][1] = {**path, "paceEvidence":dict(
                                originalTargetMps=old, predictedDeltaMps=delta,
                                probability=probability, ceilingMps=bound)}
        if corridor_model is not None and self.planner.change_from is None and not self.queue_hold:
            from .corridor_motion import eligible,features,score
            evidence=features(packet,scene) if eligible(packet,scene) else None
            confidence=score(corridor_model,evidence) if evidence is not None else 0.
            if confidence>=corridor_model["parameters"][2]:
                # Replan the same steering arc with the calibrated range. Retain every
                # body, the original raw camera packet and a stationary braking bound.
                gap=vision["frontGapM"]
                reserve=following_speed_after_step(speed,gap,0.,.2)
                cap=min(nav["curveSpeedMph"]*MPS_PER_MPH,reserve)
                base=scene["plans"][1]
                if cap>max(speed,base["targetMps"])+.10:
                    trial=TrajectoryPlanner()
                    trial.restore(prior)
                    trial.arc_model=self.planner.arc_model
                    trial.oblique_gain = self.planner.oblique_gain
                    trial.depth_gain = self.planner.depth_gain
                    trial.curvature_gain = self.planner.curvature_gain
                    trial.opening_reserve = self.planner.opening_reserve
                    trial.flank_model = self.planner.flank_model
                    trial.outer_gain = self.planner.outer_gain
                    trial.checked_upstream_return=self.planner.checked_upstream_return
                    trial.registered_rear_divider=self.planner.registered_rear_divider
                    trial.compare_visible_lanes=self.planner.compare_visible_lanes
                    adjusted={**packet,"vision":{**vision,"frontGapM":gap+1.5},
                              "routeEstimate":{**nav,"curveSpeedMph":cap/MPS_PER_MPH}}
                    checked=trial.plan(adjusted,self.harness.route,grid,crossing,edges,self.harness.time,False,self.harness.vectors)
                    path=checked["plans"][1]
                    if (path["name"]=="proceed" and path["allowed"] and not path["conflict"] and not checked["rule"]
                            and path["path"]==base["path"] and base["targetMps"]+.10<path["targetMps"]<=cap+.005):
                        scene["plans"][1]={**path,"corridorEvidence":dict(originalGapM=gap,addedM=1.5,
                            probability=confidence,stationaryMaximumMps=reserve,originalTargetMps=base["targetMps"])}
        if queue_model is not None:
            from .queue_consensus import checked_floor
            approved=self.queue_evidence.observe(queue_model,self.harness.time,packet,scene)
            original=next((i for i,p in enumerate(scene["plans"]) if p["name"]=="proceed"
                           and not p["allowed"] and p["reason"]=="standing queue" and not p["conflict"]),None)
            if approved and original is not None and self.planner.change_from is None and checked_floor(packet,scene):
                cap=min(1.30,nav["curveSpeedMph"]*MPS_PER_MPH,following_speed_after_step(speed,vision["frontGapM"],0.,.2))
                if cap>.1:
                    trial=TrajectoryPlanner();trial.restore(prior)
                    trial.arc_model=self.planner.arc_model
                    trial.oblique_gain = self.planner.oblique_gain
                    trial.depth_gain = self.planner.depth_gain
                    trial.curvature_gain = self.planner.curvature_gain
                    trial.opening_reserve = self.planner.opening_reserve
                    trial.flank_model = self.planner.flank_model
                    trial.outer_gain = self.planner.outer_gain
                    trial.checked_upstream_return=self.planner.checked_upstream_return
                    trial.registered_rear_divider=self.planner.registered_rear_divider
                    trial.compare_visible_lanes=self.planner.compare_visible_lanes
                    source={**packet,"vision":{**vision,"closingMps":speed-1.30},
                            "routeEstimate":{**nav,"curveSpeedMph":cap/MPS_PER_MPH}}
                    checked=trial.plan(source,self.harness.route,grid,crossing,edges,self.harness.time,False,self.harness.vectors)
                    forward=next((p for p in checked["plans"] if p["name"]=="proceed" and p["allowed"] and not p["conflict"]),None)
                    if forward and not checked["rule"] and .1<forward["targetMps"]<=cap+.005:
                        scene["plans"][original]={**forward,"queueLeadFloorMps":1.30}
        if bend_model is not None and self.planner.change_from is None and not self.queue_hold:
            from .bend_geometry import opportunity,within_lateral_bound
            entry=opportunity(bend_model,self.harness.route,packet,scene)
            if entry is not None:
                trial=TrajectoryPlanner();trial.restore(prior)
                trial.arc_model=self.planner.arc_model
                trial.oblique_gain = self.planner.oblique_gain
                trial.depth_gain = self.planner.depth_gain
                trial.curvature_gain = self.planner.curvature_gain
                trial.opening_reserve = self.planner.opening_reserve
                trial.flank_model = self.planner.flank_model
                trial.outer_gain = self.planner.outer_gain
                trial.checked_upstream_return=self.planner.checked_upstream_return
                trial.registered_rear_divider=self.planner.registered_rear_divider
                trial.compare_visible_lanes=self.planner.compare_visible_lanes
                source={**packet,"routeEstimate":{**nav,"curveSpeedMph":entry/MPS_PER_MPH}}
                checked=trial.plan(source,self.harness.route,grid,crossing,edges,self.harness.time,self.queue_hold,self.harness.vectors)
                forward=next((p for p in checked["plans"]if p["name"]=="proceed" and p["allowed"]),None)
                if forward and not checked["rule"] and not forward["conflict"] and within_lateral_bound(forward["timed"]):
                    for i,original in enumerate(scene["plans"]):
                        if original["name"]=="proceed" and original["allowed"] and forward["targetMps"]>=original["targetMps"]+.44:
                            scene["plans"][i]={**forward,"originalBendMps":original["targetMps"]}
                            break
        if (arc_lead_model is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side):
            from .arc_lead import recheck
            recheck(arc_lead_model, self.planner, prior, packet, scene, self.harness)
        if (preview is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side):
            from .pedal_preview import apply
            apply(preview, self.planner, prior, packet, scene, self.harness)
        if (rolling_preview is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side):
            from .queue_preview import apply
            apply(rolling_preview, self.planner, prior, packet, scene, self.harness)
        if (visual_model is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side):
            from .visual_reserve import recheck
            recheck(visual_model, self.planner, prior, packet, scene, self.harness, jpeg)
        if (rate_model is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side and "paceEvidence" not in scene["plans"][1]):
            from .rate_recovery import recheck
            recheck(rate_model, self.planner, prior, packet, scene, self.harness)
        if (follow is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side):
            from .follow_window import recheck
            recheck(follow, self.planner, prior, packet, scene, self.harness, jpeg)
        if (clearance is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side):
            from .clearance_budget import recheck
            recheck(clearance, self.planner, prior, packet, scene, self.harness, jpeg)
        if (moving_model is not None and not self.queue_hold and self.planner.change_from is None
                and not self.planner.lane_side and "paceEvidence" not in scene["plans"][1]):
            from .moving_reserve import recheck
            recheck(moving_model, self.planner, prior, packet, scene, self.harness, jpeg)
        allowed = {p["name"]: p for p in scene["plans"] if p["allowed"]}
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
        # D1 accepts a single image with all camera tiles and an orthographic
        # reconstruction. The reconstruction contains no operator pixels.
        with Image.open(io.BytesIO(jpeg)) as sheet:
            media = Image.new("RGB", (864, 360), (20, 27, 33))
            media.paste(sheet.convert("RGB").resize((624, 264), Image.Resampling.BILINEAR), (0, 48))
        texture = self.harness.surface.texture
        view = Image.fromarray(draw_scene(grid, scene, texture=texture))
        media.paste(view.resize((240, 360), Image.Resampling.BILINEAR), (624, 0))
        query, signal_instruction = maneuver_query(signal, criteria)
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
        if estimate := allowed.get("proceed", {}).get("meetingEstimate"):
            inputs["feasiblePaths"]["proceed"]["oncomingTrackSamples"] = estimate["samples"]
            query["maneuver"]["instructions"] += (
                " An approaching vehicle on the left may appear to cross. The recent camera sequence "
                "estimates that it stays outside your lane. Yield if you see evidence of intrusion."
            )
        if "parallelMarginM" in allowed.get("proceed", {}):
            inputs["feasiblePaths"]["proceed"]["estimatedSideMarginM"] = allowed["proceed"]["parallelMarginM"]
            query["maneuver"]["instructions"] += (
                " The vehicle at the left corner appears to be moving in parallel. Both raw and tracked "
                "motion estimates leave extra side clearance on the through path. Yield if anyone enters it."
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
                criteria[name] = "Consider the checked adjacent lane if its observed traffic has a sustained advantage. An unobserved vehicle can still be present."
            if "slowerLeadM" in plan:
                side = plan["indicator"]
                inputs["feasiblePaths"][name]["overtake"] = dict(
                    slowerLeadM=plan["slowerLeadM"], continuingLane=side)
                criteria[name] = f"Enter the clearer continuing lane on the {side} before catching the slower queue."
                query["maneuver"]["instructions"] += (
                    " There is a slower vehicle in your lane. Consider an offered overtake while the adjacent "
                    "lane has more room. Defer if another road user conflicts with the maneuver."
                )
        new_options = {name: p for name, p in allowed.items() if "laneTraffic" in p}
        if self.passing_lane_horizon or new_options:
            from .passing_horizon import describe
            describe(inputs, query, allowed if self.passing_lane_horizon else new_options, self.harness.route)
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
        forced, context, trigger = self.intent.event(now, inputs, urgent, vision["frontGapM"], vision["timeToContactS"])
        previous = self.intent.active
        inputs["temporal"] = dict(previousManeuver=previous.get("choice"),
                                  intentAgeS=round(now-previous["start"], 2) if previous else None,
                                  trigger=trigger, frontGapM=vision["frontGapM"], closingMps=closing,
                                  timeToContactS=vision["timeToContactS"],
                                  recent=[dict(secondsAgo=round(now-t, 2), **v) for t, v in self.recent_context])
        from .passing_cost import observe
        adapter = getattr(getattr(self.model, "engine", None),"adapter",None)
        margin = getattr(adapter,"pass_margin",None)
        geometry = observe(inputs, allowed, self.harness.route,
                           retain_taper=bool(margin and "fallback" in margin))
        if adapter is not None:adapter.pass_geometry=geometry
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
        setting = getattr(self, "queue_tracking", None)
        approach = choice == "approach_stop" and isinstance(setting, tuple) and len(setting) == 3
        if (choice == "proceed" or approach) and setting is not None and "queuePreviewMps2" not in plan:
            from .queue_tracking import room
            opening = isinstance(self.queue_tracking, tuple)
            gain = self.queue_tracking[0] if opening else self.queue_tracking
            if approach:
                gain = setting[2]
            headroom = room(packet, scene, plan, opening=opening, approach=approach)
            if headroom:
                plan["queueTracking"] = {"headroomMps2": headroom, "additionalMps2": gain * headroom}
        if choice == "yield" and getattr(self, "yield_profile", None) is not None:
            from .yield_profile import profile
            predicted = profile(self.yield_profile, packet, scene)
            if predicted:
                plan["yieldProfile"] = predicted
        if choice == "yield" and getattr(self, "conflict_braking", None) is not None:
            from .conflict_braking import profile
            predicted = profile(self.conflict_braking, packet, scene)
            if predicted:
                plan["yieldProfile"] = predicted
        command = track_control(choice, plan, packet, scene)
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
            onboardPassGeometry=geometry,
            modelQuery=query if interval["modelCalled"] else {},
            modelViewSHA256=hashlib.sha256(media.tobytes()).hexdigest(),
            answers=answers,
            observation=packet,
            roadScene=scene,
            decisionInterval=interval,
            plannerState={**self.planner.state(), "roadUserHistory": self.road_users.tracks.copy(),
                          "activeIntent": self.intent.active, "recentContext": self.recent_context,
                          "clearSince": self.clear_since,
                          **({"receiverHistory":self.receiver_history} if getattr(self,"receiver_cut",None) is not None else {}),
                          **({"departureHistory": self.departure_history} if departure else {}),
                          **({"queueEvidence": self.queue_evidence.state()} if queue_model is not None else {})},
            guard=scene["rule"] if len(allowed) == 1 else None,
            targetMph=target / MPS_PER_MPH,
        )
        if interval["modelCalled"] and getattr(adapter, "brief_receipt", None):
            detail["roadBrief"] = adapter.brief_receipt
        self.scene_png = png.getvalue()
        return command, label, summary, detail
