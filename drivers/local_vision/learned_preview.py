"""Represent a lane-bound motion proposal using a camera road estimate and the instrument bus."""

import numpy as np
from .wheel_forecast import xstate
from .trajectory_tracking import roll_forward


def reference(plans):
    q = [
        p
        for p in plans
        if p.get("allowed")
        and p["name"]
        not in ("back_off", "change_left", "change_right", "abort_change", "clear_rear")
        and len(p["path"]) >= 3
        and all(b[1] > a[1] for a, b in zip(p["path"], p["path"][1:]))
    ]
    if not q:
        return
    return max(q, key=lambda p: p["timed"][-1][2])


def features(st, p):
    v = st["vehicle"]
    if v["gear"] != "D" or v["wheelSpeedMps"] < -0.03 or abs(v["yawRateDegS"]) > 18:
        return
    ps = st["feasiblePaths"]
    if "abort_change" in ps or st["road"].get("merging"):
        return
    path = np.asarray(p["path"], float)
    times = np.asarray(p["timed"], float)
    if len(times) != 12 or path[-1, 1] < 12:
        return
    coords = np.interp([0, 3, 6, 10, 15, 23], path[:, 1], path[:, 0])
    actors = []
    for relation in (
        "ahead in lane",
        "alongside left",
        "alongside right",
        "crossing path",
        "behind",
    ):
        group = [a for a in st["nearbyRoadUsers"] if a["relation"] == relation]
        group.sort(key=lambda a: abs(a["rightForwardM"][1]))
        if not group:
            actors.extend([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        a = group[0]
        x, z = a["rightForwardM"]
        ev = a.get("evidence") or {}
        m = ev.get("motionMps") or [0.0, 0.0]
        actors.extend((len(group), x, z, *m))
    return np.r_[xstate(st), coords, times[[2, 5, 8, 11], 2], p["targetMps"], actors]


def steer_preview(path, offset):
    preview = []
    for x, z in path:
        u = np.clip(z / 9.0, 0, 1)
        preview.append([float(x + offset * u * u * (3 - 2 * u)), z])
    return preview


def rollout(path, offset, v0, goals, rack, limit, *, measured=None):
    # Native bicycle/rack slew, 200 ms controls, with physically reachable rates.
    speeds = np.interp(np.arange(1, 16) * 0.2, [0, 0.6, 1.6, 3.0], [v0, *goals])
    p = steer_preview(path, offset)
    pose = (0.0, 0.0, 0.0, rack)
    v = max(0.0, v0)
    out = []
    for i, desired in enumerate(speeds):
        nv = (
            float(measured[i])
            if measured is not None
            else max(0.0, v - 0.2 * 3.2, min(limit, v + 0.2 * 3.55, desired))
        )
        pose = roll_forward(pose, p, v, (nv + v) * 0.1, 0.2)
        out.append((pose[0], pose[1], nv))
        v = nv
    return np.asarray(out)


def base_curve(plan):
    p = np.asarray(plan["timed"])
    ts = np.arange(1, 16) * 0.2
    return np.stack(
        [np.interp(ts, [0, *p[:, 0]], [0, *p[:, k]]) for k in (1, 2)], axis=1
    )


FILE = "lane-preview.safetensors"


class PreviewForest:
    def __init__(self, path):
        from safetensors.numpy import load_file

        a = load_file(str(path))
        self.feature, self.cut, self.children, self.value = (
            a[k] for k in ("feature", "cut", "children", "value")
        )
        self.ids = np.arange(len(self.feature))
        from .conditional_profiles import ConditionalProfiles

        self.profiles = (
            ConditionalProfiles(a, len(self.ids))
            if "observedProfileLeaves" in a
            else None
        )
        self.braking_horizon = "recedingHorizonV1" in a
        self.queue_approach = "queueApproachV1" in a
        self.parallel_lane = "occupiedParallelLaneV1" in a
        self.intermediate = "intermediateProfileV1" in a
        self.moving_occlusion = "registeredMovingOcclusionV1" in a
        if (
            self.feature.ndim != 2
            or self.cut.shape != self.feature.shape
            or self.children.shape != self.feature.shape + (2,)
            or self.value.shape != self.feature.shape + (4,)
            or not np.isfinite(self.cut).all()
            or not np.isfinite(self.value).all()
            or self.children.max() >= self.feature.shape[1]
        ):
            raise ValueError("Invalid learned lane preview")

    def leaf_nodes(self, x):
        n = np.zeros(len(self.ids), dtype=int)
        x = np.asarray(x, dtype="f4")
        for _ in range(25):
            feature = self.feature[self.ids, n]
            live = feature >= 0
            if not live.any():
                return n
            tmp = self.children[
                self.ids,
                n,
                (x[np.maximum(feature, 0)] > self.cut[self.ids, n]).astype(int),
            ]
            if (tmp[live] < 0).any():
                raise ValueError("Disconnected preview tree")
            n = np.where(live, tmp, n)
        raise ValueError("Invalid tree depth")

    def predict(self, x):
        return self.value[self.ids, self.leaf_nodes(x)].mean(0)


def checked(model, st, scene, ob, grid, changing=False):
    attempts = [] if getattr(model, "profiles", None) is not None else None
    plan = _checked(model, st, scene, ob, grid, changing, attempts=attempts)
    if plan is not None:
        return plan
    if getattr(model, "queue_approach", False):
        from .queue_approach import approach

        boundary = approach(scene, ob, st)
        if boundary:
            plan = _checked(
                model, st, scene, ob, grid, changing, boundary, attempts=attempts
            )
            if plan is not None:
                return plan
    if getattr(model, "moving_occlusion", False):
        from .moving_occlusion import MovingOcclusion

        occlusion = MovingOcclusion(scene, ob["vision"], ob["vehicle"], grid)
        if occlusion.recent is not None:
            plan = _checked(model, st, scene, ob, grid, changing, occlusion=occlusion)
            if plan is not None:
                return plan
    if attempts:
        for boundary, x, mean in attempts:
            for y, quantile, count in model.profiles.candidates(
                model.leaf_nodes(x), mean
            ):
                result = _checked(
                    model, st, scene, ob, grid, changing, boundary, forecast=y
                )
                if result is not None:
                    result.update(
                        empiricalPaceQuantile=quantile, nearbyTeacherMotions=count
                    )
                    return result


def _checked(
    model,
    st,
    scene,
    ob,
    grid,
    changing,
    boundary=None,
    *,
    attempts=None,
    forecast=None,
    occlusion=None,
):
    """Evaluate both the proposed motion and a full service stop from the next exposure."""
    import math
    from .road_scene import cell_at, path_axes, ROAD, WHITE
    from .trajectory_planner import forecast_intersection
    from .cruise import following_target, following_speed_after_step

    vehicle, vision, nav = ob["vehicle"], ob["vision"], ob["routeEstimate"]
    speed = vehicle["wheelSpeedMps"]
    from .travel_lane import occupied_parallel

    within_lane = nav["crossTrackM"] <= 2.8 or (
        getattr(model, "parallel_lane", False) and occupied_parallel(scene, nav)
    )
    if (
        (not 0.25 < speed < 17.0 and boundary is None)
        or changing
        or (scene["stopPositionM"] is not None and boundary is None)
        or (scene["crosswalk"] and boundary is None)
        or scene["occludedSides"]
        or ob["surround"]["cornerHazard"]
        or scene.get("laneEndAheadM") is not None
        or (
            boundary is None
            and scene.get("junction")
            and -7 < scene["junction"]["distanceM"] < max(20, 3.4 * speed + 5)
        )
        or not within_lane
        or (nav.get("nextTurn") or {}).get("distanceM", 200) < max(20, 3.4 * speed + 5)
        or (
            boundary is None
            and scene["signal"].get("mappedLineM") is not None
            and scene["signal"]["mappedLineM"] < max(20, 3.4 * speed + 5)
        )
        or (scene["signal"]["aspect"] in ("red", "amber") and boundary is None)
        or vision.get("rearBrakeFaces")
        or vision.get("trackedRearPanel")
        or (
            vision.get("timeToContactS") is not None
            and 0 <= vision["timeToContactS"] < 2.5
        )
    ):
        return None
    if (
        boundary is None
        and scene["rule"]
        and not any(
            k in scene["rule"]
            for k in ("conflicts with the forward path", "slow for predicted")
        )
    ):
        return None
    straight = next((a for a in scene["plans"] if a["name"] == "proceed"), None)
    if boundary is not None and scene["stopPositionM"] is not None:
        straight = next(
            (
                a
                for a in scene["plans"]
                if a["allowed"]
                and a["name"]
                in ("approach_stop", "approach_crosswalk", "approach_junction")
            ),
            None,
        )
    if straight is None or (
        not straight["allowed"] and straight.get("reason") != "path occupied"
    ):
        return None
    for a in scene["actors"]:
        if (
            a["kind"] in ("pedestrian", "bicycle", "motorcycle")
            or a.get("cycleAmbiguous")
        ) and (-4 < a["at"][1] < max(18, 3.3 * speed + 5) and abs(a["at"][0]) < 5.5):
            return None
    p = reference(scene["plans"])
    if p is None:
        return None
    x = features(st, p)
    if x is None:
        return None
    y = model.predict(x) if forecast is None else forecast
    cap = min(nav["curveSpeedMph"], nav["limitMph"]) * 0.44704
    goals = np.clip(speed + y[:3], 0.0, cap)
    path = steer_preview(p["path"], float(np.clip(y[3], -0.56, 0.56)))
    lane = scene["lane"]
    gap = vision["frontGapM"]
    closing = vision["closingMps"]
    if gap is not None and (
        closing is None
        or not vision.get("rangeObserved")
        or vision.get("provisionalRange")
    ):
        return None
    lead = max(0.0, speed - closing) if closing is not None else 0.0
    good = (ROAD, WHITE)
    if (
        sum(
            all(
                cell_at(
                    grid,
                    np.interp(z, [a[1] for a in path], [a[0] for a in path]) + d,
                    z,
                )
                in good
                for d in (-0.83, 0, 0.83)
            )
            for z in (3, 4.5, 6, 8, 10)
        )
        < 3
    ):
        return None

    used_history = []

    def sweep(fallback, until=None):
        pose = (0.0, 0.0, 0.0, vehicle["rackDeg"])
        v = speed
        distance = 0.0
        full = []
        first = None
        speeds = []
        # Continue the recovery through a stationary dwell even for a fast initial car.
        horizon = max(3.0, 0.2 + speed / 3.2 + 1.0) if fallback else 3.0
        if until is not None:
            horizon = max(3.0, until + (speed + until * 3.55) / 3.2 + 0.5)
        for k in range(1, math.ceil(horizon * 10) + 1):
            t = k * 0.1
            target = float(np.interp(t, [0, 0.6, 1.6, 3], [speed, *goals]))
            limit = (
                (
                    boundary["brakeLimit"]
                    if fallback or until == 0.2
                    else boundary["limit"]
                )
                if boundary
                else math.inf
            )
            if math.isfinite(limit):
                from .trajectory_planner import signal_speed_after_step

                target = min(
                    target, signal_speed_after_step(limit - distance, max(0.0, v), 0.1)
                )
            if gap is not None:
                g = gap + lead * (t - 0.1) - distance
                if g <= 2.7:
                    return
                target = min(
                    target,
                    following_target(cap, v, lead, g),
                    following_speed_after_step(v, g, lead, 0.1),
                )
            if (until is not None and t > until + 1e-6) or (fallback and k > 2):
                target = 0.0
            nv = max(0.0, v - 0.32, min(target, v + 0.355))
            step = (v + nv) * 0.05
            distance += step
            if occlusion is not None and fallback and distance + 2.7 > gap:
                return
            if math.isfinite(limit) and distance + 3.0 > limit:
                return
            if distance + 2.33 > min(32.0, p["path"][-1][1]):
                return
            pose = roll_forward(pose, path, v, step, 0.1)
            px, pz, h, _ = pose
            s, c = math.sin(h), math.cos(h)
            for axle in (-2.33, 2.33):
                for edge in (-1.04, 1.04):
                    bx = px + axle * s + edge * c
                    bz = pz + axle * c - edge * s
                    _, left, right = path_axes(lane, max(0.0, bz))
                    if bx < left or bx > right:
                        return
                    if bz >= 2.8 and cell_at(grid, bx, bz) not in good:
                        if (
                            occlusion is None
                            or fallback
                            or until is not None
                            or not occlusion.supports(bx, bz, t)
                        ):
                            return
                        used_history.append(t)
            full.append((t, px, pz, h))
            if k == 2:
                first = (nv - speed) / 0.2
            speeds.append(nv)
            v = nv
            if until is not None and t >= 3.0 and nv <= 1e-6:
                break
        if (fallback or until is not None) and v > 0.05:
            return
        # Available camera forecasts span three seconds. Later fallback positions must have
        # already stopped inside that interval, rather than assuming distant traffic stands still.
        if (
            fallback
            and horizon > 3
            and any(
                math.hypot(a[1] - full[29][1], a[2] - full[29][2]) > 0.04
                for a in full[30:]
            )
        ):
            return
        if forecast_intersection([q for q in full if q[0] <= 3.001], scene["actors"]):
            return
        if until is not None:
            from .braking_horizon import later_stop_clear

            if not later_stop_clear(full, scene["actors"]):
                return
        return full, first, speeds

    if attempts is not None:
        attempts.append((boundary, x, y))
    proposal = sweep(False)
    good_long = (
        proposal
        and proposal[1] > -0.3
        and proposal[0][-1][2] >= p["timed"][-1][2] + 0.7
        and sweep(True)
    )
    intermediate = False
    if not good_long and proposal is not None and getattr(model, "intermediate", False):
        from .intermediate_profile import between

        intermediate = between(proposal[0], scene["plans"]) and bool(sweep(True))
    extra = {}
    if good_long or intermediate:
        timed, accel, actual_speeds = proposal
        if boundary:
            goals = np.array([actual_speeds[i] for i in (5, 15, 29)])
            extra = dict(
                approachKind=boundary["kind"],
                stoppingBoundaryM=(
                    boundary["limit"] if math.isfinite(boundary["limit"]) else None
                ),
            )
    elif boundary is None and getattr(model, "braking_horizon", False) and speed >= 6:
        from .braking_horizon import ahead_of_reference

        for hold in (1.6, 1.2, 0.8, 0.6):
            curve = sweep(False, until=hold)
            if (
                not curve
                or curve[1] < 0
                or not ahead_of_reference(curve[0], curve[2], hold, scene["plans"])
            ):
                continue
            # Test stopping now as well as after the proposed motion. Side traffic may
            # clear the later braking path while intersecting the earlier fallback.
            immediate = sweep(False, until=0.2)
            if not immediate:
                continue
            timed, accel, physical_speeds = curve
            extra = dict(
                continueThroughS=hold,
                allStoppedAtS=timed[-1][0],
                stopForwardM=timed[-1][2],
            )
            timed = timed[:30]
            goals = np.array([physical_speeds[i] for i in (5, 15, 29)])
            break
        else:
            return None
    else:
        return None
    if occlusion is not None:
        if not used_history or proposal is None or not (good_long or intermediate):
            return
        # The commanded interval must remain safe even if the lead is motionless.
        current_reserve = following_speed_after_step(speed, gap, 0.0, 0.2)
        if speed + 0.2 * accel > current_reserve + 1e-7:
            return
        extra["registeredMovingOcclusionFromS"] = round(min(used_history), 2)
    if intermediate:
        extra["intermediatePace"] = True
        goals = np.array([actual_speeds[i] for i in (5, 15, 29)])
    return dict(
        **extra,
        name="track_lane",
        allowed=True,
        targetLaneSide=p["targetLaneSide"] if "targetLaneSide" in p else 0,
        indicator="off",
        targetMps=round(float(goals[0]), 3),
        firstAccelerationMps2=round(accel, 4),
        forecastSpeedMps=np.round(goals, 2).tolist(),
        path=path,
        timed=[[round(t, 2), round(xx, 3), round(zz, 3)] for t, xx, zz, h in timed],
        conflict=None,
        reason=None,
        verifiedFlanks=[],
        approachingFromRear=[],
        learnedOffsetM=round(float(y[3]), 3),
    )


def describe(inputs, query, fitted):
    from .cruise import MPS_PER_MPH

    name = fitted["name"]
    inputs["feasiblePaths"][name] = dict(
        targetMph=round(fitted["targetMps"] / MPS_PER_MPH, 1),
        inThreeSecondsM=fitted["timed"][-1][1:],
        fasterTrafficApproachingFromBehind=False,
        previewSpeedsMph=[
            round(k / MPS_PER_MPH, 1) for k in fitted["forecastSpeedMps"]
        ],
        routeLane="remains in the current lane",
        brakingFallback="vehicle stops within the verified corridor",
    )
    if fitted.get("intermediatePace"):
        inputs["feasiblePaths"][name]["paceRange"] = (
            "between the currently offered slower and faster paths"
        )
    if "approachKind" in fitted:
        inputs["feasiblePaths"][name].update(
            approach=fitted["approachKind"],
            stoppingBoundaryM=fitted["stoppingBoundaryM"],
        )
        query["maneuver"]["criteria"][name] = (
            "Use the measured in-lane approach speed. Observe the controlling signal, "
            "the space behind the leader and the projected stop before any required boundary."
        )
        return
    if "continueThroughS" in fitted:
        inputs["feasiblePaths"][name].update(
            continueThroughS=fitted["continueThroughS"],
            stoppedByS=round(fitted["allStoppedAtS"], 2),
            stopDistanceM=round(fitted["stopForwardM"], 2),
        )
        query["maneuver"]["criteria"][name] = (
            "Continue on the observed lane for the stated short interval. The speed profile "
            "includes a complete service stop if further camera clearance is unavailable."
        )
        return
    query["maneuver"]["criteria"][name] = (
        "Follow the checked speed profile within the present lane. The projected car body "
        "and its braking fallback both clear the observed traffic."
    )
