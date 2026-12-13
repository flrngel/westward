"""Generate lane-constrained motion proposals and check their swept paths against road evidence."""

import math

import numpy as np

from .cruise import MPS_PER_MPH, following_target
from .reserve_response import continuous_support, eligible as modulate_reserve, response_gain
from .lane_motion import predict_tracks
from .lane_traffic import observed_choices
from .oncoming import predict_oncoming
from .traffic_pose import forecast_traffic
from .lane_change import approach_x, check_change, inset_merge, lane_offset
from .trajectory_tracking import roll_forward
from .road_scene import (
    CROSSWALK,
    GROUND,
    WALK,
    YELLOW,
    cell_at,
    junction_lane_alignment,
    lane_corridor,
    mapped_junction,
    opposing_divider,
    forecast_crossing_queues,
    path_axes,
    relate_tracks,
)

SIGNAL_DECEL_MPS2 = 2.7
SERVICE_DECEL = 3.2
DRIVE_ACCEL = 3.55
STOP_CENTER_M = 3.0

DESCRIPTIONS = {
    "proceed": "Advance along the clear part of the lane at the proposed speed, including any headway limit.",
    "approach_stop": "Roll toward the stop line and progressively brake, leaving the front bumper behind it.",
    "approach_crosswalk": "Approach the occupied crossing at the offered braking speed and stop before the stripes.",
    "approach_junction": "Stop at the near edge of the occupied intersection and leave the cross street clear.",
    "change_left": "Enter the verified adjacent left lane to pass slow traffic or rejoin the navigation lane.",
    "change_right": "Enter the verified adjacent right lane to pass slow traffic or rejoin the navigation lane.",
    "abort_change": "A gap closed during the merge. Settle back into the lane you still occupy.",
    "follow": "Match a lead road user's pace and preserve stopping distance.",
    "slow_for_traffic": "Continue in your lane at the reduced speed that leaves space for the predicted traffic.",
    "creep": "Advance slowly to improve visibility while keeping room to stop.",
    "clear_rear": "Advance straight at walking speed to open clearance from the stationary vehicle beside the rear bumper.",
    "ease_left": "Move gently left within the current lane to give right-side traffic space.",
    "ease_right": "Move gently right within the current lane to give left-side traffic space.",
    "keep_right": "Meet oncoming traffic on the right-hand part of your own lane at the offered speed.",
    "yield": "Brake and wait for the controlling signal, crossing traffic, or visible space.",
    "back_off": "Back straight at walking pace to give the stationary front obstruction room. Stop within one metre.",
}


def pedal_acceleration(speed, target, *, reserve_gain=None):
    """Track available cruising speed promptly, with gentler low-speed control."""
    gain = (reserve_gain or 2.4) if target >= 5. and speed < target else 1.2
    return max(-SERVICE_DECEL, min(DRIVE_ACCEL, gain * (target - speed)))


def stop_speed(line_distance, speed):
    # Leave 0.67 m between the front bumper and the bar, plus one control interval of travel.
    return math.sqrt(2 * SIGNAL_DECEL_MPS2 * max(0.0, line_distance - STOP_CENTER_M - 0.2 * max(0.0, speed)))


def signal_speed_after_step(line_distance, speed, dt):
    """End speed that leaves room for a comfortable stop after this control interval."""
    # Distance travelled this interval is dt*(v0+v1)/2. The stopping
    # distance still required at its end is v1**2/(2*a).
    half = SIGNAL_DECEL_MPS2 * dt / 2
    available = line_distance - STOP_CENTER_M - dt * speed / 2
    return max(0.0, math.sqrt(max(0.0, half**2 + 2 * SIGNAL_DECEL_MPS2 * available)) - half)


def xy(center, offset, distance):
    return [round(float(center + offset * min(1.0, max(0.0, distance / 5))), 2), round(float(distance), 2)]


def meeting_traffic(lane, actors, markings, speed):
    horizon = max(24.0, 3 * abs(speed) + 4)
    # A camera-observed centre divider distinguishes opposing traffic from
    # another lane or an intersecting street.
    divider = any(
        m["kind"] == "yellow" and abs(m["points"][1][1] - m["points"][0][1]) > 3
        and any(2 < z < 24 and abs(x - path_axes(lane, z)[1]) < 0.7 for x, z in m["points"])
        for m in markings
    )
    if not divider:
        return False
    approaching = False
    for a in actors:
        x, z = a["footprint"]["center"]
        if not -6 < z < horizon:
            continue
        side = x - path_axes(lane, z)[0]
        if a["kind"] in ("pedestrian", "bicycle", "motorcycle") and 0 <= side < 4.5:
            return False
        if (a["kind"] in ("car", "truck", "bus") and a["ageS"] <= 0.21 and a["forecast"]
                and z > 0 and -5.2 < side < -1.7):
            vx, vz = np.subtract(a["forecast"][0], a["at"])
            if vz < -1.0 and abs(vx) < 0.5 + 0.35 * abs(vz):
                approaching = True
    return approaching


def crossing_priority(actor, lane, crossing):
    if actor["relation"] != "in crosswalk":
        return False
    x, z = actor["at"]
    center, left, right = path_axes(lane, z)
    side = x - center
    margin = (right - center if side >= 0 else center - left) + 0.55
    if abs(side) <= margin:
        return True
    positions = [px - path_axes(lane, pz)[0] for px, pz in actor["forecast"]]
    if any(
        crossing["nearM"] - 1 <= pz <= crossing["farM"] + 1 and (abs(p) <= margin or p * side < 0)
        for p, (_, pz) in zip(positions, actor["forecast"])
    ):
        return True
    # Include the adjacent lane for a waiting or approaching pedestrian.
    # A cyclist travelling along a neighbouring lane is still checked by the
    # timed footprint forecast for each path.
    adjacent = abs(side) <= margin - 0.55 + (right - left)
    if not adjacent:
        return False
    if not positions:
        return True
    dx = positions[0] - side
    dz = actor["forecast"][0][1] - z
    if abs(dz) > 1.0 and abs(dx) < abs(dz) * 0.25:
        return False
    return dx * math.copysign(1, side) <= 0.10


def occupied_junction(junction, lane, actors, pitch):
    """Find the near curb line when an observed stopped vehicle blocks our exit."""
    if not junction or not 2.5 < junction["distanceM"] < 35:
        return None
    center = junction["distanceM"]
    heading = math.atan2(path_axes(lane, center)[0] - path_axes(lane, center - 3)[0], 3)
    setback = 0.0
    for arm in junction["arms"]:
        dx, dz = np.subtract(arm["end"], arm["start"])
        sine = abs(math.sin(math.atan2(dx, dz) - heading))
        if sine > 0.5:
            setback = max(setback, min(11.0, (arm["inLanes"] + arm["outLanes"]) * pitch * 0.5 / sine))
    entry = center - setback - 0.6
    if not setback or entry < 2.33:
        return None
    for actor in actors:
        shape = actor["footprint"]
        if (
            actor["kind"] not in ("car", "bus", "truck") or actor["ageS"] > 0.21
            or not actor["forecast"] or shape["axisDeg"] is None
            or shape.get("cameraCount", 0) < 2 or shape.get("boxIoU", 0) < 0.68
        ):
            continue
        vx, vz = np.subtract(actor["forecast"][0], actor["at"])
        if math.hypot(vx, vz) > 1.1:
            continue
        x, z = shape["center"]
        angle = math.radians(shape["axisDeg"]) - heading
        side = abs(math.sin(angle)) * shape["lengthM"] / 2 + abs(math.cos(angle)) * shape["widthM"] / 2
        end = abs(math.cos(angle)) * shape["lengthM"] / 2 + abs(math.sin(angle)) * shape["widthM"] / 2
        # The exit needs room for our whole car. A queue still upstream of
        # the junction remains an ordinary following-distance constraint.
        # A stopped broadside car can already cover the first half of
        # the intersection. Waiting for it in the middle blocks cross traffic.
        broadside = abs(math.sin(angle)) > .7 and actor.get("stationaryObservedS", 0) >= .8
        if z + end < (entry if broadside else center) or z - end > center + setback + 4.65:
            continue
        if all(abs(x + vx * t - path_axes(lane, z + vz * t)[0]) < side + 0.99 for t in (0, 1)):
            return entry
    return None


def left_turn_gap(junction, turn, street, actors, pitch, speed):
    """Estimate whether opposing traffic will occupy the turn before our rear clears it."""
    if not junction or not turn or turn["angleDeg"] > -45 or abs(turn["distanceM"]-junction["distanceM"]) > 8:
        return None
    for arm in junction["arms"]:
        if arm["street"] != street or not arm["inLanes"]:
            continue
        direction = np.subtract(arm["end"], arm["start"], dtype=float)
        direction /= max(0.01, np.linalg.norm(direction))
        ux, uz = direction
        if uz < 0.75:
            continue
        cz = arm["start"][1]
        # With a permissive left, wait with straight wheels before the
        # turning arc. Once committed the ordinary swept checks still apply.
        wait_line = cz - 4.5
        if wait_line < 1.8:
            continue
        clear_time = 1.1 + (arm["inLanes"]*pitch + 4.65) / max(3.0, min(6.0, speed + 1))
        for a in actors:
            if a["kind"] not in ("car", "truck", "bus", "bicycle", "motorcycle") or a["ageS"] > .3:
                continue
            x, z = np.subtract(a["at"], arm["start"])
            side, along = x*uz - z*ux, x*ux + z*uz
            if not -arm["inLanes"]*pitch-.3 < side < .25:
                continue
            nose = a["footprint"]["lengthM"]*.5
            if along < -nose or along > 60:
                continue
            motion = np.subtract(a["forecast"][0], a["at"]) if a["forecast"] else (0., 0.)
            closing = -float(direction @ motion)
            # An approaching car close to the crossing can traverse it
            # during our turn before a reliable optical velocity is available.
            if a["stationaryObservedS"] < 1.0 and along < 14:
                closing = max(closing, 3.0)
            if along <= nose+2.0 or (closing > .65 and along-nose <= closing*clear_time):
                return wait_line
    return None


def meeting_clearance(actor, path):
    """Verify both side margins for directly observed traffic on a parallel course."""
    shape = actor["footprint"]
    x, z = actor["at"]
    if (
        actor["kind"] not in ("car", "truck", "bus") or actor["ageS"] > 0.21
        or actor["relation"] == "crossing path" or actor.get("cycleAmbiguous") or not actor["forecast"]
        or abs(x) < 1.85 or not -1.6 < z < 7 or shape.get("cameraCount", 0) < 2
        or shape.get("boxIoU", 0) < 0.70
    ):
        return False
    vx, vz = np.subtract(actor["forecast"][0], actor["at"])
    if abs(vx) > 0.25 + 0.20 * abs(vz):
        return False
    if shape["axisDeg"] is None:
        return False
    yaw = abs((shape["axisDeg"] + 90) % 180 - 90)
    if vz >= -0.9 and (abs(vx) > .28 or yaw > 12):
        return False
    if x > 0 and (yaw > 10 or abs(vx) > .35 or shape["center"][0] < 2.45):
        return False
    # Test the current pose and the interval between quarter-second forecasts.
    # Widen the moving ego on both sides, in addition to prediction uncertainty.
    sweep = [(0.0, 0.0, 0.0, 0.0)]
    for pose in path:
        sweep.extend([tuple((p + q) / 2 for p, q in zip(sweep[-1], pose)), pose])
    return forecast_intersection(sweep, [actor], side_margin=0.55) is None


def visible_flanks(path, actors, grid):
    """Check a walking-speed pass against visible pavement and a stationary near face."""
    # The front bumper is 2.33 m from the vehicle origin. The first visible
    # strip begins beyond the cameras' near blind area.
    for _, x, z, heading in path:
        nose_x = x + 2.33 * math.sin(heading)
        nose_z = max(2.8, z + 2.33 * math.cos(heading))
        # Check both tire tracks. Full body overhang is checked against the
        # measured flank below, independently of the 30 cm raster boundary.
        if any(cell_at(grid, nose_x + dx, nose_z) not in GROUND for dx in (-0.78, -0.39, 0, 0.39, 0.78)):
            return set()
    confirmed = set()
    for a in actors:
        if a["kind"] not in ("car", "truck", "bus") or a["ageS"] > 0.21 or not a["forecast"]:
            continue
        side, ahead = a["at"]
        if not (1.2 < abs(side) < 4.5 and -2.0 < ahead < 7.0):
            continue
        dx = a["forecast"][0][0] - side
        dz = a["forecast"][0][1] - ahead
        if math.hypot(dx, dz) > 0.35 or a["relation"] == "crossing path":
            continue
        # Account for the ego's full rotated width, lateral motion of the
        # measured face and a 20 cm side margin over the entire proposal.
        if all(
            math.copysign(1, side) * (side + dx * t - x)
            > abs(math.cos(h)) * 0.99 + abs(math.sin(h)) * 2.33 + 0.20
            for t, x, _, h in path
        ):
            confirmed.add(a["id"])
    return confirmed


def opening_rear_clearance(actor, path):
    """Certify a straight forward motion away from an already overlapping rear estimate."""
    shape = actor["footprint"]
    if (
        actor["kind"] not in ("car", "truck", "bus") or actor["ageS"] > 0.21
        or (len(actor["views"]) < 2 and (
            actor.get("stationaryObservedS", 0) < 0.8 or shape.get("boxIoU", 0) < 0.65
        ))
        or not actor["forecast"] or shape["axisDeg"] is None
        or actor["at"][1] >= -1.0 or shape["center"][1] >= -0.6
    ):
        return False
    vx, vz = np.subtract(actor["forecast"][0], actor["at"])
    if math.hypot(vx, vz) > 0.45:
        return False
    cx, cz = shape["center"]
    angle = math.radians(shape["axisDeg"])
    sn, cs = math.sin(angle), math.cos(angle)
    half_l, half_w = shape["lengthM"] / 2, shape["widthM"] / 2
    if cz + abs(cs) * half_l + abs(sn) * half_w > 1.3:
        return False

    def gap(x, z):
        return max(
            abs(x) - 0.99 - abs(cs) * half_w - abs(sn) * half_l,
            abs(z) - 2.33 - abs(sn) * half_w - abs(cs) * half_l,
            abs(cs * x - sn * z) - half_w - abs(cs) * 0.99 - abs(sn) * 2.33,
            abs(sn * x + cs * z) - half_l - abs(sn) * 0.99 - abs(cs) * 2.33,
        )

    initial = gap(cx, cz)
    if initial > 0.10:
        return False
    previous_gap, previous_z = initial, cz
    for t, x, z, heading in path:
        dz = cz + vz * t - z
        clearance = gap(cx + vx * t - x, dz)
        if abs(x) > 0.001 or abs(heading) > 0.001 or clearance < previous_gap - 0.005 or dz > previous_z + 0.005:
            return False
        previous_gap, previous_z = clearance, dz
    return previous_z < cz - 0.3


def inferred_width(shape, motion):
    # Tracked displacement can outlive the heading estimate. The broad and
    # narrow tests must enclose the same unknown orientation.
    return math.hypot(shape["lengthM"], shape["widthM"]) if motion else shape["widthM"]


def forecast_intersection(path, actors, *, rear_approaches=None, side_margin=0.0):
    """Test a sequence of oriented ego footprints and time-aligned road-user predictions."""
    if any(a.get("sideCameraFootprint") for a in actors):
        # Retain the original side-camera sweep as well as the joint pose.
        actors = [*actors, *({**a, "footprint": a["sideCameraFootprint"]}
                             for a in actors if a.get("sideCameraFootprint"))]
    if any(a.get("unimpededForecast") for a in actors):
        actors = [*actors, *({**a, "forecast": a["unimpededForecast"], "motionQuarterSeconds": None}
                              for a in actors if a.get("unimpededForecast"))]
    # An oriented body fits inside the sum of its half-extents. Inflating
    # both ego half-extents by uncertainty covers the allowance on every
    # separating axis. For an unknown heading the original check expands
    # each ego axis by half the actor width. Cull only outside those bounds.
    candidates = []
    for actor in actors:
        shape = actor["footprint"]
        width = shape["widthM"]
        reach = (inferred_width(shape, actor.get("motionQuarterSeconds"))
                 if shape["axisDeg"] is None else .5 * (width + shape["lengthM"]))
        vx = vz = 0.
        if actor["forecast"]:
            px, pz = actor["forecast"][0]
            vx, vz = px - actor["at"][0], pz - actor["at"][1]
        candidates.append((actor, 2.33 + .99 + side_margin + reach, vx, vz))
    previous_t, previous_x, previous_z = 0.0, 0.0, 0.0
    for t, x, z, heading in path:
        for a, reach, vx, vz in candidates:
            if rear_approaches is not None and a["id"] in rear_approaches:
                continue
            shape = a["footprint"]
            ax, az = shape["center"]
            angle_deg = shape["axisDeg"]
            motion = a.get("motionQuarterSeconds")
            if motion:
                pos = min(len(motion), t * 4)
                index = max(0, math.ceil(pos) - 1)
                previous = motion[index - 1] if index else (0, 0, 0)
                dx, dz, turn = (p + (q - p) * (pos - index) for p, q in zip(previous, motion[index]))
                ax += dx
                az += dz
                if angle_deg is not None:
                    angle_deg += turn
            elif a["forecast"]:
                ax += vx * t
                az += vz * t
            uncertainty = min(0.48, 0.09 * t + 0.3 * a["ageS"]) + a.get("poseAllowanceM", 0.)
            if max(abs(ax - x), abs(az - z)) > reach + 2 * uncertainty + 1.e-6:
                continue
            delta = np.array([ax - x, az - z])
            right = np.array([math.cos(heading), -math.sin(heading)])
            forward = np.array([math.sin(heading), math.cos(heading)])
            if angle_deg is None:
                rad = 0.5 * inferred_width(shape, motion) + uncertainty
                overlaps = abs(delta @ right) < 0.99 + side_margin + rad and abs(delta @ forward) < 2.33 + rad
            else:
                angle = math.radians(angle_deg)
                long = np.array([math.sin(angle), math.cos(angle)])
                side = np.array([long[1], -long[0]])
                # Separating-axis test for the oriented body and the ego footprint.
                overlaps = all(
                    abs(delta @ n)
                    <= abs(right @ n) * (0.99 + side_margin)
                    + abs(forward @ n) * 2.33
                    + abs(long @ n) * shape["lengthM"] / 2
                    + abs(side @ n) * shape["widthM"] / 2
                    + uncertainty
                    for n in (right, forward, long, side)
                )
            if overlaps:
                if (
                    rear_approaches is not None
                    and a["kind"] in ("car", "truck", "bus")
                    and shape["center"][1] + math.hypot(shape["lengthM"], shape["widthM"]) / 2 < -2.33
                    and not motion and a["forecast"] and vz > 0 and abs(vx) < 0.5 + 0.18 * vz
                    and abs(x) < 0.55 and abs(heading) < 0.16
                    and (
                        delta @ forward < -1.65
                        or (
                            shape["center"][1] + vz * previous_t - previous_z < -2.33
                            and (
                                abs(shape["center"][0] + vx * previous_t - previous_x) < 1.9
                                or (abs(shape["center"][0]) < 1.9 and shape["center"][0] * vx >= 0)
                            )
                        )
                    )
                ):
                    # On a straight lane a faster follower catching the rear
                    # bumper cannot be avoided by braking in front of it. Keep
                    # checking front and side traffic, including on lane changes.
                    rear_approaches.add(a["id"])
                    continue
                return {"actor": a["id"], "timeS": round(t, 1), "relation": a["relation"]}
        previous_t, previous_x, previous_z = t, x, z
    return None


def turn_past_queue(vision, actors, preview, apex, speed, rack):
    """Test whether a stationary windshield lead lies outside the actual turn."""
    if not vision["rangeSources"] or set(vision["rangeSources"]) - {"frontMain", "frontWide"}:
        return False
    main, wide = vision["mainLead"], vision["wideLead"]
    # A long box across the tops of two cars can be classified as a
    # nearer bus from width alone. Require a closer contact patch beneath
    # that box and the same fitted vehicle in both windshield cameras.
    if (main and wide and "trackId" not in main and "trackId" in wide
            and main["kind"] in ("bus", "truck") and wide["confidence"] > main["confidence"]):
        left, top, width, height = main["imageBox"]
        for obj in vision["objects"]:
            if obj.get("trackId") != wide["trackId"] or not obj["inPath"]:
                continue
            x, y, w, h = obj["imageBox"]
            overlap = min(left + width, x + w) - max(left, x)
            if overlap >= .85 * w and y < top + height < y + .6 * h and y + h > top + height + 10:
                main = obj
                break
    leads = [obj for obj in (main, wide) if obj]
    ids = {obj.get("trackId") for obj in leads}
    if len(ids) != 1 or None in ids:
        return False
    lead = next((a for a in actors if a["id"] in ids), None)
    if (not lead or lead["kind"] not in ("car", "truck", "bus") or lead["ageS"] > .05
            or lead["relation"] not in ("alongside left", "alongside right")
            or lead.get("stationaryObservedS", 0) < .8 or not lead["forecast"]
            or math.dist(lead["at"], lead["forecast"][0]) > .3):
        return False
    body = lead["footprint"]
    if body.get("cameraCount", 0) < 2 or body.get("boxIoU", 0) < .75 or body["axisDeg"] is None:
        return False
    # Trace the rack-limited turn beyond the short control horizon. A lead
    # still ahead of the exit or overlapping any part of the arc stays binding.
    pose = (0., 0., 0., rack)
    path = []
    for i in range(40):
        nxt = min(1., speed + DRIVE_ACCEL * .2)
        pose = roll_forward(pose, preview, speed, (speed+nxt)*.1, .2, apex_ahead=apex)
        speed = nxt
        path.append((min(3., (i+1)*.2), *pose[:3]))
    x, z, angle, _ = pose
    dx, dz = body["center"][0]-x, body["center"][1]-z
    return (dx*math.sin(angle) + dz*math.cos(angle) < 0
            and forecast_intersection(path, [lead], side_margin=.20) is None)


class TrajectoryPlanner:
    def __init__(self):
        self.arc_model = None
        self.oblique_gain = None
        self.optical_gain = None
        self.scale_gain = None
        self.scale_traces = {}
        self.optical_traces = {}
        self.depth_gain = None
        self.flank_model = None
        self.opening_reserve = None
        self.opening_history = []
        self.opening_starts = {}
        self.curvature_gain = None
        self.outer_gain = None
        self.reserve_gain = None
        self.short_approach = None
        self.meeting_model = None
        self.cut_in = None
        self.approaches = {}
        self.parallel_clearance = None
        self.trailing_gain = None
        self.lane_side = 0
        self.compare_visible_lanes = False
        self.checked_upstream_return = False
        self.registered_rear_divider = False
        self.staged_offers = set()
        self.return_bar = None
        self.entry_reserve = None
        self.rolling_return = False
        self.change_from = None
        self.slow_lead_since = None
        self.lane_change_time = -1000.0
        self.lane_changes = {}
        self.clear_passes = {}
        self.blocked_since = None
        self.retreat_station = None
        self.last_retreat = -1000.0
        self.last_retreat_station = None
        self.last_rear_corner = -1000.0
        self.tight_flank = {}
        self.sightline = None
        self.meeting_offset = 0.
        self.passing_limit = None
        self.passage_since = None
        self.last_passage = -1000.0
        self.paint_anchor = None
        self.inbound = None
        self.left_yield = None

    def state(self):
        return dict(
            **({"rollingReturn": True} if self.rolling_return else {}),
            **({"returnBarM": self.return_bar} if self.return_bar is not None else {}),
            laneSide=self.lane_side,
            changeFrom=self.change_from,
            clearPasses=dict(self.clear_passes),
            **({"meetingHistory": self.approaches} if self.meeting_model or self.cut_in else {}),
            **({"scaleTraces": self.scale_traces} if self.scale_gain else {}),
            **({"opticalTraces": self.optical_traces} if self.optical_gain else {}),
            **({"openingStarts": self.opening_starts} if self.opening_starts else {}),
            **({"openingHistory": self.opening_history} if self.opening_history else {}),
            slowLeadSince=self.slow_lead_since,
            laneChangeTime=self.lane_change_time,
            blockedSince=self.blocked_since,
            retreatStation=self.retreat_station,
            lastRetreat=self.last_retreat,
            lastRetreatStation=self.last_retreat_station,
            lastRearCorner=self.last_rear_corner,
            tightFlank=dict(self.tight_flank),
            **({"sightline": self.sightline} if self.sightline else {}),
            meetingOffsetM=self.meeting_offset,
            passingLimit=self.passing_limit,
            passageSince=self.passage_since,
            lastPassage=self.last_passage,
            **({"paintAnchor": self.paint_anchor} if self.paint_anchor else {}),
            **({"inbound": self.inbound} if self.inbound else {}),
            **({"leftYield": self.left_yield} if self.left_yield else {}),
        )

    def restore(self, data):
        self.return_bar=data.get("returnBarM")
        self.rolling_return=data.get("rollingReturn", False)
        self.lane_side = data.get("laneSide", 0)
        self.change_from = data.get("changeFrom")
        self.clear_passes = data.get("clearPasses", {})
        self.approaches = data.get("meetingHistory", {})
        self.scale_traces = data.get("scaleTraces", {})
        self.optical_traces = data.get("opticalTraces", {})
        self.opening_starts = data.get("openingStarts", {})
        self.opening_history = data.get("openingHistory", [])
        self.slow_lead_since = data.get("slowLeadSince")
        self.lane_change_time = data.get("laneChangeTime", -1000.0)
        self.blocked_since = data["blockedSince"]
        self.retreat_station = data["retreatStation"]
        self.last_retreat = data["lastRetreat"]
        self.last_retreat_station = data.get("lastRetreatStation")
        self.last_rear_corner = data.get("lastRearCorner", -1000.0)
        self.tight_flank = data.get("tightFlank", {})
        self.sightline = data.get("sightline")
        self.meeting_offset = data.get("meetingOffsetM", 0.)
        self.passing_limit = data.get("passingLimit")
        self.left_yield = data.get("leftYield")
        self.inbound = data.get("inbound")
        self.passage_since = data.get("passageSince")
        self.last_passage = data.get("lastPassage", -1000.0)
        self.paint_anchor = data.get("paintAnchor")

    def aligned_lane(self, route, junction, vectors, street, now):
        observed = junction_lane_alignment(route, junction, vectors)
        if observed:
            self.paint_anchor = dict(**observed, x=route.x, z=route.z, heading=route.heading, street=street, time=now)
            return observed
        anchor = self.paint_anchor
        if anchor is None:
            return None
        distance = math.hypot(route.x - anchor["x"], route.z - anchor["z"])
        yaw = route.heading - anchor["heading"]
        if distance >= 18 or street != anchor["street"] or math.cos(yaw) < 0.85:
            self.paint_anchor = None
            return None
        # A bus hiding the stripe does not move the painted road. Transport
        # its surveyed lateral offset with the IMU, fading beyond the local view.
        scale = math.cos(yaw) * min(1.0, (18 - distance) / 6)
        return dict(rightM=round(anchor["rightM"] * scale, 2), views=anchor["views"],
                    travelSincePaintM=round(distance, 2), ageS=round(now - anchor["time"], 2))

    def plan(self, raw, route, grid, crossing, edges, now, queue_hold, vectors, *, through_target=None,
             preview_gain=None, first_response=None):
        vehicle, vision, surround = raw["vehicle"], raw["vision"], raw["surround"]
        nav = raw["routeEstimate"]
        speed = vehicle["wheelSpeedMps"]
        options = vectors.get("laneOptions", [])
        junction = mapped_junction(route, grid)
        alignment = self.aligned_lane(route, junction, vectors, nav["street"], now)
        lane = lane_corridor(grid, route, speed, vectors["boundaries"], lane_options=options, alignment=alignment)
        bias = lane_offset(options, self.lane_side, 6)
        if bias is None:
            self.lane_side, bias = 0, 0.0
            self.change_from = None
        route_center = path_axes(lane, 0)[0]
        if abs(route_center + bias) < 0.55:
            self.change_from = None
        travel_lane = lane_corridor(grid, route, speed, vectors["boundaries"], bias) if bias else lane
        anchored = []
        if self.outer_gain and bias and self.change_from is None:
            from .outer_lane import center_lane
            anchored = center_lane(travel_lane, vectors["boundaries"], bias, self.outer_gain)
        apex_ahead = next((start - route.station for start, _, end in route.sharp_turns
                           if start - 18 <= route.station <= end + 6), None)
        turn_lane = None
        if apex_ahead is not None:
            turn_lane = lane_corridor(grid, route, speed, vectors["boundaries"], bias, options,
                                      stations=(-2, 0, 2, 4, 6, 8, 10, 12, 15, 20, 25))
        lane_end = route.lane_end_ahead(self.lane_side) if self.lane_side else None
        # Use the street's travel speed so a slowdown in a queue does not
        # make the upcoming merge disappear from the driver's preview.
        if lane_end is not None and lane_end > 25 + 12 * max(7.0, nav["limitMph"] * MPS_PER_MPH):
            lane_end = None
        # A mapped lane-count change identifies the end of the lane, while
        # its usable width runs out upstream. Leave a merge pocket before it.
        taper_line = lane_end - 25.0 if lane_end is not None else None
        hazard = surround["cornerHazard"]
        # When a close car disappears from the windshield into a clipped
        # side view, a new track ID or a clear road ahead does not restore
        # clearance. Hold the measured side through short camera dropouts.
        if (hazard and speed <= 2.5 and hazard["kind"] in ("car", "truck", "bus")
                and hazard["clearanceM"] <= .12):
            self.tight_flank[hazard["side"]] = (now, route.station)
        self.tight_flank = {k: v for k, v in self.tight_flank.items()
                            if now - v[0] < 1.8 and abs(route.station - v[1]) < 2.5}
        occluded_sides = surround.get("occludedSides", {})
        measured_edges = {side: v.get("stereoWall") or v.get("observedMargin") for side, v in occluded_sides.items()
                          if "stereoWall" in v or "observedMargin" in v}
        divider = () if crossing or (junction and abs(junction["distanceM"]) < 23) else opposing_divider(
            travel_lane, vectors["boundaries"]
        )
        corridor = opposing_divider(travel_lane, vectors["boundaries"], require_paint=False) if divider else ()
        actors = relate_tracks(surround["tracks"], travel_lane, crossing, vehicle, hazard, edges, divider, corridor)
        junction_zone = bool(crossing or (junction and abs(junction["distanceM"]) < 23))
        forecast_traffic(actors, travel_lane, junction_zone, speed)
        predict_oncoming(actors, travel_lane, junction_zone)
        predict_tracks(actors, travel_lane, junction_zone)
        if (self.arc_model is not None and speed >= 0 and not junction_zone and not self.lane_side
                and self.change_from is None and apex_ahead is None and not hazard):
            from .approaching_arc import update
            update(self.arc_model, actors, travel_lane, speed)
        if self.depth_gain and speed >= .5 and not junction_zone and not hazard:
            from .depth_rate import update
            update(self.depth_gain, actors, travel_lane, vision["frontGapM"])
        if self.oblique_gain and speed > 2 and not junction_zone and not hazard:
            from .oblique_motion import update
            update(self.oblique_gain, actors, travel_lane)
        if self.scale_gain:
            from . import scale_motion
            self.scale_traces = scale_motion.history(self.scale_traces, now, surround["tracks"], vehicle)
        if self.optical_gain:
            from . import optical_approach
            self.optical_traces = optical_approach.history(self.optical_traces, now, speed, surround["tracks"])
            if not (junction_zone or hazard or self.lane_side or self.change_from is not None
                    or apex_ahead is not None) and speed >= 2:
                optical_approach.update(self.optical_gain, actors, travel_lane, self.optical_traces)
        if junction and abs(junction["distanceM"]) < 23:
            forecast_crossing_queues(actors)

        if (self.flank_model is not None and not (hazard or turn_lane or self.lane_side)
                and self.change_from is None):
            from .flank_fusion import update
            update(self.flank_model, actors, surround["tracks"], speed, vision["frontGapM"])

        if self.meeting_model or self.cut_in:
            from . import meeting_history
            self.approaches = meeting_history.history(self.approaches, actors, vehicle, round(now * 60))

        # Centre tracking leaves little space to meet an approaching truck
        # on a two-way road. Settle slightly right inside a verified lane.
        # Keep the perception frame and both physical lane edges unchanged.
        two_way = any(start + 4 < route.station < end - 16 for start, end, _ in route.median_runs)
        meeting_room = bool(two_way and speed > 3. and not junction_zone and not hazard
                            and not occluded_sides and not turn_lane and not self.lane_side
                            and self.change_from is None and not self.tight_flank)
        if meeting_room:
            for actor in actors:
                ax, az = actor["footprint"]["center"]
                if -5 < az < 35 and .9 < ax - path_axes(travel_lane, az)[0] < 4.5:
                    meeting_room = False
                    break
        room = 0.
        if meeting_room:
            for z in (3, 6, 9, 12):
                x, left, right = path_axes(travel_lane, z)
                if right - x < 1.38 or cell_at(grid, x + 1.1, z) not in GROUND:
                    break
            else:
                room = min(.30, min(r - x - 1.18 for x, z, _, r, *_ in travel_lane if z < 16))
        self.meeting_offset = round(max(0., self.meeting_offset + max(-.055, min(.035, room-self.meeting_offset))), 3)
        if hazard or occluded_sides or self.tight_flank or turn_lane or self.change_from is not None:
            self.meeting_offset = 0.
        block = next((a for a in actors if hazard and a["id"] == hazard["id"]), None)
        intersection = junction if junction and junction["kind"] == "intersection" else None
        light = vision["signal"]
        from .signal_sightline import sightline, in_lane
        clear_sight = (self.outer_gain and bias and self.change_from is None and speed >= 0
                       and not (hazard or occluded_sides or self.tight_flank or turn_lane)
                       and not any(a["kind"] in ("bicycle", "motorcycle", "pedestrian")
                                   and 0 < -math.copysign(1, bias)*a["at"][0] < 3.5
                                   and -5 < a["at"][1] < 12 for a in actors))
        self.sightline = sightline(self.sightline, light, bias, clear_sight, now)
        line = light.get("stopLineM", light["mappedLineM"])
        controlled = line is not None and line <= 65 and not light["committed"]
        stop_required = controlled and light["aspect"] != "green" and not light.get("continueOnAmber")
        crossing_line = (
            crossing["nearM"] if crossing and any(crossing_priority(a, travel_lane, crossing) for a in actors)
            else None
        )
        # A transverse stripe can project beyond the mapped bar, especially
        # on a grade. Stop at the nearer estimate while the light requires it.
        allowance = 0.8 if light.get("lineSource") == "pre-trip map" else 0.0
        stop_line = line - allowance if stop_required else None
        if stop_required and light["mappedLineM"] is not None:
            stop_line = min(stop_line, light["mappedLineM"])
        crossing_first = crossing_line is not None and (stop_line is None or crossing_line < stop_line)
        if crossing_first:
            stop_line = crossing_line
        pitch = next((p["pitch"] for p in options if p["range"][0] <= 0 <= p["range"][1]), 3.2)
        junction_line = occupied_junction(intersection, travel_lane, actors, pitch)
        wait_line = left_turn_gap(intersection, nav["nextTurn"], nav["street"], actors, pitch, speed)
        if wait_line is not None:
            self.left_yield = (now, route.station + wait_line)
        elif self.left_yield and now-self.left_yield[0] < 1.0:
            wait_line = self.left_yield[1] - route.station
        else:
            self.left_yield = None
        left_first = wait_line is not None and (junction_line is None or wait_line < junction_line)
        if left_first:
            junction_line = wait_line
        junction_first = junction_line is not None and (stop_line is None or junction_line < stop_line)
        if junction_first:
            stop_line = junction_line
        conflict = block is not None and abs(speed) < 0.35
        if conflict and self.blocked_since is None:
            self.blocked_since = now
        if not conflict:
            self.blocked_since = None
        wait = 0 if self.blocked_since is None else now - self.blocked_since
        gap = vision["frontGapM"]
        closing = vision["closingMps"]
        lead_speed = max(0, speed - closing) if closing is not None else 0.0
        cap = max(0, nav["curveSpeedMph"] * MPS_PER_MPH)
        from .merge_approach import update as merge_update
        self.inbound, inbound = merge_update(self.inbound, intersection, actors, speed, now, route.station)
        if inbound:
            cap = min(cap, max(0., speed - inbound["decelMps2"]/1.2))
        # A faster vehicle drawing level in a neighbouring freeway lane
        # can turn into our stopping distance before its nose appears in
        # the windshield. Give it room early using the side cameras.
        if self.passing_limit and now >= self.passing_limit[0]:
            self.passing_limit = None
        if (not self.passing_limit and speed > 12 and nav["limitMph"] >= 40
                and not junction_zone and self.change_from is None):
            for track in surround["tracks"]:
                if (track["kind"] not in ("car", "bus", "truck") or track["ageS"] > .05
                        or track.get("cycleAmbiguous") or not track.get("body")
                        or (track.get("relativeForwardMps") or 0) < 2.5):
                    continue
                body = track["body"]
                x, z = body["center"]
                if (2.6 < abs(x) < 5.25 and -7 < z < .8 and body.get("axisDeg") is not None
                        and abs(math.sin(math.radians(body["axisDeg"]))) < .38
                        and any("pillar" in v or "repeater" in v for v in track["views"])):
                    self.passing_limit = (now + 2.2, speed - 3.)
                    break
        if self.passing_limit:
            cap = min(cap, self.passing_limit[1])
        from .pass_encroachment import reserve as passing_reserve
        encroachment = passing_reserve(surround["tracks"], travel_lane, speed)
        if junction_zone:
            from .side_brake import braking
            for track in surround["tracks"]:
                slowing = braking(track, speed)
                if slowing and (not encroachment or slowing["decelMps2"] > encroachment["decelMps2"]):
                    encroachment = slowing
        if encroachment:
            cap = min(cap, max(0., speed - encroachment["decelMps2"]/1.2))
        closing_corner = None
        if self.cut_in and not self.lane_side and self.change_from is None:
            from .cut_in import predict
            closing_corner = predict(self.cut_in, actors, travel_lane, self.approaches, speed, cap)
            if closing_corner:
                cap = min(cap, closing_corner["ceilingMps"])
        safe = following_target(cap, max(0, speed), lead_speed, gap) if gap is not None else cap
        # A first exposure has no range rate. Start slowing while the
        # second view arrives if a complete stop behind a *stationary*
        # obstacle is still feasible after two sensor updates. Keep the
        # original range and continue collision checking the whole path.
        first_view = (vision.get("rangeAcquired") and speed > 4.
                      and gap > 2.7 + .5*speed + speed**2 / (2*5.2))
        opening = vision.get("openingTrace") and safe < speed + .5
        approach = ((first_view or opening) and not block and stop_line is None
                    and not occluded_sides and not crossing and not junction_zone
                    and not vision.get("rearBrakeFaces") and not vision.get("trackedRearPanel"))
        if approach:
            # Keep braking for a new close range even if short-term clearance
            # is likely. No projected motion is added to the measured body.
            safe = min(cap, max(safe, speed - (.35 if opening else .75)))
        rule = None
        if stop_line is not None:
            signal_cap = stop_speed(stop_line, speed)
            if signal_cap <= safe:
                safe = signal_cap
                rule = (
                    "wait for opposing traffic before turning left" if junction_first and left_first else
                    "keep blocked junction clear" if junction_first else
                    "yield at crosswalk" if crossing_first else "stop at " + light["aspect"] + " signal"
                    if light["associated"]
                    else "approach mapped stop line until signal is verified"
                )
        if queue_hold:
            safe = 0.0
        if block:
            rule = "yield to " + block["kind"] + " " + block["relation"]
        rear = [a for a in actors if -10 < a["at"][1] < 0 and abs(a["at"][0]) < 1.9]
        if any(-4.5 < a["at"][1] < 0 and abs(a["at"][0]) < 2.7 for a in actors):
            self.last_rear_corner = now
        rear_clear = all(
            a["at"][1] < -5 and a["forecast"] and all(z < -4.8 for _, z in a["forecast"][:2]) for a in rear
        )
        rear_road = np.mean(
            [cell_at(grid, x, z) in GROUND for x in (-0.85, 0, 0.85) for z in (-3.6, -4.2, -5.0)]
        )
        backed = abs(nav["stationM"] - self.retreat_station) if self.retreat_station is not None else 0.0
        reverse_room = max(0.0, 1.0 - backed)
        reverse_active = (
            self.retreat_station is not None
            and reverse_room > 0.04
            and now - self.last_retreat < 3
        )
        reverse_reason = (
            wait >= 5
            and now - self.last_retreat > 20
            and block
            and block["kind"] in ("car", "truck", "bus")
            and block["relation"] in ("blocking front left", "blocking front right")
            and block["forecast"]
            and math.dist(block["at"], block["forecast"][0]) < 1.0
            and (self.last_retreat_station is None or nav["stationM"] > self.last_retreat_station + 3)
            and not stop_required
        )
        opening_rates = {}
        checking_early = set()
        if self.opening_reserve:
            from .opening_lane import observe as observe_opening, precheck
            if 2 < speed <= 16 and not (crossing or bias):
                self.opening_history, opening_rates = observe_opening(
                    actors, travel_lane, speed, self.opening_history, now
                )
            else:
                self.opening_history = []
        self.lane_changes.clear()
        self.staged_offers.clear()
        # The same goal (stop at the bar) applies at 50 m and 5 m. Renaming
        # the distant approach "proceed" made D1 stop at the current position.
        forward_name = "approach_stop" if stop_required and not light["clearingIntersection"] else "proceed"
        if junction_first:
            forward_name = "approach_junction"
        elif crossing_first:
            forward_name = "approach_crosswalk"
        choices = [("yield", 0.0, 0.0), (forward_name, cap, 0.0), ("creep", min(1.25, cap), 0.0)]
        if self.change_from is None and abs(speed) <= 1.25 and any(
            opening_rear_clearance(a, [(1.0, 0, 0.8, 0)]) for a in actors
        ):
            choices.append(("clear_rear", min(1.1, cap), 0.0))
        if gap is not None:
            choices.append(("follow", safe, 0.0))
        if block:
            pace = min(1.1, cap)
            if vision.get("rearBrakeFaces") or vision.get("trackedRearPanel"):
                pace = min(pace, safe)
            for name, offset in (("ease_left", -0.42), ("ease_right", 0.42)):
                # A rider overtaking alongside is already within the side
                # clearance needed for this maneuver, even behind the front axle.
                if any(a["kind"] in ("bicycle", "motorcycle", "pedestrian")
                       and 0 < a["at"][0] * math.copysign(1, offset) < 2.8
                       and -5 < a["at"][1] < 5 for a in actors):
                    continue
                choices.append((name, pace, offset))
        upcoming = nav.get("nextTurn")
        close_to_turn = upcoming is not None and upcoming["distanceM"] < 55
        # Compare queues before slowing to a stop. The leader must be
        # visible and slower than the current road's free-flow speed.
        pace_limited = (gap is not None and 9 < gap < min(51., 20. + 3.*speed)
                        and speed > 2 and lead_speed < .88*cap and lead_speed < speed+1.
                        and vision["rangeObserved"] and not vision.get("provisionalRange")
                        and not (upcoming and upcoming["distanceM"] < 100))
        slow_lead = (pace_limited or (gap is not None and gap < 27 and lead_speed < 6 and speed < 10)) and any(
            a["kind"] in ("car", "truck", "bus") and a["ageS"] <= 0.21 and a["relation"] == "ahead in lane"
            for a in actors
        )
        if not slow_lead:
            self.slow_lead_since = None
        elif self.slow_lead_since is None:
            self.slow_lead_since = now
        need_gap = (self.slow_lead_since is not None
                    and now - self.slow_lead_since >= (.4 if pace_limited else 1.) - 1e-6)
        room_to_change = (
            not crossing
            and (line is None or line > 18)
            and (intersection is None or not -6 < intersection["distanceM"] < 18)
        )
        # Leave optional queue choice to the trained maneuver head. Every offered
        # change still needs legal paint, a rear gap, a swept body and stopping room.
        window = {}
        if (self.compare_visible_lanes and not need_gap and not self.lane_side and self.change_from is None
                and room_to_change and not (block or occluded_sides or self.tight_flank or turn_lane)
                and 1.4 < speed <= cap + 1.2 and not stop_required
                and (line is None or line > max(40., 3*speed + speed**2/(2*SERVICE_DECEL) + 4))
                and not (upcoming and upcoming["distanceM"] < 100)):
            window = observed_choices(lane, options, actors, speed, pitch)
        from .staged_return import available as staged_room
        staged = bool(self.checked_upstream_return and self.lane_side and self.change_from is None and not room_to_change
                      and taper_line is not None and -3<taper_line<8 and not (crossing or crossing_line is not None or occluded_sides or hazard or turn_lane or self.tight_flank)
                      and not (junction_first or crossing_first)
                      and staged_room(speed,route_center,line,intersection,light))
        self.staged_line=line
        if self.change_from is None:
            self.return_bar = None
            self.rolling_return = False
        # At the exit crossing of a signalized junction the receiving lane
        # can be the only paved way forward. Keep checking both tire tracks,
        # the rear gap and every swept actor for a walking-speed merge.
        clearing_taper = (
            taper_line is not None and light["clearingIntersection"] and
            crossing is not None and crossing_line is None and not occluded_sides and
            abs(speed) < 1.25 and (junction is None or junction["distanceM"] < -6) and
            not any(a["kind"] in ("pedestrian", "bicycle", "motorcycle") and
                    abs(a["at"][0]) < 7 and -3 < a["at"][1] < crossing["farM"] + 4 for a in actors)
        )
        if (
            room_to_change and self.change_from is None and not stop_required
            and "right" not in occluded_sides
            and meeting_traffic(travel_lane, actors, vectors.get("markings", []), speed)
        ):
            choices.append(("keep_right", min(6.0 if block else 11.0, cap * 0.8), 0.45))
        # Maintain pace through an open lane change instead of braking
        # into the path of a vehicle approaching from behind. Preserve
        # full receiving-lane and post-merge stopping-distance checks.
        merge_speed = min(cap, max(3.4, min(12., speed)))
        if self.change_from is not None:
            original = lane_offset(options, self.change_from, 22)
            if original is not None and abs(route_center + original) < abs(route_center + bias):
                self.lane_changes["abort_change"] = self.change_from
                choices.append(("abort_change", min(2.4, cap), 0.0))
        elif (room_to_change or clearing_taper or staged) and now - self.lane_change_time >= 6 and (
            staged or
            not stop_required or (taper_line is not None and line > 35 and not crossing)
            or (pace_limited and not crossing and line > max(40., 3*speed + speed**2/(2*SERVICE_DECEL) + 4))
        ):
            if self.lane_side:
                # A through lane remains a valid route after an overtake.
                # Returning merely because a timer expired can cut back into
                # the same queue even with kilometres until the next turn.
                sides = [0] if need_gap or close_to_turn or lane_end is not None else []
            else:
                sides = [-1, 1] if need_gap and not close_to_turn else list(window)
            for side in sides:
                shift = lane_offset(options, side, 22)
                if shift is None or abs(path_axes(lane, 0)[0] + shift) < 1.1:
                    continue
                # Only a short window of lane paint is in the local display.
                # Look up the usable length on the pre-trip itinerary, while
                # keeping the actual merge subject to live gap and paint checks.
                if side and (lane_offset(options, side, 30) is None
                             or (route.lane_end_ahead(side) or 0) < max(90., 11*speed)):
                    continue
                if side and speed > 2:
                    # The rear car needs reaction room if a merge slows
                    # us down. Use a speed-dependent gap before committing.
                    target_x = route_center + shift
                    if any(-max(8., 3. + speed) < a["at"][1] < 0.
                           and abs(a["at"][0] - target_x) < 2.35 for a in actors):
                        continue
                name = "change_right" if side > self.lane_side else "change_left"
                if side and (pace_limited or side in window):
                    if line is not None and 0 < line < 35:
                        continue
                    # Require a genuine longitudinal advantage, including
                    # bodies projecting into the receiving corridor on a bend.
                    leaders = [
                        a for a in actors
                        if 0 < a["at"][1] < min(38., (gap if gap is not None else 32.)+6)
                        and abs(a["at"][0]-path_axes(lane, a["at"][1])[0]-shift) < 2.15
                    ]
                    if leaders:
                        if not (self.opening_reserve and len(leaders) == 1 and pace_limited and not window
                                and precheck(leaders[0], opening_rates, self.opening_reserve, lane, shift, speed)):
                            continue
                        checking_early.add(name)
                self.lane_changes[name] = side
                if staged and side==0:self.staged_offers.add(name)
                entry_cap = 3.4 if name in self.staged_offers and self.entry_reserve is not None else 1.25
                choices.append((name, min(entry_cap, cap) if clearing_taper or name in self.staged_offers else merge_speed, 0.0))
        if reverse_reason or reverse_active:
            choices.append(("back_off", -min(0.5, 2.0 * reverse_room), 0.0))
        tracking_lane = travel_lane
        if (self.curvature_gain and 1 < speed < 18 and not (turn_lane or crossing or occluded_sides
                or self.meeting_offset or hazard or bias or self.tight_flank or (self.lane_changes.keys() - checking_early))
                and self.change_from is None):
            from .lane_curvature import regularize
            tracking_lane = regularize(travel_lane, self.curvature_gain, vehicle)
        proposals = []
        reduced_speed_found = False
        approach_reading = None
        for name, target, offset in choices:
            short_step = name == "short_approach"
            reserve = {"brake_reserve": .5, "brake_next": .25, "short_approach": .25}.get(name)
            if reserve:
                name = "slow_for_traffic"
            if name == "slow_for_traffic" and reduced_speed_found:
                continue
            reason = None
            collision = None
            meeting = False
            scale_estimate = None
            revised_meeting = None
            parallel_margin = None
            flanks = set()
            rear_approaches = set()
            reverse = name == "back_off"
            change = name in self.lane_changes
            aim = lane_offset(options, self.lane_changes[name], 22) if change else bias
            merge_adjustment = 0.0
            shifting_lane = change or self.change_from is not None
            approaching_taper = taper_line is not None and not change and not reverse
            path_stop = stop_line
            staged_active = name in self.staged_offers or self.return_bar is not None
            rolling = (name in self.staged_offers and self.entry_reserve is not None) or (
                self.rolling_return and name == "proceed" and self.return_bar is not None)
            receiving_limit = None
            if staged_active and not reverse:
                bar=(line if name in self.staged_offers else self.return_bar-route.station)-1.0
                path_stop=bar if path_stop is None else min(bar,path_stop)
                if rolling:
                    from .receiver_evidence import terminal_limit
                    tangent=math.atan2(path_axes(lane, 1)[0]-path_axes(lane,0)[0],1.)
                    receiving_limit=terminal_limit(bar+1.,speed,.2,tangent)
                    target=min(target,3.4,stop_speed(bar,speed),receiving_limit)
                else:
                    target=min(target,1.25,stop_speed(bar,speed))
            if approaching_taper and (path_stop is None or taper_line < path_stop):
                path_stop = taper_line
            # If an opaque flank hides the side gap, the normal lane-follow
            # correction may sweep a bumper towards it. Keep an independent
            # straight crawl when the rack is centred and the full car fits.
            straight_creep = (name == "creep" and bool(occluded_sides) and not shifting_lane
                              and abs(speed) <= 1.25 and abs(vehicle["rackDeg"]) <= 1.0)
            if shifting_lane and not reverse and name != "yield":
                # Check entry into a new lane. Recentering within a lane the
                # ego already occupies is still swept against every actor below.
                returning = name == "abort_change"
                entering = abs(route_center + aim) > (1.7 if returning else 1.2)
                if entering:
                    rear_divider = None
                    if self.registered_rear_divider and self.return_bar is not None and self.change_from in (-1,1) and aim==0 and name!="abort_change":
                        rear_divider=(vectors.get("markings",()),self.change_from)
                    reason = check_change(lane, aim, grid, actors, speed, forecast_intersection, forward_room=bool(staged_active and aim==0),rear_divider=rear_divider)
                    if reason == "protected lane boundary" and aim == 0 and offset == 0 and not returning:
                        merge_adjustment = inset_merge(lane, grid, actors, speed, forecast_intersection, forward_room=bool(staged_active))
                        if merge_adjustment:
                            reason = None
                target = min(target, merge_speed)
                if stop_line is not None or returning:
                    target = min(target, safe)
            elif name != "yield" and not reverse:
                longitudinal = safe
                if name == "proceed" and through_target is not None and path_stop is None and not queue_hold:
                    longitudinal = through_target
                target = min(target, longitudinal)
            if approaching_taper:
                target = min(target, stop_speed(taper_line, speed))
            walls = {}
            if occluded_sides and name != "yield":
                if name in (forward_name, "follow", "slow_for_traffic") and not shifting_lane and abs(speed) <= 3.5:
                    walls = measured_edges
                limit = min((wall["endM"] - 2.8) / 3 for wall in walls.values()) if walls else 1.15
                if len(walls) < len(occluded_sides):
                    limit = 1.15
                target = math.copysign(min(abs(target), limit, 3.0), target)

            view_shift = bool(self.sightline and self.sightline["offset"] and not
                              (offset or reverse or shifting_lane or straight_creep or change)
                              and name not in ("clear_rear", "yield") and abs(path_axes(travel_lane, 0)[0]) <= .8)

            def lateral(z):
                if name == "clear_rear" or straight_creep:
                    return 0.0
                if change:
                    return approach_x(lane, z, aim + offset + merge_adjustment, 3.4 if rolling else speed, lateral_limit=2.1 if rolling else 3.)
                if name == "keep_right":
                    return approach_x(travel_lane, z, offset, speed)
                if name in ("ease_left", "ease_right") and speed < 1.5 and (
                        "right" if offset < 0 else "left") in self.tight_flank:
                    # Aim for the free portion of the lane from the current
                    # bumper position. Do not steer back to the centre until
                    # the rear quarter has cleared the clipped vehicle.
                    center, left, right = path_axes(travel_lane, z)
                    aim_x = max(left + 1.09, min(right - 1.09, center + offset * 1.35))
                    return round(aim_x * min(1., max(0., z / 3.7)), 2)
                if shifting_lane or abs(path_axes(travel_lane, 0)[0]) > 0.8:
                    return approach_x(travel_lane, z, offset + merge_adjustment, 3.4 if rolling else speed, lateral_limit=2.1 if rolling else 3.)
                steering_lane = travel_lane if reverse or offset else tracking_lane
                center, left, right = path_axes(steering_lane, z)
                if view_shift:
                    center = in_lane(center, left, right, self.sightline["offset"])
                if not offset and self.meeting_offset and not reverse:
                    center += min(self.meeting_offset, max(0., right - 1.18 - center))
                return xy(center, offset, z)[0]

            path = []
            d = 0.0
            v = abs(speed)
            rolling_start = not reverse and not shifting_lane and abs(speed) <= 1.5
            pose = (0.0, 0.0, 0.0, vehicle["rackDeg"])
            preview = [[round(lateral(z), 2), z] for z in (0, 2, 4, 6, 9, 12, 16, 20, 25, 30)]
            turning = turn_lane is not None and not (reverse or shifting_lane or offset or straight_creep or name == "clear_rear")
            if turning:
                preview = [[x, z] for x, z, *_ in turn_lane]
                target = min(target, 3.4)
            # Straight-line following can latch onto the opposing queue
            # across a junction. Offer only a checked crawl through the arc.
            arc = (turning and name == "proceed" and queue_hold and light["clearingIntersection"]
                   and path_stop is None and not (block or occluded_sides)
                   and 0 <= speed <= 1.25 and gap is not None and gap > 1.5
                   and turn_past_queue(vision, actors, preview, apex_ahead, speed, vehicle["rackDeg"]))
            if arc:
                target = min(1., cap)
            pace = through_target is not None and name == "proceed"
            rolling_demand = (first_response if name == "proceed" and not (pace or turning or shifting_lane)
                              and path_stop is None and 0 <= speed < target else None)
            # Check the same approach response that the tracker will apply.
            response = (response_gain(self.reserve_gain, vehicle["longitudinalAccelMps2"])
                        if self.reserve_gain and
                        modulate_reserve(reserve, speed, round(target, 2), path_stop,
                                         continuous=continuous_support(self.reserve_gain)) else None)
            if self.trailing_gain and name == "proceed" and not (pace or turning or shifting_lane):
                from .trailing_response import eligible as following_response, smooth_gain
                smooth = isinstance(self.trailing_gain, tuple) and len(self.trailing_gain) in (5, 6)
                if following_response(raw, round(target, 2), path_stop,
                                      rule or crossing or block or occluded_sides or inbound or turn_lane,
                                      smooth=smooth):
                    measured = vehicle["longitudinalAccelMps2"]
                    response = (smooth_gain(self.trailing_gain, measured, speed, round(target, 2), vision)
                                if smooth else response_gain(self.trailing_gain, measured))
            if preview_gain is not None and name == forward_name and not (pace or turning or shifting_lane):
                response = preview_gain
            tempered = None
            if reserve == .5 and approach_reading:
                from .short_approach import settle
                tempered = settle(approach_reading, self.short_approach, speed, round(target, 2), response)
                if tempered is not None:
                    response = tempered
            for step in range(1, 13):
                dt = 0.25
                t = step * dt
                step_target = abs(target)
                if gap is not None and not reverse and not shifting_lane and not arc and not ((approach or pace) and step == 1):
                    future_gap = gap + lead_speed * (t - dt) - d
                    step_target = min(step_target, following_target(cap, v, lead_speed, future_gap))
                if path_stop is not None and not reverse:
                    step_target = min(step_target, stop_speed(path_stop - d, v), signal_speed_after_step(path_stop - d, v, dt))
                vnew = max(v - SERVICE_DECEL * dt, min(step_target, v + DRIVE_ACCEL * dt))
                if name == "slow_for_traffic" or pace or rolling or response is not None or rolling_demand is not None:
                    # The actual pedal controller eases off braking as it
                    # approaches the requested speed. Include this travel.
                    accel = pedal_acceleration(v, step_target, reserve_gain=response)
                    # D1 applies only the first command before fresh cameras.
                    # Subsequent steps return to the ordinary feedback controller.
                    if rolling_demand is not None and step == 1:
                        if rolling_demand > min(DRIVE_ACCEL, (step_target - v) / dt) + 1.e-6:
                            reason = "pedal response exceeds following envelope"
                        accel = rolling_demand
                    vnew = v + dt * accel
                    # Check a complete stop from the next observation when
                    # the half-second reserve does not fit. The executed
                    # command lasts 200 ms, shorter than either prefix.
                    if reserve and t > reserve:
                        vnew = max(0., v - 6.4 * dt)
                if rolling:
                    vnew = min(vnew,terminal_limit(bar+1.-d,v,dt,tangent-pose[2]))
                distance = (v + vnew) * dt / 2
                d += distance
                if rolling_start or turning or rolling:
                    # The lane line is a steering target. The first tyre movement
                    # starts at the observed car, including its current wheel angle.
                    start_heading = pose[2]
                    pose = roll_forward(pose, preview, v, distance, dt, apex_ahead=apex_ahead if turning else None)
                    if rolling and abs(pose[2]-start_heading)*vnew/dt>2.1:
                        reason = reason or "lateral acceleration during return"
                    x, z, heading, _ = pose
                else:
                    z = -min(reverse_room, d) if reverse else d
                    x = 0 if reverse else lateral(z)
                    heading = 0 if reverse else math.atan2(lateral(z + 0.5) - x, 0.5)
                v = vnew
                _, left, right = path_axes(travel_lane, z)
                path.append([t, x, z, heading])
                for side in (occluded_sides if name != "yield" else ()):
                    sign = 1 if side == "right" else -1
                    wall = walls.get(side)
                    if wall is None and abs(z) >= 4.5:
                        continue
                    # Keep both bumpers inboard of the measured edge paint.
                    # An unresolved clipped face retains the blind-side guard.
                    slope = wall["slope"] if wall else 0
                    bound = wall["paintM"] - 0.28 if wall else 1.05
                    sn, cs = math.sin(heading), math.cos(heading)
                    extent = 0.99 * abs(sign * cs + slope * sn) + 2.33 * abs(sign * sn - slope * cs)
                    # An ambiguous roadside has a measured free strip beside
                    # the bumpers, not a known wall plane. Keep the entire car
                    # inside this narrower limit while any of it is alongside.
                    if wall and "bodySideLimitM" in wall and z-2.33 < wall["observedSpanM"][1]:
                        if sign*x + .99*abs(cs) + 2.33*abs(sn) > wall["bodySideLimitM"]:
                            reason = "swept body exceeds observed side margin"
                    if sign * x - slope * z + extent > bound or (wall and z + 2.53 > wall["endM"]):
                        reason = "insufficient side clearance for steering"
                if name == "yield" or reverse:
                    continue
                nose = z + 2.33
                if path_stop is not None and nose > path_stop:
                    reason = ("lane ends before path clears" if approaching_taper and path_stop == taper_line else
                              "occupied junction" if junction_first else
                              "occupied crosswalk" if crossing_first else "brake before stop line")
                samples = [cell_at(grid, x + w, nose) for w in (-0.88, 0, 0.88)]
                if turning:
                    sn, cs = math.sin(heading), math.cos(heading)
                    samples = [cell_at(grid, x + 2.33*sn + w*cs, z + 2.33*cs - w*sn)
                               for w in (-0.88, 0, 0.88)]
                if walls and nose >= 2.8 and any(cell not in GROUND for cell in samples):
                    reason = reason or "pavement beside wall unverified"
                if name == "keep_right" or view_shift:
                    # Both bumpers must stay in this lane throughout the move.
                    for axle in (-2.33, 2.33):
                        cx = x + axle * math.sin(heading)
                        cz = z + axle * math.cos(heading)
                        _, edge_l, edge_r = path_axes(travel_lane, cz)
                        if cx - 1.04 < edge_l or cx + 1.04 > edge_r:
                            reason = reason or "in-lane meeting clearance unavailable"
                    if 2.8 <= nose <= 14 and any(cell not in GROUND for cell in samples):
                        reason = reason or ("in-lane tracks unverified" if view_shift else "right wheel tracks unverified")
                if straight_creep:
                    _, nose_left, nose_right = path_axes(travel_lane, nose)
                    _, tail_left, tail_right = path_axes(travel_lane, z - 2.33)
                    if min(-left, right, -nose_left, nose_right, -tail_left, tail_right) < 1.03:
                        reason = reason or "straight crawl leaves lane"
                    # The windshield cannot see the ground under the bumper.
                    # Verify both tire tracks from the first observable strip.
                    visible = [cell_at(grid, w, max(2.8, nose)) for w in (-0.88, 0, 0.88)]
                    if any(cell not in GROUND or cell == YELLOW for cell in visible):
                        reason = reason or "straight crawl lacks visible pavement"
                if WALK in samples or (YELLOW in samples and abs(offset) > 0.01):
                    reason = reason or "boundary in swept path"
                if (offset or name == "clear_rear") and (x - 0.98 < left or x + 0.98 > right):
                    reason = reason or "outside estimated lane"
            if name != "yield":
                relevant = (
                    [a for a in actors if a["at"][1] < 0 or any(z < 0 for _, z in a["forecast"])]
                    if reverse
                    else actors
                )
                if not reverse and not arc and 0 < target <= 1.25 and abs(speed) <= 1.25:
                    flanks = visible_flanks(path, relevant, grid)
                    relevant = [a for a in relevant if a["id"] not in flanks]
                if name == "clear_rear":
                    rear_flanks = {a["id"] for a in relevant if opening_rear_clearance(a, path)}
                    if not rear_flanks or any(
                        cell_at(grid, x, z) not in GROUND
                        for x in (-0.85, 0, 0.85) for z in (3, 4, 5, 6)
                    ):
                        reason = "straight clearance unverified"
                    flanks.update(rear_flanks)
                    relevant = [a for a in relevant if a["id"] not in rear_flanks]
                steady = not reverse and not shifting_lane and offset == 0
                occupied_path = path
                if shifting_lane and not reverse and v > 0:
                    # Reserve stopping distance beyond the final reachable
                    # pose against the last available traffic forecast.
                    stopping = v * v / (2 * SERVICE_DECEL)
                    steps = math.ceil(stopping / 0.3)
                    occupied_path = path.copy()
                    for step in range(1, steps + 1):
                        z = d + stopping * step / steps
                        x = lateral(z)
                        angle = math.atan2(lateral(z + 0.5) - x, 0.5)
                        occupied_path.append((path[-1][0], x, z, angle))
                collision = forecast_intersection(occupied_path, relevant, rear_approaches=rear_approaches if steady else None)
                if (collision and self.scale_gain and name == "proceed" and not reason
                        and speed >= 2 and target >= 1.25 and not (hazard or crossing or shifting_lane
                        or occluded_sides or self.tight_flank or queue_hold or path_stop is not None)):
                    scale_estimate = scale_motion.verify(
                        collision, actors, self.scale_traces, self.scale_gain, occupied_path, forecast_intersection
                    )
                    if scale_estimate:
                        collision = None
                if (collision and self.meeting_model and name == "proceed" and not reason
                        and not (crossing and isinstance(self.meeting_model, dict) and "edge" in self.meeting_model)
                        and speed >= 2 and target >= 1.25 and (gap is None or gap >= max(6, speed))
                        and not (shifting_lane or self.lane_side or path_stop is not None or queue_hold
                                 or turning or hazard or occluded_sides or self.tight_flank or inbound)):
                    revised_meeting = meeting_history.verify(
                        collision, actors, speed, travel_lane, self.approaches, junction_zone,
                        self.meeting_model, path, forecast_intersection
                    )
                    if revised_meeting:
                        collision = None
                if collision:
                    reason = "path occupied"
                if not reverse and block and block["id"] not in flanks and not reason:
                    corner_x, corner_z = block["at"]
                    enters_nose = abs(corner_x) < 1.40 and corner_z > 1.2
                    meeting = (
                        name in ("keep_right", "slow_for_traffic", forward_name)
                        and not hazard["crossing"] and meeting_clearance(block, path)
                    )
                    if (not meeting and self.parallel_clearance and name == "proceed"
                            and not (junction_zone or shifting_lane or self.lane_side or turning
                                     or occluded_sides or approaching_taper or path_stop is not None
                                     or queue_hold or self.tight_flank or inbound)):
                        from .parallel_clearance import confirm
                        parallel_margin = confirm(self.parallel_clearance, block, raw, path, forecast_intersection)
                        meeting = parallel_margin is not None
                    if not meeting and (target > 1.25 or enters_nose or block["relation"] == "crossing path"):
                        reason = "front corner occupied"
                if not reverse and self.tight_flank and speed <= 2.5:
                    for flank in self.tight_flank:
                        sign = 1 if flank == "right" else -1
                        # A shallow heading change sweeps the front corner
                        # toward the adjacent car even when the tire track
                        # stays within the lane. Only offer an opening path.
                        if any(sign * (x + 2.33 * math.sin(h)) > .005 for _, x, _, h in path[:6]):
                            reason = reason or "turn toward recently occupied corner"
                        if (hazard and hazard["side"] == flank and len(hazard["views"]) == 1
                                and "repeater" in hazard["views"][0]
                                and sign * (path[4][1] + 2.33 * math.sin(path[4][3])) > -.04):
                            reason = reason or "clipped flank needs an opening path"
                if not reverse and vision.get("pendingCornerClearance"):
                    reason = reason or "waiting for front corner clearance"
                if not reverse and target < 0.12:
                    reason = reason or rule or "standing queue"
                if nav["crossTrackM"] > 6 or nav["aheadM"] <= 0.1:
                    reason = "route localization uncertain"
                # Unseen space must not authorize a fast maneuver. Check the
                # near lane surface ahead, outside the vehicle's camera blind area.
                if not reverse and not reason:
                    support = [cell_at(grid, lateral(z), z) in GROUND for z in (4, 5, 6, 7, 8)]
                    if turning:
                        support = [cell_at(grid, px, pz) in GROUND for px, pz in preview[3:6]]
                    if sum(support) < 2 and (target > 1.25 or name != "creep"):
                        reason = "insufficient visible road"
                    if not any(support):
                        reason = "unseen path"
                if reverse:
                    queued = queue_hold and any(
                        a["relation"] == "ahead in lane" and 3 < a["at"][1] < 18 for a in actors
                    )
                    other_rear_risk = any(-5 < a["at"][1] < -0.5 and abs(a["at"][0]) < 2.0 for a in actors)
                    if rear_road < 0.65 or not rear_clear or other_rear_risk:
                        reason = "rear corridor unverified"
                    if now - self.last_rear_corner < 1.2:
                        reason = "rear corner clearance unverified"
                    if queued:
                        reason = "hold position in traffic queue"
                    if abs(speed) > 0.08 and vehicle["gear"] != "R":
                        reason = "brake before shifting"
                    if any(
                        a["kind"] in ("pedestrian", "bicycle")
                        and abs(a["at"][0]) < 3
                        and -9 < a["at"][1] < 2
                        for a in actors
                    ):
                        reason = "vulnerable road user near reverse path"
                    # Check the swept rear bumper, including a raster-cell
                    # margin. A crossing metres beyond the proposed stopping
                    # point does not occupy a bounded one-metre retreat.
                    if any(
                        cell_at(grid, x, z) == CROSSWALK
                        for x in np.arange(-1.14, 1.16, 0.15)
                        for z in np.arange(-2.33, -2.33 - reverse_room - 0.16, -0.15)
                    ):
                        reason = "crosswalk behind car"
            short_target = None
            if (self.short_approach and name == "proceed" and collision
                    and not (path_stop is not None or block or turning or shifting_lane or self.lane_side
                             or crossing_line is not None or occluded_sides or queue_hold or approaching_taper)
                    and not any(a["kind"] in ("pedestrian", "bicycle", "motorcycle") and
                                abs(a["at"][0]) < 6 and -2 < a["at"][1] < 35 for a in actors)):
                from .short_approach import evidence, proposal
                actor = next(a for a in actors if a["id"] == collision["actor"])
                # The public conflict serializes tenths (1.25 becomes 1.2).
                # Use the corresponding sample of the actual quarter-second sweep.
                sample = next(t for t, *_ in path if round(t, 1) == collision["timeS"])
                approach_reading = evidence(vehicle, vision, actor, sample, round(target, 2))
                short_target = proposal(approach_reading, self.short_approach)
            if (name == forward_name and collision and collision["timeS"] >= 1.25 and target > 1.25
                    and not (block or turning or crossing_line is not None or shifting_lane or occluded_sides or queue_hold)
                    and 0 <= speed <= 16. and not approaching_taper
                    and any(a["id"] == collision["actor"] and a["kind"] in ("car","truck","bus")
                            and not a.get("cycleAmbiguous") for a in actors)):
                # At a standing start a short roll may fit even if cruising
                # through the junction is unsafe. Never pass a required stop.
                # Check an accelerating approach before the coasting backup.
                # Both must reach zero within the same swept horizon.
                choices.append(("brake_reserve", min(target, speed + 1.8), 0.0))
                if short_target is not None:
                    choices.append(("short_approach", short_target, 0.0))
                choices.append(("brake_reserve", min(max(1.35, speed), target), 0.0))
                if speed > 2. and collision["timeS"] >= 1.5:
                    choices.append(("brake_next", min(target, speed - .55), 0.0))
            elif short_target is not None:
                choices.append(("short_approach", short_target, 0.0))
            if (name == "proceed" and collision and collision["timeS"] > 1 and target > 3.0
                    and not (block or crossing or controlled or shifting_lane or occluded_sides)):
                # A conflict at cruising speed need not require a full stop.
                # Test slower arrivals using the same pavement and actor checks.
                reachable = min(target, abs(speed) + 3 * DRIVE_ACCEL)
                choices.extend(("slow_for_traffic", reachable * fraction, 0.0)
                               for fraction in (0.8, 0.55, 0.35) if reachable * fraction > 1.6)
            if (name == "proceed" and reason == "front corner occupied" and target > 1.4
                    and not (crossing or controlled or shifting_lane or occluded_sides or hazard["crossing"])
                    and block["kind"] in ("car", "truck", "bus") and block["at"][0] < -1.85):
                # On a narrow bend the right tire cannot always move toward the
                # curb. Check the center of the lane at a reduced meeting speed.
                choices.append(("slow_for_traffic", min(3.4, target), 0.0))
            if name == "slow_for_traffic":
                if reason or (block and not meeting) or (reserve and v > .02):
                    continue
                reduced_speed_found = True
            indicator = "off"
            if shifting_lane:
                indicator = "right" if route_center + aim > 0 else "left"
            elif approaching_taper:
                indicator = "left" if self.lane_side > 0 else "right"
            proposals.append(
                dict(
                    name=name,
                    targetLaneSide=self.lane_changes.get(name, self.lane_side),
                    **({"receivingLimitMps":receiving_limit} if rolling else {}),
                    **({"receiverReserveM":self.entry_reserve} if rolling and name in self.staged_offers else {}),
                    **({"upstreamReturnBarM": round(line,2)} if name in self.staged_offers else {}),
                    indicator=indicator,
                    allowed=reason is None,
                    reason=reason,
                    conflict=collision,
                    verifiedFlanks=sorted(flanks),
                    approachingFromRear=sorted(rear_approaches),
                    **({"queuePreviewMps2": rolling_demand} if rolling_demand is not None else {}),
                    **({"scaleEstimate": scale_estimate} if scale_estimate else {}),
                    **({"meetingEstimate": revised_meeting} if revised_meeting else {}),
                    **({"parallelMarginM": parallel_margin} if parallel_margin is not None else {}),
                    **({"oncomingSideMarginM": 0.55} if meeting and name == "slow_for_traffic" else {}),
                    targetMps=round(target, 2),
                    **({"stopBeforeM": round(path_stop, 2)} if approaching_taper else {}),
                    path=[[0, 0], [0, -1]] if reverse else preview,
                    **({"turnApexAheadM": round(apex_ahead, 2)} if turning else {}),
                    **({"checkedTurnPastQueue": True} if arc else {}),
                    **({"brakeReserveAfterS": reserve} if reserve else {}),
                    **({"shortApproach": True} if short_step else {}),
                    **({"temperedApproach": True} if tempered is not None else {}),
                    **({"reserveGain": response} if response else {}),
                    **({"laneTraffic": window[self.lane_changes[name]]} if change and self.lane_changes[name] in window else {}),
                    **({"slowerLeadM": round(gap, 1)} if change and pace_limited and aim else {}),
                    timed=[[round(t, 2), round(x, 2), round(z, 2)] for t, x, z, _ in path],
                )
            )
        # A transient hole in side-camera coverage is not an overtaking
        # opportunity. Require three consecutive complete sweeps before
        # proposing an optional pass. Never delay a necessary return.
        clear = {}
        for proposal in proposals:
            if (proposal["allowed"] and proposal["name"].startswith("change_")
                    and proposal["targetLaneSide"] and speed > 2.):
                key = proposal["name"]
                clear[key] = self.clear_passes.get(key, now)
                if now - clear[key] < .4 - 1e-6:
                    proposal.update(allowed=False, reason="confirming adjacent gap")
        # A successful sweep may count toward confirmation. Never expose
        # the pass to D1 until it also clears the original pace filter.
        if self.opening_reserve:
            # Keep the reason we started checking until the first vote.
            # Re-measure both queues on that frame, including the leader
            # just as its distance crosses the normal slow-lead threshold.
            self.opening_starts = {
                key: (now if key in checking_early else self.opening_starts[key])
                for key in clear
                if key in checking_early or now - self.opening_starts.get(key, -10.) <= .6 + 1e-6
            }
            for p in proposals:
                if (not p["allowed"] or p["name"] not in self.opening_starts
                        or p["name"] in checking_early or not slow_lead or not vision["rangeObserved"]
                        or vision.get("provisionalRange")):
                    continue
                pair = observed_choices(lane, options, actors, speed, pitch).get(p["targetLaneSide"])
                if pair:
                    p["laneTraffic"] = pair
                    p["slowerLeadM"] = round(gap, 1)
        if checking_early:
            proposals = [p for p in proposals if p["name"] not in checking_early]
            for name in checking_early:
                self.lane_changes.pop(name)
        self.clear_passes = clear
        location = (
            junction["kind"]
            if junction and abs(junction["distanceM"]) < 13
            else "crosswalk approach"
            if crossing
            else "road segment"
        )
        blockers = [
            a
            for a in actors
            if a["relation"] in ("crossing path", "in crosswalk") or a["relation"].startswith("blocking")
        ]
        conflicts = [
            dict(
                actor=a["id"],
                relation=a["relation"],
                maneuvers=[
                    p["name"] for p in proposals if p["conflict"] and p["conflict"]["actor"] == a["id"]
                ],
            )
            for a in actors
            if a in blockers or any(p["conflict"] and p["conflict"]["actor"] == a["id"] for p in proposals)
        ]
        forward = next(p for p in proposals if p["name"] == forward_name)
        if forward["allowed"] and "parallelMarginM" in forward:
            rule = "parallel traffic beside left front corner"
        if not rule and forward["conflict"]:
            blocking_id = forward["conflict"]["actor"]
            road_user = next(a["kind"] for a in actors if a["id"] == blocking_id)
            rule = (f"slow for predicted {road_user} movement" if reduced_speed_found else
                    f"{road_user} conflicts with the forward path")
        if block and any(p["allowed"] and block["id"] in p["verifiedFlanks"] for p in proposals):
            rule = "visible lane space beside stationary vehicle"
        # The car-following envelope has already clamped longitudinal speed.
        # Present one label per distinct trajectory so the model does not split
        # its confidence across "proceed" and "follow" for the same motion.
        follow = next((p for p in proposals if p["name"] == "follow"), None)
        if follow and forward["allowed"] and follow["allowed"] and follow["timed"] == forward["timed"]:
            follow.update(allowed=False, reason="same trajectory as " + forward_name)
        # Creep is a visibility maneuver. On a verified, unconstrained lane
        # ask whether to proceed or yield; do not bias the policy toward 2.8 mph
        # simply because a crawl candidate was generated for collision checking.
        creep = next(p for p in proposals if p["name"] == "creep")
        if forward["allowed"] and creep["allowed"] and creep["timed"] == forward["timed"]:
            creep.update(allowed=False, reason="same trajectory as " + forward_name)
        if not (intersection or crossing or controlled or block) and forward["allowed"]:
            visible = sum(
                cell_at(grid, path_axes(travel_lane, z)[0], z) in GROUND for z in (4, 6, 8, 10, 12)
            )
            if visible >= 4 and creep["allowed"]:
                creep.update(allowed=False, reason="travel lane visible")
        # A corner alert can flicker while the same stationary side panel and
        # clear tire tracks remain visible. Remember repeated passage checks.
        # Once moving through it, keep describing it until the evidence ends.
        passage = any(p["allowed"] and p["verifiedFlanks"] and p["name"] in (
            "creep", "ease_left", "ease_right") for p in proposals)
        if now - self.last_passage > 1.0:
            self.passage_since = None
        established = self.passage_since is not None and now - self.passage_since >= 10
        if abs(speed) > .35 and not established:
            self.passage_since = None
        if passage:
            self.last_passage = now
            if self.passage_since is None and abs(speed) <= .35:
                self.passage_since = now
        passage_time = now - self.passage_since if passage and self.passage_since is not None else 0
        return dict(
            schema="westward.road-scene.v2",
            map=vectors,
            occludedSides=occluded_sides,
            road=nav["street"],
            location=location,
            lane=travel_lane,
            **({"openingChecks": sorted(checking_early & clear.keys())} if checking_early & clear.keys() else {}),
            **({"lanePaintAlignment": alignment} if alignment else {}),
            laneOffsetFromItineraryM=round(bias, 2),
            **({"steeringCenters": [r[0] for r in tracking_lane]} if tracking_lane != travel_lane else {}),
            **({"outerLaneAnchors": anchored} if anchored else {}),
            **({"sightline": self.sightline} if self.sightline else {}),
            **({"closingCorner": closing_corner} if closing_corner else {}),
            meetingOffsetM=self.meeting_offset,
            junction=junction,
            crosswalk=crossing,
            signal=light,
            stopPositionM=stop_line,
            **({"passingReserve": encroachment} if encroachment else {}),
            **({"inboundReserve": inbound} if inbound else {}),
            **({"yieldForLeftTurn": True} if junction_first and left_first else {}),
            **({"laneEndAheadM": round(lane_end, 1)} if lane_end is not None else {}),
            actors=actors,
            rule=rule,
            blockedForS=round(wait, 1),
            checkedPassageS=round(passage_time, 1),
            rearRoadSupport=round(float(rear_road), 2),
            conflicts=conflicts,
            plans=proposals,
        )

    def rank(self, allowed, answers, scene):
        """Apply the model's returned maneuver among paths that passed the guard."""
        if len(allowed) == 1 and "yield" in allowed:
            return "yield", {"yield": {"modelProbability": None, "score": None}}
        decision = answers["maneuver"]
        choice = decision["choice"]
        if choice not in allowed:
            raise ValueError(f"Model returned an unavailable maneuver: {choice}")
        scores = {}
        for name in allowed:
            probability = decision["probabilities"][name]
            scores[name] = {"modelProbability": probability, "clearanceBenefit": 0.0,
                            "score": round(math.log(max(0.000001, probability)), 4)}
        return choice, scores

    def accept(self, name, now, station):
        if name in self.staged_offers:
            self.return_bar=station+self.staged_line
            self.rolling_return = self.entry_reserve is not None
        elif name in self.lane_changes and name!="abort_change":self.return_bar=None
        if name in self.lane_changes:
            if name == "abort_change":
                self.rolling_return = False
            self.change_from = None if name == "abort_change" else self.lane_side
            self.lane_side = self.lane_changes[name]
            self.lane_change_time = now
        if name == "back_off" and self.retreat_station is None:
            self.retreat_station = station
            self.last_retreat = now
            self.last_retreat_station = station
        if name != "back_off":
            self.retreat_station = None
