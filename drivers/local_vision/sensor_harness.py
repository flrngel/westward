"""Build model observations from calibrated camera pixels, a public itinerary and sampled vehicle instruments."""

import bisect
import math
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .front_objects import FrontObjects, RearFaceTracker, close_brake_faces
from .rear_panel import confirmed_rear_panel
from .range_quality import provisional
from .gap_trace import GapTrace
from .brake_observation import BrakeObservations
from .lead_history import LeadHistory, predict as predict_lead
from .lead_velocity import predictors as lead_features, velocity as observed_velocity
from .camera_box import forward_clearance
from .camera_signal import SignalReconstruction
from .surround_scene import RIG, SurroundScene
from .cruise import MPS_PER_MPH, VisualLead
from .road_perception import CAMERA_TO_BUMPER_M, RoadPerception
from .road_scene import RoadSurface, across_divider, lane_corridor, mapped_junction, measure_lane_shift, opposing_divider, visible_through_body
from .local_map import LocalRoadMap
from .median_fit import register_median

DT = 1 / 60
SENSOR_KEYS = {
    "wheelSpeedMps",
    "yawRateDegS",
    "lateralAccelMps2",
    "longitudinalAccelMps2",
    "pitchDeg",
    "rackDeg",
    "gear",
    "throttle",
    "brake",
}


CAMERA_TILES = {
    "front-main": (0, 0, 640, 360),
    "front-wide": (640, 0, 320, 180),
    "front-narrow": (960, 0, 320, 180),
    "rear": (640, 180, 320, 180),
    "left-repeater": (960, 180, 320, 180),
    "left-pillar": (0, 360, 320, 180),
    "right-pillar": (320, 360, 320, 180),
    "right-repeater": (640, 360, 320, 180),
}


def pack_cameras(jpegs):
    """Build the recorder's RGB layout from a training worker's named camera frames."""
    sheet = np.zeros((540, 1280, 3), dtype=np.uint8)
    for name, (x, y, w, h) in CAMERA_TILES.items():
        image = cv2.imdecode(np.frombuffer(jpegs[name], dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Invalid {name} image")
        sheet[y : y + h, x : x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError("Camera assembly failed")
    return jpeg.tobytes()


def rounded(value, digits=2):
    return None if value is None else round(float(value), digits)


class RouteEstimate:
    """Integrate wheel speed and body IMU; match the result to the pre-trip route locally."""

    def __init__(self, plan):
        self.path = np.asarray([p[:4] for p in plan["points"]])
        self.names = [p[4] for p in plan["points"]]
        self.lights = sorted(set(plan["lights"]))
        # Lane permissions come from the downloaded itinerary. Keep their real
        # endpoints independent of the much shorter camera display window.
        self.adjacent_runs = {-1: [], 1: []}
        self.median_runs = []
        for way in plan.get("mapWays", []):
            start, end = way["range"]
            # One lane on each side of the yellow line supplies an unambiguous
            # lateral landmark. A turn pocket or divided carriageway does not.
            if sorted(kind for _, kind in way.get("offsets", ())) == ["edge", "edge", "median"] and not way.get("shifts"):
                if self.median_runs and abs(self.median_runs[-1][1] - start) < 0.05 and self.median_runs[-1][2] == way["pitch"]:
                    self.median_runs[-1][1] = end
                else:
                    self.median_runs.append([start, end, way["pitch"]])
            for side in way.get("shifts", []):
                runs = self.adjacent_runs[side]
                if runs and abs(runs[-1][1] - start) < 0.05:
                    runs[-1] = (runs[-1][0], end)
                else:
                    runs.append((start, end))
        self.junctions = plan.get("junctions", [])
        self.junction_stations = [j["station"] for j in self.junctions]
        # Report sustained changes of direction on the route, merging adjacent
        # samples belonging to the same bend. Positive angles turn right.
        self.turns = []
        for station in np.arange(9.0, self.path[-1, 0] - 9.0, 3.0):
            before = self.point(station) - self.point(station - 9)
            after = self.point(station + 9) - self.point(station)
            angle = math.degrees(math.atan2(before[1] * after[0] - before[0] * after[1], before @ after))
            if abs(angle) < 22:
                continue
            if self.turns and station - self.turns[-1][2] < 15 and angle * self.turns[-1][1] > 0:
                best = (station, angle) if abs(angle) > abs(self.turns[-1][1]) else self.turns[-1][:2]
                self.turns[-1] = (*best, station)
            else:
                self.turns.append((station, angle, station))
        self.turn_stations = [t[0] for t in self.turns]
        # An oblique intersection can turn across the windshield even when
        # the smoothed nine-metre map samples report less than a right angle.
        self.sharp_turns = [
            t for t in self.turns if abs(t[1]) >= 70 or
            (abs(t[1]) >= 45 and any(abs(station-t[0]) <= 8 for station in self.junction_stations))
        ]
        self.x = self.z = self.heading = self.side = self.station = 0.0
        self.map_dx = self.map_dz = 0.0

    def register_paint(self, markings):
        """Correct transverse dead-reckoning drift using independent optical landmarks."""
        width = next((w for start, end, w in self.median_runs if start + 12 < self.station < end - 16), None)
        if width is None:
            return
        j = bisect.bisect_left(self.junction_stations, self.station - 22)
        if j < len(self.junction_stations) and self.junction_stations[j] < self.station + 22:
            return
        paint = [m for m in markings if m["kind"] == "yellow"]
        if len(paint) < 3:
            return
        match = measure_lane_shift(self, paint, width, max_shift=1.65)
        if not match or abs(match["rightM"]) < 0.12:
            return
        # A stripe to the right of its mapped projection places the vehicle
        # farther left. Constrain lateral translation only, leaving heading
        # and longitudinal position to the instruments.
        shift = max(-0.045, min(0.045, 0.16 * match["rightM"]))
        dx, dz = -shift * math.cos(self.heading), shift * math.sin(self.heading)
        self.map_dx += dx
        self.map_dz += dz
        self.x += dx
        self.z += dz

    def inertial_pose(self):
        return self.x - self.map_dx, self.z - self.map_dz, self.heading

    def integrate(self, bus, *, measured_yaw=None, side_mode=0):
        speed = bus["wheelSpeedMps"]
        yaw_rate = math.radians(bus["yawRateDegS"] if measured_yaw is None else measured_yaw)
        self.side += (bus["lateralAccelMps2"] - speed * yaw_rate) * DT
        if abs(speed) < 0.03:
            self.side = 0.0
        if side_mode and 0.03 <= speed < 2.99:
            self.side = 1.38 * yaw_rate
        if (side_mode == 2 and speed > 2.99 and abs(yaw_rate) < 0.015
                and abs(bus["rackDeg"]) < 2.5 and abs(bus["lateralAccelMps2"]) < 0.2):
            self.side += 0.10 * (1.38 * yaw_rate - self.side)
        mid = self.heading + yaw_rate * DT / 2
        self.x += (math.sin(mid) * speed + math.cos(mid) * self.side) * DT
        self.z += (math.cos(mid) * speed - math.sin(mid) * self.side) * DT
        self.heading += yaw_rate * DT

    def point(self, station):
        return np.array([np.interp(station, self.path[:, 0], self.path[:, i]) for i in (1, 2)])

    def lane_end_ahead(self, side):
        for start, end in self.adjacent_runs.get(side, ()):
            if start <= self.station < end:
                return end - self.station
            if start > self.station:
                break
        return None

    def observe(self, speed):
        path = self.path
        start = max(0, np.searchsorted(path[:, 0], self.station - 12) - 1)
        end = min(len(path), np.searchsorted(path[:, 0], self.station + 28) + 1)
        a = path[start : end - 1, 1:3]
        delta = path[start + 1 : end, 1:3] - a
        origin = np.array([self.x, self.z])
        ratio = np.clip(
            np.sum((origin - a) * delta, axis=1) / np.maximum(0.0001, np.sum(delta**2, axis=1)),
            0,
            1,
        )
        error = np.linalg.norm(a + ratio[:, None] * delta - origin, axis=1)
        nearest = int(error.argmin())
        i = start + nearest
        self.station = path[i, 0] + ratio[nearest] * (path[i + 1, 0] - path[i, 0])
        look = min(13.0, max(5.0, 4.2 + 0.52 * speed))
        dx, dz = self.point(self.station + look) - origin
        right = dx * math.cos(self.heading) - dz * math.sin(self.heading)
        ahead = dx * math.sin(self.heading) + dz * math.cos(self.heading)
        cap = min(40.0, path[i, 3]) * MPS_PER_MPH
        for extra in (0, 5, 12, 24, 36):
            s = self.station + extra
            ab, bc = (
                self.point(s + 3) - self.point(s),
                self.point(s + 6) - self.point(s + 3),
            )
            turn = math.atan2(ab[0] * bc[1] - ab[1] * bc[0], ab @ bc)
            cap = min(
                cap,
                math.sqrt(2.1 / max(abs(turn) / 3, 0.001) + 2 * 2.1 * max(0, extra - 3)),
            )
        remaining = max(0.0, path[-1, 0] - self.station)
        cap = min(cap, math.sqrt(2 * 1.8 * max(0, remaining - 2)))
        light = bisect.bisect_left(self.lights, self.station)
        next_light = self.lights[light] - self.station if light < len(self.lights) else None
        turn = bisect.bisect_left(self.turn_stations, self.station)
        maneuver = None
        if turn < len(self.turns):
            station, angle, _ = self.turns[turn]
            maneuver = dict(
                direction="right" if angle > 0 else "left",
                distanceM=rounded(station - self.station),
                angleDeg=rounded(angle, 0),
            )
        return dict(
            street=self.names[i],
            nextTurn=maneuver,
            rightM=rounded(right),
            aheadM=rounded(ahead),
            stationM=rounded(self.station),
            remainingM=rounded(remaining),
            crossTrackM=rounded(error[nearest]),
            curveSpeedMph=rounded(cap / MPS_PER_MPH),
            limitMph=int(path[i, 3]),
            signalAheadM=rounded(next_light),
        )


def beyond_bend(track, lane, speed):
    """Check whether the whole opposing body clears the actual curved lane."""
    body = track["body"]
    x, z = body["center"]
    if (lane is None or not 9 < z < 42 or body.get("axisDeg") is None
            or body.get("cameraCount", 0) < 2 or body.get("boxIoU", 0) < .72
            or track.get("cycleAmbiguous") or track["relativeForwardMps"] is None):
        return False
    vz = speed + track["relativeForwardMps"]
    if vz > -1.5 or not all(a[1] < b[1] for a,b in zip(lane,lane[1:])):
        return False
    zs = [p[1] for p in lane]
    xs = [p[0] for p in lane]
    slope = (np.interp(z+3, zs, xs)-np.interp(z-3, zs, xs))/6
    yaw = math.radians(body["axisDeg"])
    if abs(math.sin(yaw-math.atan(slope))) > .32 or abs(slope) > .45:
        return False
    vx = track["relativeRightMps"]
    if vx is None or vx-slope*vz > .65:
        return False
    # Evaluate the front and rear axles as well as both corners. A
    # detected cut-in remains a lead even if its centre clears the bend.
    for fraction in (-.5, 0., .5):
        along = fraction * body["lengthM"]
        for side in (-.5*body["widthM"], .5*body["widthM"]):
            px = x + math.sin(yaw)*along + math.cos(yaw)*side
            pz = z + math.cos(yaw)*along - math.sin(yaw)*side
            if not 0 < pz < zs[-1] or px > np.interp(pz, zs, xs) - 1.52:
                return False
    return True


def camera_views(jpeg):
    sheet = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if sheet is None or sheet.shape[:2] != (540, 1280):
        raise ValueError("Incomplete synchronized eight-camera observation")
    return {name: sheet[y : y + h, x : x + w] for name, (x, y, w, h) in CAMERA_TILES.items()}


class SensorHarness:
    def __init__(self, itinerary):
        from .camera_runtime import camera_runtime
        self.camera_runtime = camera_runtime()
        self.route = RouteEstimate(itinerary)
        self.surface = RoadSurface()
        self.local_map = LocalRoadMap(itinerary.get("mapWays", []), itinerary.get("surroundingWays", []))
        self.cameras = {}
        self.boxes = {}
        self.vision = RoadPerception()
        self.detector = FrontObjects()
        self.surround = SurroundScene()
        self.signals = SignalReconstruction()
        self.lead = VisualLead()
        self.lead_history = LeadHistory()
        self.gap_trace = GapTrace()
        self.brake_observations = BrakeObservations()
        self.time = 0.0
        self.started = False
        self.inertial_calibration = None
        self.applied_rack_request = 0.0
        self.last_near = None
        self.recent_ranges = []
        self.provisional_range = False
        self.rear_face = RearFaceTracker()

    def ingest_instruments(self, samples):
        """Apply each physical interval once, including during gaps in camera sampling."""
        if not samples or any(set(sample) != SENSOR_KEYS for sample in samples):
            raise ValueError("Unexpected vehicle instrument packet")
        calibration = getattr(self, "inertial_calibration", None)
        yaw = calibration.packet(samples, self.applied_rack_request) if calibration else None
        for k, sample in enumerate(samples):
            if self.started:
                if calibration:
                    self.route.integrate(sample, measured_yaw=yaw[k], side_mode=calibration.side_mode)
                else:
                    self.route.integrate(sample)
                self.time += DT
            self.started = True

    def observe(self, jpeg, samples):
        self.ingest_instruments(samples)
        bus = samples[-1]
        cameras = camera_views(jpeg)
        self.cameras = cameras
        vision = self.vision.update(cameras, self.time)
        front = cameras["front-main"]
        # Both networks read the same immutable exposure. Join before fusion
        # and before opening the next exposure so queues cannot accumulate.
        with ThreadPoolExecutor(max_workers=1) as worker:
            pending_segments = worker.submit(self.surface.segment, cameras)
            boxes = self.detector.detect_views(cameras)
            segments = pending_segments.result()
        brake_faces = close_brake_faces(cameras["front-wide"], RIG["front-wide"])
        rear_track = self.rear_face.update(cameras["front-wide"], RIG["front-wide"], brake_faces, self.time)
        rear_panel = confirmed_rear_panel(cameras, RIG)
        rear_boxes = [("front-wide", face["imageBox"], face["kind"]) for face in
                      (brake_faces or ([rear_track] if rear_track else []))]
        if rear_panel:
            rear_boxes.extend((name, box, "truck") for name, box in rear_panel["boxes"].items())
        for name, box, kind in rear_boxes:
            scale = (640 if name in ("front-main", "front-wide") else 320) / cameras[name].shape[1]
            x, y, w, h = (scale * value for value in box)
            if not any(
                category in (2, 5, 7) and min(x+w, bx+bw)-max(x, bx) > .65*w
                and min(y+h, by+bh)-max(y, by) > .6*h
                for (bx, by, bw, bh), category, _ in boxes[name]
            ):
                boxes[name].append(((x, y, w, h), 7 if kind == "truck" else 2, .74))
        # Repeated broad, light bands in the near field are crosswalk paint.
        # They may sit directly under the bumper without being an upright object.
        band = front[210:358:4]
        gray_paint = (band.min(axis=2) > 142) & (np.ptp(band, axis=2) < 38)
        bars = np.diff(np.pad(gray_paint, ((0, 0), (1, 1))), axis=1).sum(axis=1)
        crosswalk = bool(np.count_nonzero((gray_paint.mean(axis=1) > 0.20) & (bars >= 6)) >= 3)
        self.ground, self.crossing, self.edges = self.surface.reconstruct(cameras, crosswalk, boxes, segments=segments)
        self.route.register_paint(self.surface.markings)
        navigation = self.route.observe(bus["wheelSpeedMps"])
        self.vectors = self.local_map.update(self.ground, self.route, self.time, self.surface.markings)
        self.vectors["markings"] = self.surface.markings
        boxes = self.surface.boxes
        self.boxes = boxes
        objects = self.detector.forward_ranges(front, boxes["front-main"])
        wide = self.detector.forward_ranges(
            cameras["front-wide"], boxes["front-wide"], wide=True
        )
        surround = self.surround.update(
            cameras,
            boxes,
            self.route.inertial_pose(),
            self.time,
            bus["wheelSpeedMps"],
            self.surface.semantic,
            self.vectors["roadbeds"],
            lambda body: visible_through_body(self.ground, body),
            rear_panel=rear_panel,
            markings=self.surface.markings,
            registered=self.surface.registered_cars,
        )
        signal = self.signals.update(cameras, self.route, self.time, bus["wheelSpeedMps"], self.surface.markings)
        if not self.crossing:
            register_median(surround["tracks"], self.surface.markings,
                            self.vectors["cameraSurfaceBands"], bus["wheelSpeedMps"], self.ground)
        divider = None
        bend_lane = None
        outside_path = set()
        for view, detections in (("front-main", objects), ("front-wide", wide)):
            for obj in detections:
                matched = next(
                    (
                        t
                        for t in surround["tracks"]
                        if t["ageS"] == 0 and t.get("imageBoxes", {}).get(view) == obj["imageBox"]
                    ),
                    None,
                )
                if not matched:
                    # A tiny wide-lens motor box rejected by surround fusion
                    # must not independently create a lead for cruise/merging.
                    if view == "front-wide" and obj["kind"] in ("car", "truck", "bus") and (
                        obj["imageBox"][3] < 15 or tuple(obj["imageBox"]) in surround["rejectedWideBoxes"]
                    ):
                        obj["inPath"] = False
                    continue
                if "body" not in matched:
                    continue
                body = matched["body"]
                if body["boxIoU"] < 0.68 or body["cameraCount"] < 2:
                    continue
                gap = forward_clearance(body)
                if gap is None and (body.get("wheelViews") or body.get("unconstrainedCenter")):
                    outside_path.add(matched["id"])
                if gap is not None and not self.crossing and matched["relativeForwardMps"] is not None:
                    if divider is None:
                        junction = mapped_junction(self.route, self.ground)
                        divider = []
                        if not junction or abs(junction["distanceM"]) > 23:
                            boundaries = self.vectors["boundaries"]
                            lane = lane_corridor(
                                self.ground, self.route, bus["wheelSpeedMps"], boundaries,
                                lane_options=self.vectors.get("laneOptions", []),
                            )
                            divider = opposing_divider(lane, boundaries)
                            if (divider and any(start < self.route.station < end-40
                                                for start,end,_ in self.route.median_runs)):
                                bend_lane = lane + lane_corridor(self.ground, self.route, bus["wheelSpeedMps"],
                                    boundaries, stations=(35, 40, 45, 50))
                    if (across_divider(matched, bus["wheelSpeedMps"], divider)
                            or beyond_bend(matched, bend_lane, bus["wheelSpeedMps"])):
                        # The tangent shoots across the median on a bend. This
                        # car still participates in every swept-path check.
                        gap = None
                        outside_path.add(matched["id"])
                obj.update(monocularGapM=obj["gapM"], trackId=matched["id"], inPath=gap is not None)
                if gap is not None:
                    obj["gapM"] = rounded(gap)
            detections.sort(key=lambda obj: obj["gapM"])
        wide_lead = next((o for o in wide if o["inPath"] and o["gapM"] < 18), None)
        lead = next((obj for obj in objects if obj["inPath"]), None)
        cross_bus = [gap for track in surround["tracks"] if track["ageS"] == 0
                     and (body := track.get("body")) and "lastAxlePairS" in body
                     and abs(math.sin(math.radians(body["axisDeg"]))) > .6
                     and (gap := forward_clearance(body)) is not None]
        sources = {
            k: v
            for k, v in {
                "frontMain": lead["gapM"] if lead else None,
                "frontWide": wide_lead["gapM"] if wide_lead else None,
                "rearBrakeLamps": min((f["gapM"] for f in brake_faces), default=None),
                "trackedRearPanel": rear_track["gapM"] if rear_track else None,
                "rearLampHousings": rear_panel["gapM"] if rear_panel else None,
                "crossingBusAxles": min(cross_bus, default=None),
            }.items()
            if v is not None
        }
        raw = min(sources.values(), default=None)
        # A lone monocular range still constrains the current command. If
        # it vanishes on the next exposure, avoid coasting a fictitious
        # stopped vehicle through the newly observed pavement.
        if self.provisional_range and raw is None:
            self.lead.samples.clear()
            self.last_near = None
        self.provisional_range = False
        if raw is not None and all(g > raw + 2 for k, g in sources.items() if k not in ("frontMain", "frontWide")):
            is_wide = wide_lead is not None and wide_lead["gapM"] == raw
            obj, other = (wide_lead, lead) if is_wide else (lead, wide_lead)
            if not other or abs(other["gapM"] - raw) > 2:
                self.provisional_range = provisional(obj, other, surround["tracks"], is_wide,
                    self.vectors["cameraSurfaceBands"], bus["wheelSpeedMps"], self.recent_ranges)
        acquired = raw is not None and all(d is None for d in self.recent_ranges[-2:])
        self.recent_ranges = [*self.recent_ranges[-3:], raw]
        if raw is not None and raw < 10:
            tracks = {key: obj.get("trackId") for key, obj in (("frontMain", lead), ("frontWide", wide_lead))
                      if obj is not None}
            owners = {tracks.get(key) for key, gap in sources.items() if gap <= raw + .35}
            self.last_near = (self.time, raw, self.route.station, owners)
        elif raw is not None:
            self.last_near = None
        elif self.last_near and self.last_near[3] <= outside_path:
            # The cameras still see this vehicle: its measured axles put its
            # whole body outside our path. Retire the old in-lane range.
            self.last_near = None
            self.lead.samples.clear()
        coast_gap = None
        if raw is None and self.last_near:
            then, distance, station, _ = self.last_near
            if self.time - then < 2:
                coast_gap = max(0.0, distance - max(0.0, self.route.station - station))
        # Texture discontinuities can be shadows or paint. Keep their range as
        # a separate uncertain visual cue rather than creating a lead track.
        surface = vision["obstacleM"]
        surface = max(0.0, surface - CAMERA_TO_BUMPER_M) if surface is not None else None
        speed = bus["wheelSpeedMps"]
        gap, lead_speed = self.lead.update(self.time, raw, speed)
        estimate = lead_features(surround["tracks"], lead, wide_lead, gap, speed, lead_speed)
        if estimate:
            lead_speed = observed_velocity(estimate)
        trace = self.gap_trace.update(bus, lead, wide_lead, sources, surround["tracks"],
                                      self.vectors["cameraSurfaceBands"], lead_speed)
        window = self.lead_history.update(self.time, bus, lead, wide_lead, estimate, lead_speed, brake_faces)
        if window:
            lead_speed = predict_lead(window)
        if coast_gap is not None and (gap is None or coast_gap < gap):
            gap, lead_speed = coast_gap, 0.0
        self.brake_observations.update(cameras, surround["tracks"], self.time)
        closing = None if lead_speed is None else speed - lead_speed
        ttc = gap / closing if gap is not None and closing is not None and closing > 0.25 else None
        return dict(
            vehicle={**bus, "speedMph": rounded(speed / MPS_PER_MPH)},
            vision=dict(
                laneOffsetM=rounded(vision["laneOffsetM"]),
                laneHeadingDeg=rounded(vision["laneHeadingDeg"]),
                laneInlierFraction=rounded(vision["laneInlierFraction"]),
                rangeObserved=raw is not None,
                rangeAcquired=acquired,
                openingTrace=self.gap_trace.opening(trace, gap, raw, speed),
                provisionalRange=self.provisional_range,
                rangeSources=sources,
                rearBrakeFaces=brake_faces,
                rearLampHousings=rear_panel,
                trackedRearPanel=rear_track,
                wideLead=wide_lead,
                mainLead=lead,
                occludedGapM=rounded(coast_gap),
                signal=signal,
                crosswalkPaint=crosswalk,
                objects=objects[:8],
                unclassifiedSurfaceM=rounded(surface),
                frontGapM=rounded(gap),
                closingMps=rounded(closing),
                timeToContactS=rounded(ttc),
                opticalSpeedMph=rounded(
                    None if vision["speedMps"] is None else vision["speedMps"] / MPS_PER_MPH
                ),
            ),
            surround=surround,
            routeEstimate=navigation,
        )
