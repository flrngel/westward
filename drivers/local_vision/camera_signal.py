"""Reconstruct individual traffic lights from calibrated RGB and link them to a route stop line."""

import bisect
import math
from collections import deque

import cv2
import numpy as np

from .surround_scene import RIG

ASPECTS = ("red", "amber", "green")
SIGNAL_CAMERAS = ("front-main", "front-narrow", "front-wide", "left-pillar", "right-pillar")


def lamp_heads(image, name):
    """Use the lit disc and both inactive sockets. A box's dominant color can belong to another light."""
    height, width = image.shape[:2]
    spec = RIG[name]
    focal = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    pitch = math.radians(spec["pitch"])
    upper = image[: height // 2]
    hue, sat, val = cv2.split(cv2.cvtColor(upper, cv2.COLOR_BGR2HSV))
    active = (sat > 100) & (val > 145)
    dark = val < 110
    yaw = math.radians(spec["yaw"])
    heads = []
    for index, color in enumerate(
        ((hue < 9) | (hue > 173), (hue >= 9) & (hue < 34), (hue >= 34) & (hue < 96))
    ):
        count, _, stats, centers = cv2.connectedComponentsWithStats((active & color).astype(np.uint8))
        for (x, y, w, h, area), (u, v) in zip(stats[1:count], centers[1:count]):
            # A close overhead red socket can extend above the windshield.
            # Its width and lower arc still give the diameter and centre.
            diameter = h
            if index == 0 and y == 0 and w >= 6 and w * 0.25 <= h < w:
                diameter = w
                v = h - 0.5 - diameter / 2
            # A post can mask most of a previously tracked disc. Only accept
            # the visible vertical arc with corroborating socket geometry.
            partial = name == "front-main" and 5 <= h <= 22 and w < .54 * h and area >= 5
            if area < 2 or diameter > height * 0.17 or (not partial and not 0.54 <= w / diameter <= 1.8) or area < 0.42 * w * h:
                continue
            # Fit a vertical three-aspect housing around this lit socket.
            # Small lamps bloom or shrink by a pixel in the JPEG mosaic.
            for ratio in ((2.35, 1.95, 1.6) if partial else (1.3, 1.55, 1.12, 1.85)):
                step = max(1.8, diameter * ratio)
                mid = v + (1 - index) * step
                top, bottom = round(mid - 1.53 * step), round(mid + 1.53 * step)
                left, right = round(u - 0.78 * step), round(u + 0.78 * step)
                if bottom >= len(dark) or left < 1 or right >= width - 1:
                    continue
                sockets = [round(v + (j - index) * step) for j in range(3) if j != index]
                clipped = top < 0
                if clipped:
                    if diameter < 5 or bottom < 1.6 * step:
                        continue
                    sockets = [q for q in sockets if q >= 0]
                    top = 0
                if not sockets or not all(dark[q, round(u)] for q in sockets):
                    continue
                panel = dark[top : bottom + 1, left : right + 1]
                if panel.mean() < (.76 if partial else .61):
                    continue
                # Use angular elevation above the road and a nominal overhead
                # housing height. Disc size independently rejects implausible ranges.
                vertical = (height / 2 - mid) / focal
                depth_ray = math.cos(pitch) - vertical * math.sin(pitch)
                slope = (math.sin(pitch) + vertical * math.cos(pitch)) / depth_ray
                if slope <= 0.027:
                    continue
                depth = (5.6 - spec["position"][1]) / slope
                predicted_disc = focal * 0.32 / depth
                if not 0.44 * diameter - 0.8 < predicted_disc < 1.9 * diameter + 1:
                    continue
                lateral = depth * (u - width / 2) / (focal * depth_ray)
                right_m = lateral * math.cos(yaw) + depth * math.sin(yaw) - spec["position"][0]
                forward_m = depth * math.cos(yaw) - lateral * math.sin(yaw) + spec["position"][2]
                bearing = math.atan2(right_m, forward_m)
                heads.append(
                    dict(
                        aspect=ASPECTS[index],
                        bearingDeg=round(math.degrees(bearing), 2),
                        at=[round(float(right_m), 2), round(float(forward_m), 2)],
                        boxes={name: [int(left), int(top), int(right - left + 1), int(bottom - top + 1)]},
                        discPx=int(diameter),
                        **({"clipped": True} if clipped or partial else {}),
                        **({"partial": True, "tracked": True} if partial else {}),
                    )
                )
                break
    return heads


def observed_heads(cameras):
    groups = []
    for name in SIGNAL_CAMERAS:
        for head in lamp_heads(cameras[name], name):
            group = next(
                (
                    g
                    for g in groups
                    if name not in g["boxes"]
                    and abs(g["bearingDeg"] - head["bearingDeg"]) < 1.25
                    and abs(g["at"][1] - head["at"][1]) < max(2, 0.12 * head["at"][1])
                ),
                None,
            )
            if group is None:
                groups.append(head)
                continue
            if head["aspect"] != group["aspect"]:
                group["aspect"] = "unknown"
            group["boxes"].update(head["boxes"])
            if not head.get("clipped"):
                group.pop("clipped", None)
            if head["discPx"] > group["discPx"]:
                for k in ("at", "discPx", "bearingDeg"):
                    group[k] = head[k]
    return [g for g in groups if len(g["boxes"]) > 1 or g["discPx"] >= 5]


def read_wide_housing(image, position):
    """Resolve a tracked overhead head when it leaves the windshield camera."""
    name = "front-wide"
    spec = RIG[name]
    height, width = image.shape[:2]
    x, z = position
    depth = z - spec["position"][2]
    if not 6 < depth < 30:
        return None
    focal = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    pitch = math.radians(spec["pitch"])
    rise = 5.6 - spec["position"][1]
    axial = depth * math.cos(pitch) + rise * math.sin(pitch)
    u = round(width / 2 + focal * (x + spec["position"][0]) / axial)
    v = round(height / 2 - focal * (rise * math.cos(pitch) - depth * math.sin(pitch)) / axial)
    step = max(2, round(0.42 * focal / axial))
    reach = max(2, step)
    if u - reach - 1 < 0 or u + reach + 1 >= width or v - reach - step < 0 or v + reach + step >= height:
        return None
    # A one- or two-pixel lamp loses saturation in JPEG. Search for the
    # three sockets as one vertical object. Demand both a chromatic source
    # in the correct socket and a luminance peak over two inactive sockets.
    best = {}
    for cy in range(v - reach, v + reach + 1):
        for cx in range(u - reach, u + reach + 1):
            sockets = image[cy - step : cy + step + 1 : step, cx].astype(int)
            strength = sockets.max(axis=1)
            index = int(strength.argmax())
            inactive = max(strength[(index + 1) % 3], strength[(index + 2) % 3])
            contrast = strength[index] - inactive
            if strength[index] < 105 or contrast < 40 or inactive > 110:
                continue
            b, g, r = sockets[index]
            chroma = (min(r - g, r - b), min(r - b, g - b, r - g + 24), min(g - r, g - b + 10))[index]
            if chroma < 20:
                continue
            if (index == 0 and g - b > 15) or (index == 1 and g - b < 18):
                continue
            # The lamp must sit inside the narrow dark panel, even when a
            # bright patch of sky occupies the next column.
            lamp_y = cy + (index - 1) * step
            sides = image[lamp_y, [cx - 1, cx + 1]].max(axis=1)
            if min(sides) > strength[index] - 35:
                continue
            score = contrast + min(60, chroma) - 3 * (abs(cx - u) + abs(cy - v))
            if index not in best or score > best[index][0]:
                best[index] = (score, cx, cy)
    if not best:
        return None
    order = sorted(best, key=lambda i: best[i][0], reverse=True)
    index = order[0]
    score, cx, cy = best[index]
    if len(order) > 1 and score - best[order[1]][0] < 25:
        return None
    return dict(
        aspect=ASPECTS[index],
        at=np.asarray(position).round(2).tolist(),
        bearingDeg=round(math.degrees(math.atan2(x, z)), 2),
        boxes={name: [cx - 1, cy - step - 1, 3, 2 * step + 3]},
        discPx=round(0.32 * focal / axial),
        onApproach=True,
        tracked=True,
    )


def confirm_narrow_green(image, position):
    """Reacquire the lower, green socket at the top edge of the telephoto image."""
    spec = RIG["front-narrow"]
    x, z = position
    depth = z - spec["position"][2]
    if not 14 < depth < 32:
        return None
    height, width = image.shape[:2]
    focal = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    u = width/2 + focal * (x + spec["position"][0]) / depth
    v = height/2 - focal * (5.6 - .42 - spec["position"][1]) / depth
    diameter = .32 * focal / depth
    if not -diameter <= v <= diameter * 1.5:
        return None
    hue, sat, val = cv2.split(cv2.cvtColor(image[:round(3*diameter)], cv2.COLOR_BGR2HSV))
    active = (hue >= 42) & (hue <= 94) & (sat > 65) & (val > 105)
    _, _, stats, centers = cv2.connectedComponentsWithStats(active.astype(np.uint8))
    for (x0, y0, w, h, area), (cx, cy) in zip(stats[1:], centers[1:]):
        if (y0 > 1 or area < 2 or abs(u-cx) > diameter * 1.7 or abs(v-cy) > diameter * 1.5
                or not .23 * diameter < h < 1.55 * diameter or w > 1.4 * diameter):
            continue
        region = val[:h+3, max(0, x0-3):x0+w+3]
        if (region < 105).mean() >= .55:
            return dict(aspect="green", at=np.asarray(position).round(2).tolist(),
                        bearingDeg=round(math.degrees(math.atan2(x,z)), 2),
                        boxes={"front-narrow": [int(x0), int(y0), int(w), int(h)]},
                        discPx=round(diameter), onApproach=True, tracked=True, partial=True)
    return None


def stop_bar_offset(markings, line, tangent):
    """Locate transverse stop paint spanning both wheel tracks near the mapped bar."""
    normal = np.array([tangent[1], -tangent[0]])
    offsets = []
    for marking in markings:
        if marking["kind"] != "white":
            continue
        a, b = np.asarray(marking["points"]) - line
        left, right = sorted((a @ normal, b @ normal))
        if left > -0.65 or right < 0.65 or right - left < 2:
            continue
        if abs((b - a) @ tangent) > 0.25 * (right - left):
            continue
        # Intersect the stripe with the actual lane centre on a skewed road.
        fraction = -(a @ normal) / ((b - a) @ normal)
        offset = (a + fraction * (b - a)) @ tangent
        if abs(offset) <= 2.5:
            offsets.append(offset)
    if not offsets or max(offsets) - min(offsets) > 0.7:
        return None
    return float(np.median(offsets))


def converging_approaches(route, station, along):
    """Find a separate incoming carriageway beside our single approach lane."""
    stations = getattr(route, "junction_stations", ())
    i = bisect.bisect_left(stations, station)
    if i == len(stations) or stations[i] - station > 26:
        return []
    arms = []
    for arm in route.junctions[i].get("arms", ()):
        if not arm["inLanes"]:
            continue
        node = np.asarray(arm["start"])
        vector = node - arm["end"]
        direction = vector / max(.01, np.linalg.norm(vector))
        arms.append((direction @ along, arm, node, direction))
    if sum(score > .97 for score, *_ in arms) != 1:
        return []
    own = next(arm for score, arm, *_ in arms if score > .97)
    if own["inLanes"] != 1:
        return []
    return [(node, direction, arm["inLanes"]) for score, arm, node, direction in arms if .65 < score < .95]


def over_adjacent_approach(position, side, alternatives):
    # Our lane's far-side head stays near the forward projection of the
    # stop bar. A skew ramp's head may face the windshield just a lane away.
    if abs(side) < 3.2:
        return False
    for node, direction, lanes in alternatives:
        delta = position - node
        forward = delta @ direction
        lateral = abs(delta[0] * direction[1] - delta[1] * direction[0])
        if 1 < forward < 28 and lateral <= 1.6 * lanes and abs(side) - lateral > 1.0:
            return True
    return False


class SignalReconstruction:
    def __init__(self):
        self.line_station = self.last_aspect = None
        self.seen_at = -math.inf
        self.committed = False
        self.late_amber = False
        self.clear_until = -math.inf
        self.housing_positions = []
        self.entry_sample = None
        self.wide_phase = None
        self.green_onset = -math.inf
        self.green_frames = 0
        self.last_green_gap = None
        self.paint_offsets = deque(maxlen=5)
        self.paint_offset = None

    def update(self, cameras, route, now, speed, markings=()):
        heads = observed_heads(cameras)
        # Keep the near bar until the vehicle centre has cleared it. This works
        # even when localization straddles the bar during the last braking tick.
        i = bisect.bisect_left(route.lights, route.station - 3)
        station = route.lights[i] if i < len(route.lights) else None
        if station != self.line_station:
            self.paint_offsets.clear()
            self.paint_offset = None
            self.late_amber = False
            self.housing_positions = []
            self.entry_sample = None
            self.wide_phase = None
            self.green_onset = -math.inf
            self.green_frames = 0
            self.last_green_gap = None
            self.line_station, self.last_aspect, self.seen_at, self.committed = (
                station,
                None,
                -math.inf,
                False,
            )
        distance = None if station is None else round(station - route.station, 2)
        scene = dict(
            observed=None,
            aspect="unknown",
            associated=False,
            heads=heads,
            lineAt=None,
            mappedLineM=distance,
            stopLineM=distance,
            lineSource="pre-trip map",
            lineStationM=station,
            source="no matching housing",
            committed=False,
            continueOnAmber=False,
            clearingIntersection=bool(route.station < self.clear_until),
        )
        if distance is None or distance > 110:
            return scene
        # Use the incoming road tangent, including at a turn. Only the stop
        # line and approach come from the pre-trip itinerary.
        bar = route.point(station)
        along = bar - route.point(station - 4)
        along /= max(0.01, np.linalg.norm(along))
        c, s = math.cos(route.heading), math.sin(route.heading)
        ego = np.array([route.x, route.z])
        rotation = np.array([[c, -s], [s, c]])
        line = rotation @ (bar - ego)
        tangent = rotation @ along
        if 0 < distance < 24 and tangent[1] > 0.7:
            measured = stop_bar_offset(markings, line, tangent)
            if measured is not None:
                self.paint_offsets.append((now, measured))
                recent = [v for at, v in self.paint_offsets if now - at <= 1.6 and abs(v - measured) < 0.55]
                if len(recent) >= 2:
                    self.paint_offset = float(np.median(recent))
        offset = self.paint_offset or 0.0
        scene["lineAt"] = (line + tangent * offset).round(2).tolist()
        scene["stopLineM"] = round(distance + offset, 2)
        if self.paint_offset is not None:
            scene["lineSource"] = "camera paint and wheel odometry"
        scene["approachDirection"] = tangent.round(3).tolist()
        alternatives = converging_approaches(route, station, along)
        matching = []
        for head in heads:
            dx, dz = np.asarray(head["at"]) - line
            ahead = dx * tangent[0] + dz * tangent[1]
            side = dx * tangent[1] - dz * tangent[0]
            # Far-side overhead mounts can span several lanes. Reject near-side
            # cross-street heads and the next intersection on the same bearing.
            aligned = 5 < ahead < 43 and abs(side) < 4.9 and tangent[1] > 0.65
            if aligned and alternatives and over_adjacent_approach(ego + rotation.T @ head["at"], side, alternatives):
                aligned = False
                head["association"] = "adjacent converging approach"
            # A partial single-camera housing must coincide with a head that
            # was previously seen whole at this approach. Store its position
            # relative to the stop line so ego motion cannot move the anchor.
            if aligned and (head.get("partial") or head.get("clipped") and len(head["boxes"]) == 1):
                aligned = any(abs(side - sx) < 1.4 and abs(ahead - sz) < 3.5 for sx, sz in self.housing_positions)
            head["onApproach"] = bool(aligned)
            if aligned:
                matching.append(head)
                if not head.get("clipped") and not head.get("partial") and head["aspect"] != "unknown":
                    nearest = next(
                        (i for i, (sx, sz) in enumerate(self.housing_positions)
                         if abs(side - sx) < 2 and abs(ahead - sz) < 5),
                        None,
                    )
                    if nearest is None:
                        self.housing_positions.append((side, ahead))
                    else:
                        self.housing_positions[nearest] = (side, ahead)
        if not matching and distance < 15:
            right = np.array([tangent[1], -tangent[0]])
            for side, ahead in self.housing_positions:
                position = line + side * right + ahead * tangent
                if alternatives and over_adjacent_approach(ego + rotation.T @ position, side, alternatives):
                    continue
                head = read_wide_housing(cameras["front-wide"], position)
                if not head and self.last_aspect == "green" and now - self.seen_at <= .45:
                    head = confirm_narrow_green(cameras["front-narrow"], position)
                if head:
                    heads.append(head)
                    matching.append(head)
        previous_green = self.last_aspect == "green" and now - self.seen_at <= 0.45
        colors = {h["aspect"] for h in matching}
        tracked = matching and all(h.get("tracked") for h in matching)
        wide_phase = next(iter(colors)) if tracked and len(colors) == 1 else None
        confirming_green = wide_phase == "green" and self.wide_phase != "green" and not previous_green
        self.wide_phase = wide_phase
        if confirming_green:
            scene["source"] = "confirming tracked green"
        elif len(colors) == 1 and "unknown" not in colors:
            phase = next(iter(colors))
            source = ("partly occluded tracked housing" if tracked and any(h.get("partial") for h in matching)
                      else "tracked wide-camera housing" if tracked else "visible housing")
            scene.update(observed=phase, aspect=phase, associated=True, source=source)
            if phase == "green" and self.last_aspect == "red" and now - self.seen_at < .65:
                self.green_onset = now
            elif phase != "green":
                self.green_onset = -math.inf
            self.green_frames = (self.green_frames + 1 if previous_green else 1) if phase == "green" else 0
            self.last_aspect, self.seen_at = phase, now
        elif matching:
            self.last_aspect = None
            scene["source"] = "conflicting housings"
        elif self.last_aspect in ("red", "amber") and now - self.seen_at <= 1.0:
            scene.update(aspect=self.last_aspect, associated=True, source="recent stop indication")
        elif (self.last_aspect == "green" and now - self.green_onset < 4 and now - self.seen_at < 3
              and self.seen_at - self.green_onset > .35 and -1.0 < scene["stopLineM"] - 2.33 < 1.5
              and self.housing_positions and not self.committed):
            # Bridge a brief camera dropout during the first movement from
            # a witnessed red-to-green change. Never refresh the exposure time
            # from predicted color or override a measured conflict.
            scene.update(aspect="green", associated=True, source="recent red-to-green transition",
                         observationAgeS=round(now-self.seen_at, 2), transitionAgeS=round(now-self.green_onset, 2))
        bumper_gap = scene["stopLineM"] - 2.33
        if scene["observed"] != "amber" or speed <= 0.4:
            self.late_amber = False
        elif previous_green and speed > 2:
            # Only a witnessed transition can open this option. Allow enough
            # time to reach the bar on amber even if the first reading was late.
            self.late_amber = bool(bumper_gap < min(1.6 * speed, 0.2 * speed + speed**2 / (2 * 3.2)))
        scene["continueOnAmber"] = self.late_amber
        # A post can completely cover a previously tracked green as we
        # reach the bar. Only bridge a closing approach already inside
        # braking distance. A stopped car must reacquire the signal.
        if scene["observed"] == "green":
            self.last_green_gap = bumper_gap
        age = now - self.seen_at
        occluded_entry = (
            scene["source"] == "no matching housing" and self.last_aspect == "green"
            and self.green_frames >= 3 and bool(self.housing_positions)
            and self.last_green_gap is not None and bumper_gap < self.last_green_gap
            and speed > 4 and 0 < age <= 1.05 and age + max(0., bumper_gap) / speed < 1.35
            and self.last_green_gap < .2 * speed + speed**2 / (2 * 3.2)
            and self.entry_sample is not None and now - self.entry_sample[0] <= .25
        )
        if occluded_entry:
            scene.update(continueOnOcclusion=True, observationAgeS=round(age, 2),
                         source="tracked green occluded inside braking distance")
        permitted = scene["aspect"] == "green" or self.late_amber or occluded_entry
        prior = self.entry_sample
        self.entry_sample = None
        far_side = None
        if permitted:
            far_side = (min(np.dot(np.asarray(h["at"]) - line, tangent) for h in matching)
                        if matching else min(ahead for _, ahead in self.housing_positions))
            if bumper_gap > 0:
                self.entry_sample = (now, bumper_gap, far_side)
        elif (prior and 0 < now - prior[0] <= 0.25 and scene["source"] == "no matching housing"
              and bumper_gap <= 0 < prior[1] and speed > 0.4):
            # The previous exposure authorized the applied interval. Its
            # bumper crossed the bar during that interval and the head left
            # the image. Never carry a lost green to a bumper still behind.
            far_side = prior[2]
        if bumper_gap <= 0 and speed > 0.4 and far_side is not None and not self.committed:
            self.committed = True
            # Keep the crossing context until the rear clears the far-side light.
            # The next stop line retains its own independent stopping envelope.
            self.clear_until = station + float(far_side) + 2.33
        scene["clearingIntersection"] = bool(route.station < self.clear_until)
        scene["committed"] = self.committed
        return scene
