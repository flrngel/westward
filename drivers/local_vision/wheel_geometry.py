"""Fit a passing vehicle to two visible wheel hubs and its camera silhouettes."""

import math
from itertools import combinations
from typing import NamedTuple

import cv2
import numpy as np

from .side_clearance import sample_planes


class Hub(NamedTuple):
    camera: str
    pixel: tuple
    position: np.ndarray
    mount: np.ndarray
    yaw: float
    color: np.ndarray
    paint: np.ndarray


class WheelProfile(NamedTuple):
    hub_height: float
    rim_range: tuple
    wheelbase_range: tuple
    width: float
    roof_height: float


BUS = WheelProfile(0.48, (0.42, 0.88), (5.2, 8.3), 2.5, 3.15)
CAR = WheelProfile(0.33, (0.25, 0.61), (2.25, 3.35), 1.85, 1.55)


def wheel_hubs(cameras, rig, ground_point, profile, *, tire_threshold=54):
    hubs = []
    for name, image in cameras.items():
        image = cv2.resize(image, (320, 180))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contours, hierarchy = cv2.findContours(
            (gray < tire_threshold).astype("uint8"), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE
        )
        if hierarchy is None:
            continue
        spec = rig[name]
        yaw, pitch = np.radians([spec["yaw"], spec["pitch"]])
        mount = np.array([-spec["position"][0], spec["position"][2]])
        forward = np.array([math.sin(yaw), math.cos(yaw)])
        focal = 160 / math.tan(math.radians(spec["hfov"] / 2))
        for contour, parent in zip(contours, hierarchy[0, :, 3]):
            if parent < 0 or len(contour) < 5:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if not (
                w >= 3
                and (4 if profile == CAR else 5) <= h <= 70
                and 0.15 <= w / h <= 1.4
                and y + h < 180
                and y + h / 2 > 60
            ):
                continue
            if not 0.44 < cv2.contourArea(contour) / (w * h) < 0.89:
                continue
            (u, v), _, angle = cv2.fitEllipse(contour)
            if (
                abs(u - x - w / 2) > 2
                or abs(v - y - h / 2) > 2
                or (w < 0.85 * h and 35 < angle % 180 < 145)
            ):
                continue
            col, row = round(u), round(v)
            if not (0 <= col < 320 and 0 <= row < 180 and gray[row, col] > tire_threshold):
                continue
            if gray[max(0, y - 1) : y + h + 1, max(0, x - 1) : x + w + 1].min() > 34:
                continue
            point = ground_point(name, 320, u, v, height=profile.hub_height)
            if point is None or np.linalg.norm(point - mount) > 16:
                continue
            depth = (point - mount) @ forward * math.cos(pitch) + (
                profile.hub_height - spec["position"][1]
            ) * math.sin(pitch)
            if not profile.rim_range[0] < h * depth / focal < profile.rim_range[1]:
                continue
            # Compare paint above the wheel arches as well as the enclosed rims.
            patch = image[
                max(0, int(v - 1.6 * h)) : max(1, int(v - 0.65 * h)),
                max(0, int(u - w)) : min(320, int(u + w)),
            ]
            colors = patch.reshape(-1, 3).astype(float)
            paint = colors[(colors.min(axis=1) > 55) & (np.ptp(colors, axis=1) < 95)]
            if profile == CAR:
                # A saturated door panel above a wheel can have a dark blue
                # or green channel. Compare its actual pigment across axles.
                colored = colors[(np.ptp(colors, axis=1) > 55) & (colors.max(axis=1) > 75)]
                if len(colored) >= max(8, len(colors) * .35):
                    paint = colored
                else:
                    # A dark painted arch can have only a few bright
                    # background pixels. Use its dominant chromatic panel.
                    arch = image[max(0, int(v-1.25*h)):max(1, int(v-.69*h)),
                                 max(0, int(u-.45*w)):min(320, int(u+.45*w)+1)].reshape(-1, 3).astype(float)
                    if len(arch) >= 8:
                        tone = np.median(arch, axis=0)
                        consistent = np.max(abs(arch - tone), axis=1) < 15
                        if 24 <= max(tone) < 80 and np.ptp(tone) >= 15 and consistent.mean() > .7:
                            paint = arch[consistent]
            if len(paint) >= 8:
                hubs.append(
                    Hub(
                        name,
                        (u, v),
                        point,
                        mount,
                        yaw,
                        image[row, col].astype(float),
                        np.median(paint, axis=0),
                    )
                )
    return hubs


def bus_hubs(cameras, rig, ground_point):
    hubs = wheel_hubs(cameras, rig, ground_point, BUS)
    if any(h.camera.startswith("front-") for h in hubs):
        # At a grazing angle a narrow sunlit tire can blend with its body
        # panel. Require the same bright rim in two calibrated focal lengths.
        front = {name: im for name, im in cameras.items() if name.startswith("front-")}
        bright = wheel_hubs(front, rig, ground_point, BUS, tire_threshold=96)
        for hub in bright:
            if (any(other.camera != hub.camera and same_rim(other, hub) for other in bright)
                    and not any(other.camera == hub.camera and same_rim(other, hub) for other in hubs)):
                hubs.append(hub)
    return hubs


def same_rim(a, b):
    return np.linalg.norm(a.position - b.position) < 0.45 and np.max(abs(a.color - b.color)) < 23


def continuous_bus_flank(a, b, cameras, rig):
    """Check for one continuous body panel and window belt between the measured axles."""
    fractions = np.linspace(0.14, 0.86, 17)
    points = a.position[:, None] * (1 - fractions) + b.position[:, None] * fractions
    x, z = points[:, None, :]
    panels = {}
    for fraction in (0.30, 0.46, 0.62):
        height = np.full_like(x, BUS.roof_height * fraction)
        images = {}
        for view in ("front-wide", "front-main", "front-narrow"):
            img = cv2.resize(cameras[view], (320, 180))
            color, visible = sample_planes(img, rig[view], x, height, z)
            images[view] = color[0].astype(float), visible[0]
        wide, visible = images["front-wide"]
        for view in ("front-main", "front-narrow"):
            other, included = images[view]
            overlap = visible & included
            if overlap.sum() < 7 or np.ptp(fractions[overlap]) < 0.39:
                continue
            color = np.median(wide[overlap], axis=0)
            matches = (overlap & (np.max(abs(wide - color), axis=1) < 22)
                       & (np.max(abs(other - color), axis=1) < 22) & (np.max(abs(wide - other), axis=1) < 22))
            if matches.sum() < 0.75 * overlap.sum() or np.ptp(fractions[matches]) < 0.36:
                continue
            if fraction != 0.62:
                panels.setdefault(view, []).append(color)
            elif any(np.max(abs(panel - color)) > 24 for panel in panels.get(view, ())):
                return True
    return False


def corroborated_wheels(a, b, axis, pillar, cameras, rig, semantic):
    """Verify each wheel's bright hub and dark tire in a second calibrated view."""
    angles = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    radii = CAR.hub_height * np.array([[0.25], [0.82]])
    along = radii * np.cos(angles)
    heights = CAR.hub_height + radii * np.sin(angles)
    for wheel in (a, b):
        second = pillar if wheel.camera == "front-wide" else "front-wide"
        image = cv2.resize(cameras[second], (320, 180))
        x = wheel.position[0] + axis[0] * along
        z = wheel.position[1] + axis[1] * along
        pixels, visible = sample_planes(image, rig[second], x, heights, z)
        if min(visible.sum(axis=1)) < 8:
            return False
        rim = pixels[0, visible[0]].astype(float)
        tire = pixels[1, visible[1]].mean(axis=1)
        if np.mean(np.max(abs(rim - wheel.color), axis=1) < 40) < 0.75 or np.mean(tire < 62) < 0.65:
            return False
    # Axles on two queued cars can have the same paint. Check that vehicle
    # pixels fill the side panel between the wheels in the wide lens.
    t = np.linspace(0.12, 0.88, 17)
    x, z = a.position[:, None] * (1 - t) + b.position[:, None] * t
    motor = (np.isin(semantic["front-wide"], [13, 14, 15, 16]) * 255).astype(np.uint8)
    for height in (0.56, 0.76):
        values, visible = sample_planes(motor, rig["front-wide"], x[None], np.full((1, len(t)), height), z[None])
        if not np.all(visible) or np.min(values) < 160:
            return False
    return True


def sedan_flank_box(hub, pillar, detections, project_box, cameras, rig, semantic):
    """Use a measured wheel and a separate pillar silhouette to locate a partial sedan."""
    fits = []
    for degrees in range(-32, 33, 4):
        yaw = math.radians(degrees)
        axis = np.array([math.sin(yaw), math.cos(yaw)])
        normal = np.array([axis[1], -axis[0]]) * np.sign(hub.position[0])
        for end in (-1, 1):
            center = hub.position + CAR.width / 2 * normal + end * 1.35 * axis
            body = dict(center=center, axisDeg=degrees, lengthM=4.55, widthM=CAR.width,
                        heightM=CAR.roof_height, roadHeightRelativeM=0)
            rect = project_box(body, pillar)
            if rect is None:
                continue
            left, top, right, bottom = rect
            for x, y, width, height in detections:
                shared = max(0, min(right, x + width) - max(left, x)) * max(0, min(bottom, y + height) - max(top, y))
                iou = shared / max(1, width * height + (right - left) * (bottom - top) - shared)
                if iou >= 0.78:
                    fits.append((iou, body, axis, end, (x, y, width, height)))
    if not fits:
        return None
    best, body, axis, end, pillar_box = max(fits, key=lambda p: p[0])
    if any(score > best - 0.05 and np.linalg.norm(other["center"] - body["center"]) > 0.65
           for score, other, _, _, _ in fits):
        return None
    stations = np.linspace(-1.65, 1.65, 21) + end * 1.35
    heights = np.linspace(0.53, 0.87, 5)[:, None] * np.ones_like(stations)
    x = hub.position[0] + axis[0] * stations + np.zeros_like(heights)
    z = hub.position[1] + axis[1] * stations + np.zeros_like(heights)
    # Both lenses must resolve the same painted door. At bus-window height,
    # one sees open sky and the other sees the background above the sedan.
    sides = []
    visible = np.ones_like(x, dtype=bool)
    for name in ("front-wide", pillar):
        pixels, inside = sample_planes(cv2.resize(cameras[name], (320, 180)), rig[name], x, heights, z)
        sides.append(pixels.astype(float))
        visible &= inside
        labels, above = sample_planes(semantic[name], rig[name], x, heights + 1.4, z, interpolation=cv2.INTER_NEAREST)
        if above.sum() < 12:
            return None
        classes = labels[above]
        if name == pillar and np.mean(classes == 10) < 0.55:
            return None
        if np.mean(np.isin(classes, [2, 8, 9, 10])) < 0.80:
            return None
    if visible.sum() < 20:
        return None
    a, b = (p[visible] for p in sides)
    paint = np.maximum(abs(a - hub.paint).max(axis=1), abs(b - hub.paint).max(axis=1))
    if np.mean(abs(a - b).max(axis=1) < 25) < 0.8 or np.mean(paint < 35) < 0.64:
        return None
    body["center"] = np.round(body["center"], 2).tolist()
    body["source"] = "wheel and door panel registered in pillar and windshield"
    body["wheelViews"] = [hub.camera]
    return body, pillar_box, float(best)


def matched_door(a, b, pillar, cameras, rig, semantic):
    """Confirm that both measured axles bound one painted side in two views."""
    t = np.linspace(.12, .88, 17)
    x, z = a.position[:, None] + (b.position - a.position)[:, None] * t
    heights = np.broadcast_to([[.56], [.76]], (2, len(t)))
    x, z = np.broadcast_to(x, heights.shape), np.broadcast_to(z, heights.shape)
    panel = (a.paint + b.paint) / 2
    samples = []
    visible = np.ones(heights.shape, dtype=bool)
    for name in ("front-wide", pillar):
        image = cv2.resize(cameras[name], (320, 180))
        colors, inside = sample_planes(image, rig[name], x, heights, z)
        samples.append(colors.astype(float))
        visible &= inside
    labels, _ = sample_planes(semantic["front-wide"], rig["front-wide"], x, heights, z,
                              interpolation=cv2.INTER_NEAREST)
    if visible.sum() < 16 or np.mean(np.isin(labels[visible], [13, 14, 15, 16])) < .3:
        return False
    wide, side = (colors[visible] for colors in samples)
    matches = (abs(wide - side).max(axis=1) < 20) & (abs(wide - panel).max(axis=1) < 25)
    return matches.mean() >= .85 and np.ptp(x[visible][matches]) >= .5 * abs(a.position[0] - b.position[0])


def axle_body(hubs, boxes, project_box, profile=BUS, *, cameras=None, rig=None, semantic=None):
    def in_detection(hub):
        if hub.camera not in boxes:
            return False
        (x, y, w, h), _ = boxes[hub.camera]
        u, v = hub.pixel
        return x - 2 <= u <= x + w + 2 and y - 2 <= v <= y + h + 2

    best = None
    for a, b in combinations(hubs, 2):
        # A turning sedan can present its whole flank to the wide lens
        # while the pillar detector clips or misses its bumper. Require a
        # second optical centre to resolve the same physical wheel.
        crossing_pillar = None
        if (profile == CAR and semantic is not None and a.camera == b.camera == "front-wide"
                and in_detection(a) and in_detection(b)):
            crossing_pillar = next((h.camera for h in hubs if h.camera.endswith("pillar")
                                    and (same_rim(a, h) or same_rim(b, h))), None)
        rim_views = set()
        if profile == BUS and a.camera != b.camera and a.camera.startswith("front-") and b.camera.startswith("front-"):
            rim_views = {h.camera for h in hubs
                         if h.camera.startswith("front-") and (same_rim(h, a) or same_rim(h, b))}
        windshield_bus = (
            profile == BUS and cameras is not None and a.camera != b.camera
            and a.camera.startswith("front-") and b.camera.startswith("front-")
            and in_detection(a) and in_detection(b)
            and (len(boxes) >= 3 or (len(boxes) >= 2 and len(rim_views) == 3))
        )
        pillar = next((view for view in boxes if view.endswith("pillar")), None)
        partial_sedan = (
            profile == CAR and cameras is not None and semantic is not None and pillar
            and a.camera != b.camera and "front-wide" in (a.camera, b.camera)
            and a.camera.startswith("front-") and b.camera.startswith("front-")
            and "front-wide" in boxes and (in_detection(a) or in_detection(b))
        )
        if profile == CAR:
            # Adjacent passenger cars can fill the same camera. Both actual
            # axles must fall in this vehicle's associated detections.
            if (not partial_sedan and not (in_detection(a) and in_detection(b))) or (len(boxes) < 2 and not crossing_pillar):
                continue
        elif not windshield_bus and (
            math.cos(a.yaw - b.yaw) > math.cos(math.radians(55)) or not (in_detection(a) or in_detection(b))
        ):
            continue
        if np.max(abs(a.color - b.color)) > 26 or (not windshield_bus and np.max(abs(a.paint - b.paint)) > 42):
            continue
        delta = b.position - a.position
        wheelbase = np.linalg.norm(delta)
        if not profile.wheelbase_range[0] <= wheelbase <= profile.wheelbase_range[1]:
            continue
        axis = delta / wheelbase
        if crossing_pillar:
            if abs(axis[0]) < .65:
                crossing_pillar = None
                if len(boxes) < 2:
                    continue
            elif not matched_door(a, b, crossing_pillar, cameras, rig, semantic):
                continue
        normal = np.array([axis[1], -axis[0]])
        middle = (a.position + b.position) / 2
        side_a, side_b = (a.mount - middle) @ normal, (b.mount - middle) @ normal
        if side_a * side_b <= 0 or min(abs(side_a), abs(side_b)) < 0.65:
            continue
        # The visible wheels lie on the nearest side of the vehicle.
        center = middle - np.sign(side_a) * (profile.width / 2) * normal
        body = dict(
            center=np.round(center, 2).tolist(),
            axisDeg=round(math.degrees(math.atan2(*axis)) % 180, 1),
            lengthM=round(float(wheelbase / 0.59), 2),
            widthM=profile.width,
            heightM=profile.roof_height,
            roadHeightRelativeM=0.0,
            source="camera boxes and two wheel hubs",
            wheelViews=[a.camera, b.camera],
            view=None,
        )
        if crossing_pillar:
            body.update(lengthM=max(4.5, body["lengthM"]), wheelViews=["front-wide", crossing_pillar],
                        rimConfirmationViews=[crossing_pillar],
                        source="transverse sedan axles and pillar rim")
        scores = []
        clipped_coverage = []
        loose_roof = False
        for camera, ((x, y, w, h), _) in boxes.items():
            rect = project_box(body, camera)
            if rect is None:
                break
            left, top, right, bottom = rect
            shared = max(0, min(right, x + w) - max(left, x)) * max(
                0, min(bottom, y + h) - max(top, y)
            )
            scores.append(
                shared / max(1, (right - left) * (bottom - top) + w * h - shared)
            )
            if (partial_sedan and camera == "front-wide" and top - y > 0.35 * h
                    and abs(bottom - y - h) < 7 and abs(x - left) + abs(x + w - right) < max(17, 0.13 * w)):
                upper = semantic[camera][max(0, math.ceil(y)):max(0, math.floor(top) - 2),
                                         max(0, math.ceil(left)):min(320, math.floor(right))]
                loose_roof = upper.size > 80 and np.mean(upper == 10) > 0.45
            if min(x, y if windshield_bus else 180, 320-x-w, 180-y-h) <= 5:
                clipped_coverage.append(shared / (w*h))
        # A bumper outside the image gives only a lower bound on extent.
        # Independent axle measurements must explain the entire visible box
        # in each clipped lens, even when its annotated roof edge is low.
        clipped_car = (profile == CAR and a.camera != b.camera
                       and len(clipped_coverage) == len(boxes) and min(clipped_coverage) >= .95)
        # A windshield detector can return only the middle of a passing bus
        # while a different focal length sees the complete projected side.
        partial_bus = (windshield_bus and len(rim_views) == 3 and abs(axis[1]) > 0.9 and scores
                       and len(clipped_coverage) == len(boxes) and min(clipped_coverage) >= 0.93
                       and min(scores) >= 0.53 and max(scores) >= 0.85)
        if windshield_bus and (len(scores) != len(boxes) or (min(scores) < 0.85 and not partial_bus)
                               or not continuous_bus_flank(a, b, cameras, rig)):
            continue
        if len(scores) != len(boxes):
            continue
        ordinary_fit = (
            min(scores) >= (0.65 if clipped_car else 0.68 if profile == CAR else 0.77)
            and (profile != CAR or clipped_car or max(scores) >= 0.80)
            and (profile != CAR or (in_detection(a) and in_detection(b)))
        )
        if partial_bus:
            body.update(source="two axles and continuous bus side in three windshield lenses",
                        rimConfirmationViews=sorted(rim_views))
        elif not ordinary_fit and not (crossing_pillar and min(scores) >= .63 and scores[list(boxes).index("front-wide")] >= .70):
            # A sky-high windshield box may contain the complete car and a
            # hillside. Retain its raw IoU and require positive wheel evidence
            # in the other lenses, plus a separate well-fitting side silhouette.
            if (not loose_roof or min(v for name, v in zip(boxes, scores) if name != "front-wide") < 0.74
                    or not corroborated_wheels(a, b, axis, pillar, cameras, rig, semantic)):
                continue
            body["source"] = "wheel hubs confirmed in windshield and pillar cameras"
            body["rimConfirmationViews"] = sorted({a.camera, b.camera, pillar})
        if best is None or min(scores) > best["worstViewIoU"]:
            best = dict(
                body,
                cameraCount=len(scores),
                boxIoU=round(float(np.mean(scores)), 3),
                worstViewIoU=round(float(min(scores)), 3),
            )
            if profile == BUS:
                best.update(wheelbaseM=round(float(wheelbase), 2),
                            rimBgr=np.mean([a.color, b.color], axis=0).round().astype(int).tolist(),
                            archBgr=np.mean([a.paint, b.paint], axis=0).round().astype(int).tolist())
    return best


def follow_bus_axles(body, center, heading_deg, hubs, now):
    """Refit an established bus using current hub centres, even when its silhouette is clipped."""
    angle = math.radians(heading_deg)
    axis = np.array([math.sin(angle), math.cos(angle)])
    normal = np.array([axis[1], -axis[0]])
    half_axle = body["wheelbaseM"] / 2
    measurements = {1: [], -1: []}
    for hub in hubs:
        if np.max(abs(hub.color - body["rimBgr"])) > 26 or np.max(abs(hub.paint - body["archBgr"])) > 38:
            continue
        facing = (hub.mount - center) @ normal
        if abs(facing) < .65:
            continue
        axle = hub.position - np.sign(facing) * body["widthM"] / 2 * normal
        end = 1 if (axle - center) @ axis > 0 else -1
        error = np.linalg.norm(axle - (center + end * half_axle * axis))
        if error < .65 + .025 * np.linalg.norm(hub.position - hub.mount):
            measurements[end].append((axle, hub.camera))
    axles = {end: np.median([p for p, _ in points], axis=0)
             for end, points in measurements.items() if points}
    if len(axles) == 2:
        delta = axles[1] - axles[-1]
        if abs(np.linalg.norm(delta) - 2 * half_axle) > .65:
            return None
        center = (axles[1] + axles[-1]) / 2
        heading_deg = math.degrees(math.atan2(*delta))
        last_pair = now
    elif len(axles) == 1 and now - body["lastAxlePairS"] <= 1.4:
        end, axle = next(iter(axles.items()))
        center = axle - end * half_axle * axis
        last_pair = body["lastAxlePairS"]
    else:
        return None
    views = sorted({name for points in measurements.values() for _, name in points})
    return {**body, "center": np.round(center, 2).tolist(), "axisDeg": round(heading_deg % 180, 1),
            "wheelViews": views, "lastAxlePairS": last_pair, "cameraCount": len(views),
            "source": "current wheel hubs and tracked axle spacing", "boxIoU": 0., "worstViewIoU": 0.}
