"""Associate camera ground-contact observations in metres using wheel/IMU odometry."""

import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .front_objects import CLASSES
from .occluded_vehicle import register_exposed_corners
from .bus_face import measure_bus_face
from .camera_box import body_line_directions, fit_body, lamp_components, road_heading
from .vehicle_masks import paint_color, vegetation_in_other_lenses
from .wheel_geometry import axle_body, bus_hubs, follow_bus_axles, sedan_flank_box, wheel_hubs, CAR
from .side_clearance import continuous_shoulder, measure_side_wall
from .roadside_depth import measure_roadside
from .windshield_motion import WINDSHIELDS, approaching_velocity, grade_registration
from .traffic_trails import TrafficTrails
from .rider_geometry import associate_riders

RIG = {s["id"]: s for s in json.loads((Path(__file__).resolve().parents[2] / "src/rig.json").read_text())}
HALF_WIDTH, HALF_LENGTH = 0.99, 2.33
VEHICLES = {"car", "bus", "truck"}


OPTICS = {}
for camera, spec in RIG.items():
    yaw, pitch = map(math.radians, (spec["yaw"], spec["pitch"]))
    OPTICS[camera] = (
        math.sin(yaw),
        math.cos(yaw),
        math.sin(pitch),
        math.cos(pitch),
        160 / math.tan(math.radians(spec["hfov"] / 2)),
    )


BODY_EDGES = [(i + j, i + (j + 1) % 4) for i in (0, 4, 8) for j in range(4)] + [
    (i, i + j) for i in range(4) for j in (4, 8)
]
IMAGE_RECT = np.float32([[0, 0], [320, 0], [320, 180], [0, 180]])


def ground_point(name, width, u, v, *, height=0.0):
    """Intersect the calibrated pixel ray with a plane above the local road."""
    spec = RIG[name]
    focal = width / (2 * math.tan(math.radians(spec["hfov"] / 2)))
    x, up = (u - width / 2) / focal, (width * 9 / 32 - v) / focal
    yaw, pitch = map(math.radians, (spec["yaw"], spec["pitch"]))
    vertical = math.sin(pitch) + up * math.cos(pitch)
    if vertical >= -0.015:
        return None
    depth = (spec["position"][1] - height) / -vertical
    forward = math.cos(pitch) - up * math.sin(pitch)
    return np.array(
        [
            -spec["position"][0] + depth * (x * math.cos(yaw) + forward * math.sin(yaw)),
            spec["position"][2] + depth * (forward * math.cos(yaw) - x * math.sin(yaw)),
        ]
    )


def clearance(point):
    return math.hypot(max(0.0, abs(point[0]) - HALF_WIDTH), max(0.0, abs(point[1]) - HALF_LENGTH))


def near_surfaces(name, image, semantic=None):
    """Unclassified upright faces can fill a camera and lose their detector box.

    Measure the visible lower boundary of a large uniform coloured face. Using
    several columns retains the near corner when a long side is seen obliquely.
    """
    thumb = cv2.resize(image, (160, 90), interpolation=cv2.INTER_AREA).astype(np.int16)
    colors = thumb // 24
    ids = colors[:, :, 0] * 121 + colors[:, :, 1] * 11 + colors[:, :, 2]
    counts = np.bincount(ids.ravel())
    kernel = np.ones((3, 3), np.uint8)
    texture = (cv2.dilate(thumb, kernel) - cv2.erode(thumb, kernel)).max(axis=2)
    ground_columns = np.zeros(160, dtype=bool)
    if semantic is not None:
        classes = cv2.resize(semantic, (160, 90), interpolation=cv2.INTER_NEAREST)
        # Road, sidewalk or terrain visible down to the frame edge breaks
        # the silhouette of an upright object. A hillside can otherwise fill
        # this lens with the same flat colour all the way to the bottom.
        ground_columns = np.isin(classes[-10:], [0, 1, 9]).mean(axis=0) >= 0.8

    result = []
    for code in np.flatnonzero(counts >= 320):
        bgr = np.median(thumb[ids == code], axis=0)
        mask = (np.max(abs(thumb - bgr), axis=2) <= 14).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i, (x, y, w, h, n) in enumerate(stats[1:], 1):
            if y > 40 or y + h < 65 or w < 13 or h < 36 or n < 0.43 * w * h:
                continue
            # Preserve the outer silhouette for accurate close-range geometry.
            # Textured pavement can share a paint colour, but lacks a flat face.
            if np.mean(texture[labels == i] < 5) < 0.50:
                continue
            lower_clip = np.mean(np.any(labels[-2:] == i, axis=0) & ~ground_columns)
            opaque_side = bool(name.endswith("pillar") and y < 36 and lower_clip > 0.24 and n > 1750)
            if np.ptp(bgr) < 20 and not opaque_side:
                continue
            points = []
            for u in range(x + 2, x + w - 2, 3):
                ys = np.flatnonzero(labels[:, u] == i)
                if len(ys) >= 30 and ys[0] <= 36 and ys[-1] >= 63:
                    point = ground_point(name, 160, u + 0.5, ys[-1] + 0.5)
                    if point is not None:
                        points.append(point)
            if len(points) >= 3:
                # The painted body typically ends above its tires. Its ground
                # intersection is an outer range estimate, including at the image edge.
                near = min(points, key=clearance)
                if clearance(near) < 3:
                    result.append(
                        dict(
                            p=near,
                            kind="surface",
                            camera=name,
                            score=0.5,
                            color=bgr,
                            opaqueSide=opaque_side,
                            lowerCoverage=round(lower_clip, 2),
                        )
                    )
    return result


def observations(cameras, detections, semantic=None):
    hits = []
    for name, boxes in detections.items():
        width = 640 if name in ("front-main", "front-wide") else 320
        height = width * 9 / 16
        for (x, y, w, h), label, score in boxes:
            if label not in CLASSES or y >= height or w < 3 or h < 5:
                continue
            p = ground_point(name, width, np.clip(x + w / 2, 0, width - 1), min(y + h, height - 1))
            if p is not None and np.linalg.norm(p) <= 55:
                hits.append(
                    dict(
                        p=p,
                        kind=CLASSES[label],
                        camera=name,
                        score=score,
                        color=None,
                        box=[round(float(v) * 320 / width, 2) for v in (x, y, w, h)],
                    )
                )
        if name in ("front-wide", "left-pillar", "right-pillar"):
            hits.extend(near_surfaces(name, cameras[name], semantic.get(name) if semantic else None))
    return hits


def compatible(a, b):
    if a["kind"] == b["kind"] == "surface":
        return np.max(abs(a["color"] - b["color"])) <= 30
    return a["kind"] == b["kind"] or {a["kind"], b["kind"]} <= VEHICLES


def gate(a, b):
    if not compatible(a, b):
        return float("inf")
    delta = a["p"] - b["p"]
    # Depth is less certain than lateral position in the viewing direction.
    dist = max(1.0, np.linalg.norm(b["p"]))
    radial = float(delta @ b["p"]) / dist
    lateral = abs(delta[0] * b["p"][1] - delta[1] * b["p"][0]) / dist
    return math.hypot(radial / (1.4 + 0.09 * dist), lateral / (1.15 + 0.015 * dist))


def project_detection(hit, name):
    """Transfer a detected silhouette at its measured range into a second calibrated lens."""
    source, dest = RIG[hit["camera"]], RIG[name]
    x, y, w, h = hit["box"]
    u = np.array([x, x + w, x + w, x])
    v = np.array([y, y, y + h, y + h])
    sy, cy, sp, cp, f = OPTICS[hit["camera"]]
    dx = hit["p"][0] + source["position"][0]
    dz = hit["p"][1] - source["position"][2]
    depth = cp * (sy * dx + cy * dz) - sp * source["position"][1]
    if depth < 0.2:
        return None
    right, up = (u - 160) * depth / f, (90 - v) * depth / f
    forward = depth * cp - up * sp
    px = cy * right + sy * forward - source["position"][0] + dest["position"][0]
    pz = -sy * right + cy * forward + source["position"][2] - dest["position"][2]
    py = depth * sp + up * cp + source["position"][1] - dest["position"][1]
    sy, cy, sp, cp, f = OPTICS[name]
    forward = sy * px + cy * pz
    depth = cp * forward + sp * py
    if depth.min() < 0.15:
        return None
    u = np.clip(160 + f * (cy * px - sy * pz) / depth, 0, 320)
    v = np.clip(90 - f * (cp * py - sp * forward) / depth, 0, 180)
    return [u.min(), v.min(), u.max(), v.max()]


def reprojection_match(a, b):
    # At a seam the two visible bottom-centres can be metres apart. Score
    # the visible part of the larger silhouette in the overlapping image.
    x, y, w, h = b["box"]
    p = project_detection(a, b["camera"])
    if p is None:
        return 0.0
    area = (p[2] - p[0]) * (p[3] - p[1])
    overlap = max(0, min(x + w, p[2]) - max(x, p[0])) * max(0, min(y + h, p[3]) - max(y, p[1]))
    return overlap / max(1.0, area + w * h - overlap)


def remove_background_roofs(boxes, semantic):
    """Resolve two wide-lens boxes on the same tyres when only one has a real roof."""
    def background(name, left, top, right, bottom):
        w, h = right - left, bottom - top
        inside = semantic[name][math.ceil(top + .1*h):int(bottom - .1*h),
                                math.ceil(left + .12*w):int(right - .12*w)]
        return (inside.size >= 32 and np.mean(inside <= 10) > .94
                and np.mean(np.isin(inside, [2, 3, 4, 8, 9, 10])) > .65)

    def hits(name):
        scale = 0.5 if name in ("front-main", "front-wide") else 1
        for i, (box, label, score) in enumerate(boxes[name]):
            if label not in (2, 5, 7) or score < .24:
                continue
            x, y, w, h = np.asarray(box) * scale
            p = ground_point(name, 320, x + w / 2, y + h)
            yield i, dict(camera=name, box=(x, y, w, h), p=p)

    wide = [(i, hit) for i, hit in hits("front-wide") if hit["p"] is not None]
    rejected = set()
    for index, tall in wide:
        x, y, w, h = tall["box"]
        for _, short in wide:
            u, v, sw, sh = short["box"]
            if (v - y < 9 or sh > .65*h or abs(v + sh - y - h) > 2
                    or abs(u - x) + abs(u + sw - x - w) > .30*w
                    or not background("front-wide", u, y, u + sw, v)):
                continue
            for name in ("front-main", "front-narrow"):
                roof = project_detection(short, name)
                outer = project_detection(tall, name)
                other_hits = [other for _, other in hits(name)]
                if (roof is None or outer is None or roof[1] - outer[1] < 6
                        or not any(reprojection_match(short, other) >= .7 for other in other_hits)):
                    break
                # An overlapping bus farther back can be visible above a car.
                # Preserve that upper silhouette if either longer lens detects it.
                left, top, right, bottom = roof[0], outer[1], roof[2], roof[1] - 2
                upper_area = max(1, (right - left) * (bottom - top))
                if any(max(0, min(right, bx + bw) - max(left, bx))
                       * max(0, min(bottom, by + bh) - max(top, by)) > .12 * upper_area
                       for bx, by, bw, bh in (other["box"] for other in other_hits)):
                    break
            else:
                rejected.add(index)
                break
    if rejected:
        boxes["front-wide"] = [item for i, item in enumerate(boxes["front-wide"]) if i not in rejected]


def refine_passing_cars(boxes, semantic, cameras):
    registered = {}
    hubs = None
    for i, (box, label, score) in enumerate(boxes["front-wide"]):
        x, y, w, h = np.asarray(box) / 2
        if label != 5 or min(x, 320 - x - w) > 3 or y > 8 or h < 130 or not 60 < w < 180:
            continue
        side = "left-pillar" if x < 3 else "right-pillar"
        sedan_boxes = [b for b, kind, confidence in boxes[side]
                       if kind == 2 and confidence >= 0.55 and b[2] > 70 and b[3] > 45]
        if not sedan_boxes:
            continue
        if hubs is None:
            hubs = wheel_hubs({"front-wide": cameras["front-wide"]}, RIG, ground_point, CAR)
        for hub in hubs:
            u, v = hub.pixel
            if not (x <= u <= x + w and y <= v <= y + h):
                continue
            fit = sedan_flank_box(hub, side, sedan_boxes, body_image_box, cameras, RIG, semantic)
            if fit is None:
                continue
            body, pillar_box, pillar_score = fit
            rect = body_image_box(body, "front-wide")
            if rect is None:
                continue
            left, roof, right, bottom = rect
            if roof - y < h * 0.3 or min(right, x + w) - max(left, x) < 0.72 * w:
                continue
            sky = semantic["front-wide"][max(0, math.ceil(y)):math.floor(roof) - 2,
                                        max(0, math.ceil(left)):min(320, math.floor(right))]
            if sky.size < 200 or np.mean(sky == 10) < 0.35:
                continue
            shared = max(0, min(right, x + w) - max(left, x)) * max(0, min(bottom, y + h) - max(roof, y))
            wide_score = shared / max(1, w * h + (right - left) * (bottom - roof) - shared)
            body.update(cameraCount=2, boxIoU=round(float(wide_score + pillar_score) / 2, 3),
                        worstViewIoU=round(min(float(wide_score), pillar_score), 3), view=None)
            left, roof = max(0, left - 2), max(0, roof - 2)
            right, bottom = min(320, right + 2), min(180, max(y + h, bottom))
            measured = [float(v) for v in (left, roof, right - left, bottom - roof)]
            boxes["front-wide"][i] = ([v * 2 for v in measured], 2, score)
            for name, b in (("front-wide", measured), (side, pillar_box)):
                registered[(name, tuple(round(float(v), 2) for v in b))] = body
            break
    return registered


def refine_wide_roofs(boxes, semantic):
    """Resolve a loose wide-angle roof against wheel-aligned detections at both longer focal lengths."""
    projected = {}
    for name, scale in (("front-main", 0.5), ("front-narrow", 1.0)):
        outlines = []
        for box, label, score in boxes[name]:
            if label not in (2, 5, 7) or score < 0.32:
                continue
            x, y, w, h = np.asarray(box) * scale
            if x < 2 or x + w > 318 or y < 2 or y + h > 178:
                continue
            p = ground_point(name, 320, x + w / 2, y + h)
            if p is not None:
                rect = project_detection(dict(camera=name, p=p, box=(x, y, w, h)), "front-wide")
                if rect is not None:
                    outlines.append(rect)
        projected[name] = outlines
    if not all(projected.values()):
        return
    for i, (box, label, score) in enumerate(boxes["front-wide"]):
        x, y, w, h = np.asarray(box) / 2
        if label not in (2, 5, 7) or not (8 < w < 36 and 9 < h < 32 and 1 < x < 319 - w and 1 < y < 178 - h):
            continue
        roofs = []
        for outlines in projected.values():
            matches = [
                top for left, top, right, bottom in outlines
                if abs(bottom - y - h) < 1.6 and y + 3 < top < y + 0.65 * h
                and abs(left - x) < 0.30 * w and abs(right - x - w) < 0.30 * w
                and 0.63 * w < right - left < 1.15 * w
            ]
            if len(matches) == 1:
                roofs.extend(matches)
        if len(roofs) != 2 or abs(roofs[0] - roofs[1]) > 1.4:
            continue
        roof = min(roofs)
        # Retain visible wheels and the detector's horizontal extent. Two
        # projections alone cannot distinguish a second overlapping vehicle.
        patch = semantic["front-wide"][math.ceil(y):int(roof), math.ceil(x + 0.1 * w):int(x + 0.9 * w)]
        if patch.size >= 18 and np.mean(patch < 11) >= 0.80:
            boxes["front-wide"][i] = ([2 * x, 2 * roof, 2 * w, 2 * (y + h - roof)], label, score)


def unsupported_wide_hit(hit, semantic):
    # The wide lens may fit a handful of distant pixels to traffic. Check the
    # same patch at higher magnification before assigning a near-field range.
    if not semantic or hit["camera"] != "front-wide" or hit["kind"] not in VEHICLES:
        return False
    x, y, width, height = hit["box"]
    interior = {**hit, "box": [x + 0.18 * width, y + 0.20 * height, 0.64 * width, 0.65 * height]}
    for name in ("front-main", "front-narrow"):
        p = project_detection(interior, name)
        if p is None or p[0] < 2 or p[1] < 2 or p[2] > 318 or p[3] > 178:
            return False
        x, y, right, bottom = p
        crop = semantic[name][int(y):int(bottom), int(x):int(right)]
        if (
            crop.size < 48
            or np.mean(np.isin(crop, [0, 1, 2, 8, 10])) < 0.90
            or np.mean((crop >= 13) & (crop <= 16)) > 0.05
        ):
            return False
    return True


def image_agreement(previous, current):
    scores = []
    for name in previous.keys() & current.keys():
        a, b = previous[name][0], current[name][0]
        w = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
        h = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
        scores.append(w * h / max(1, a[2] * a[3] + b[2] * b[3] - w * h))
    return max(scores, default=0)


def fuse(hits):
    groups = []
    for hit in sorted(hits, key=lambda h: ("body" not in h, -h["score"])):
        best = None
        cost = 1.0
        for group in groups:
            if hit["camera"] in group["views"]:
                continue
            if "body" in hit and "body" in group:
                if hit["body"] is group["body"]:
                    best = group
                    break
                continue
            d = gate(hit, group)
            if {hit["kind"], group["kind"]} == {"bicycle", "motorcycle"} and np.linalg.norm(hit["p"] - group["p"]) < 1.0:
                agreement = max(reprojection_match(h, hit) for h in group["members"])
                if agreement >= 0.45:
                    d = 1.0 - agreement
            if hit["kind"] in VEHICLES and group["kind"] in VEHICLES:
                delta = np.linalg.norm(hit["p"] - group["p"])
                if delta < max(7.0, 0.55 * np.linalg.norm(hit["p"])):
                    agreement = max(
                        max(reprojection_match(h, hit), reprojection_match(hit, h)) for h in group["members"]
                    )
                    if agreement >= 0.45:
                        d = min(d, 1.0 - agreement)
                    elif all(h["camera"].startswith("front-") for h in [hit, *group["members"]]):
                        # Co-located frontal lenses must agree on angular extent.
                        continue
            if d < cost:
                best, cost = group, d
        if best is None:
            groups.append(
                {
                    **hit,
                    "views": {hit["camera"]},
                    "weight": hit["score"],
                    "members": [hit],
                    "boxes": {hit["camera"]: (hit["box"], hit["score"])} if "box" in hit else {},
                }
            )
        else:
            if {hit["kind"], best["kind"]} == {"bicycle", "motorcycle"}:
                best["cycleAmbiguous"] = True
            weight = best["weight"] + hit["score"]
            if hit["kind"] == "surface":
                best["p"] = min((hit["p"], best["p"]), key=clearance)
            else:
                best["p"] = (best["p"] * best["weight"] + hit["p"] * hit["score"]) / weight
            best["members"].append(hit)
            best["views"].add(hit["camera"])
            if "box" in hit:
                best["boxes"][hit["camera"]] = (hit["box"], hit["score"])
            best["weight"] = weight
    return groups


def body_image_box(body, name):
    """Visible envelope of a fitted vehicle, clipped to the calibrated image frustum."""
    cx, cz = body["center"]
    theta = math.radians(body["axisDeg"])
    right = np.array([-1, 1, 1, -1]) * body["widthM"] / 2
    along = np.array([-1, -1, 1, 1]) * body["lengthM"] / 2
    dx = right * math.cos(theta) + along * math.sin(theta)
    dz = along * math.cos(theta) - right * math.sin(theta)
    mount = RIG[name]["position"]
    height = body["heightM"]
    roof = 0.60 if height < 1.8 else 0.88
    x = cx + np.concatenate([dx, roof * dx, 0.68 * dx]) + mount[0]
    z = cz + np.concatenate([dz, roof * dz, 0.68 * dz]) - mount[2]
    y = np.repeat([0.39, height, 0.0], 4) + body["roadHeightRelativeM"] - mount[1]
    sy, cy, sp, cp, focal = OPTICS[name]
    forward = sy * x + cy * z
    depth = cp * forward + sp * y
    # Keep near-plane intersections for a car straddling a side camera.
    verts = np.column_stack([cy * x - sy * z, cp * y - sp * forward, depth])
    visible = list(verts[depth >= 0.12])
    for i, j in BODY_EDGES:
        if (depth[i] < 0.12) != (depth[j] < 0.12):
            visible.append(verts[i] + (verts[j] - verts[i]) * ((0.12 - depth[i]) / (depth[j] - depth[i])))
    if len(visible) < 3:
        return None
    pts = np.array(visible)
    uv = np.column_stack((160 + focal * pts[:, 0] / pts[:, 2], 90 - focal * pts[:, 1] / pts[:, 2]))
    hull = cv2.convexHull(uv.astype(np.float32))
    area, contour = cv2.intersectConvexConvex(hull, IMAGE_RECT)
    if area < 4 or contour is None:
        return None
    pts = contour.reshape(-1, 2)
    return [*pts.min(0), *pts.max(0)]


def supports_merged_views(body, boxes):
    """Do not merge a detection outside the reconstructed body's field of view.

    The fitter may drop a clipped or low-score view. In that case its
    worst-view score says nothing about that rectangle. Reproject the
    fit into every supplied camera before discarding a separate track.
    """
    if body["cameraCount"] == len(boxes):
        return True
    for name, ((x, y, width, height), _) in boxes.items():
        projected = body_image_box(body, name)
        if projected is None:
            return False
        left, top, right, bottom = projected
        if min(right, x + width) <= max(left, x) or min(bottom, y + height) <= max(top, y):
            return False
    return True


def align_moving_body(body, boxes, velocity, previous, heading):
    """Resolve a clipped vehicle's heading when its measured motion also explains the image."""
    if not body or body.get("wheelViews") or body.get("stereoFaceViews") or min(np.linalg.norm(velocity), np.linalg.norm(previous)) < 2.8:
        return
    motion = math.atan2(*velocity)
    if math.cos(motion - math.atan2(*previous)) < 0.98:
        return
    angle = math.degrees(motion - heading) % 180
    difference = abs((angle - body["axisDeg"] + 90) % 180 - 90)
    if difference < 6 or difference > 55 or not any(
        x < 4 or x + w > 316 or y + h > 176 for (x, y, w, h), _ in boxes.values()
    ):
        return
    aligned = {**body, "axisDeg": round(angle, 1)}
    # Check every measured silhouette at the same centre and dimensions.
    # A vehicle actually turning across us can disagree with its past velocity.
    for name, ((x, y, w, h), _) in boxes.items():
        scores = []
        for candidate in (body, aligned):
            rect = body_image_box(candidate, name)
            if rect is None:
                scores.append(0.0)
                continue
            l, t, r, b = rect
            shared = max(0, min(r, x + w) - max(l, x)) * max(0, min(b, y + h) - max(t, y))
            scores.append(shared / max(1, (r - l) * (b - t) + w * h - shared))
        if scores[1] < max(0.35, scores[0] - 0.035):
            return
    body.update(axisDeg=aligned["axisDeg"], source="camera boxes and measured travel direction")


def merge_duplicate_bodies(rows, merged):
    # A partial side view can be metres away from the other camera's contact
    # point. Require agreement with the fitted physical body AND its projection.
    anchors = sorted(
        (r for r in rows if r.get("body") and r["ageS"] == 0),
        key=lambda r: (-r["body"]["cameraCount"], -r["body"]["boxIoU"]),
    )
    projections = {}
    for fresh in anchors:
        if fresh["id"] in merged:
            continue
        body = fresh["body"]
        angle = math.radians(body["axisDeg"])

        def body_offset(point):
            dx, dz = np.subtract(point, body["center"])
            side = abs(dx * math.cos(angle) - dz * math.sin(angle))
            along = abs(dx * math.sin(angle) + dz * math.cos(angle))
            return side - body["widthM"] / 2, along - body["lengthM"] / 2

        for r in rows:
            if r is fresh or r["id"] in merged or r["kind"] not in VEHICLES:
                continue
            if (
                r["ageS"] == 0
                and r.get("body")
                and (r["body"]["cameraCount"], r["body"]["boxIoU"]) > (body["cameraCount"], body["boxIoU"])
            ):
                continue
            side, along = body_offset((r["rightM"], r["forwardM"]))
            common = r["imageBoxes"].keys() & fresh["imageBoxes"].keys()
            if r["ageS"] > 0:
                # Contacts can switch from bumper to flank. A reliable coasting
                # centre deep inside a freshly measured body is the same vehicle.
                tolerance = 0.15 if common and body["cameraCount"] >= 2 and body["boxIoU"] >= 0.70 else 0.0
                inside = max(side, along) < tolerance
                if r.get("body") and r["ageS"] <= 0.4:
                    predicted = r["body"]
                    yaw_delta = abs((predicted["axisDeg"] - body["axisDeg"] + 90) % 180 - 90)
                    inside |= yaw_delta < 35 and max(body_offset(predicted["center"])) < -0.12
                if inside:
                    merged[r["id"]] = fresh
                continue  # Old image boxes belong to a different exposure.
            if common or side > 0.7 or along > 1.2:
                # Two separate silhouettes in a shared exposure are distinct.
                continue
            for name, (x, y, w, h) in r["imageBoxes"].items():
                key = (fresh["id"], name)
                if key not in projections:
                    projections[key] = body_image_box(body, name)
                rect = projections[key]
                if rect is None:
                    continue
                l, t, rr, b = rect
                overlap = max(0, min(rr, x + w) - max(l, x)) * max(0, min(b, y + h) - max(t, y))
                union = (rr - l) * (b - t) + w * h - overlap
                coverage = overlap / (w * h)
                iou = overlap / max(1, union)
                # An edge-clipped rear view may expose only a corner of the body.
                # Resolve its partial silhouette with the second fit and the paint
                # measured by the two disjoint sets of cameras.
                same_corner = (
                    coverage >= 0.50 and iou >= 0.45 and body["cameraCount"] >= 2
                    and (x < 4 or x + w > 316) and r.get("body") is not None
                    and max(body_offset(r["body"]["center"])) < -0.18
                    and abs((r["body"]["axisDeg"] - body["axisDeg"] + 90) % 180 - 90) < 24
                    and "paintRgb" in fresh and "paintRgb" in r
                    and max(abs(a - b) for a, b in zip(fresh["paintRgb"], r["paintRgb"])) <= 16
                )
                if same_corner or (iou >= 0.38 and coverage >= 0.63):
                    merged[r["id"]] = fresh
                    fresh["imageBoxes"].update(r["imageBoxes"])
                    fresh["views"] = sorted(fresh["imageBoxes"])
                    break


def measured_velocity(history, body, heading, road_axis):
    """Measure motion from matched centres, or contacts in a common camera."""
    points = list(history)
    slopes = []
    for i, (t, point, center, views) in enumerate(points):
        for then, old_point, old_center, old_views in points[:i]:
            if t - then < 0.39 or not views & old_views or points[-1][0] - t > 0.45:
                continue
            # A van can be 20 m away in the narrow lens and fit a 14 m body
            # in a single wide exposure. Differencing those monocular ranges
            # produces an oncoming vehicle. Compare like measurements.
            if center is not None and old_center is not None and views == old_views:
                slopes.append((center - old_center) / (t - then))
            else:
                slopes.append((point - old_point) / (t - then))
    if not slopes:
        return None
    velocity = np.median(slopes, axis=0)
    if body and road_axis is not None and body["boxIoU"] >= 0.65:
        angle = (body["axisDeg"] - road_axis + 90) % 180 - 90
        if abs(angle) < 22:
            # Monocular range jitter in an oblique view also looks like lateral
            # motion. Use the road and measured body axes only when they agree.
            yaw = heading + math.radians(road_axis + 0.25 * angle)
            normal = np.array([math.cos(yaw), -math.sin(yaw)])
            transverse = np.asarray(slopes) @ normal
            sideways = float(velocity @ normal)
            scatter = np.median(np.abs(transverse - np.median(transverse)))
            noise = 0.20 + scatter + (0.60 if len(slopes) < 5 else 0)
            velocity -= normal * np.clip(sideways, -noise, noise)
    return np.clip(velocity, -36.0, 36.0)


class SurroundScene:
    def __init__(self):
        self.tracks = {}
        self.riders = {}
        self.next_id = 1
        self.traffic_trails = TrafficTrails()
        self.recent_hazard = None
        self.covered_side = {"left": 0, "right": 0}

    def update(self, cameras, detections, pose, time, ego_speed, semantic=None, roadbeds=(), visible_floor=None,
               rear_panel=None, markings=(), registered=None):
        x, z, heading = pose
        sn, cs = math.sin(heading), math.cos(heading)
        rotation = np.array([[cs, sn], [-sn, cs]])
        origin = np.array([x, z])
        hits = observations(cameras, detections, semantic)
        if registered:
            for hit in hits:
                body = registered.get((hit["camera"], tuple(hit.get("box", ()))))
                if body is not None:
                    hit["body"] = body
        side_visibility = {}
        for side in self.covered_side:
            view = side + "-pillar"
            evidence = [h for h in hits if h["camera"] == view and h.get("opaqueSide")]
            self.covered_side[side] = min(4, self.covered_side[side] + 1) if evidence else 0
            if self.covered_side[side] >= 2:
                nearest = min(evidence, key=lambda h: clearance(h["p"]))
                if continuous_shoulder(side, markings, cameras, nearest["color"], hits):
                    # Keep the measured surface points in the swept-body checks.
                    continue
                side_visibility[side] = dict(
                    view=view,
                    source="upright surface clips the lower camera edge",
                    groundRangeUpperBoundM=round(clearance(nearest["p"]), 2),
                    bottomCoverage=nearest["lowerCoverage"],
                )
                wall = measure_side_wall(side, markings, nearest["color"], cameras, semantic, RIG)
                if wall is not None:
                    side_visibility[side]["stereoWall"] = wall
                elif not any(h["camera"] in (view, side+"-repeater") and h.get("box")
                             and clearance(h["p"]) < 5 for h in hits):
                    margin = measure_roadside(side, markings, nearest["color"], cameras, RIG)
                    if margin is not None:
                        side_visibility[side]["observedMargin"] = margin
        rejected = {tuple(hit["box"]) for hit in hits if unsupported_wide_hit(hit, semantic)}
        groups = fuse([hit for hit in hits if hit["camera"] != "front-wide" or tuple(hit.get("box", ())) not in rejected])
        for group in groups:
            if vegetation_in_other_lenses(group, semantic, RIG):
                # Preserve the observed obstruction for path checks, without
                # extrapolating detector-box jitter as a person running into traffic.
                group["kind"] = "vegetation"
        lamps = lamp_components(cameras)
        if rear_panel:
            for name, pair in rear_panel["lamps"].items():
                lamps[name].extend(pair)
        directions = body_line_directions(cameras, semantic, RIG, detections) if semantic else None
        hubs = None
        car_hubs = None

        def measured_body(kind, point, boxes):
            nonlocal hubs, car_hubs
            near_bus = kind == "bus" and boxes and np.linalg.norm(point) < 18
            clipped_truck = kind == "truck" and len(boxes) >= 2 and np.linalg.norm(point) < 13 and any(
                name.startswith("front-") and (x < 3 or x + w > 317) and h > 45
                for name, ((x, y, w, h), _) in boxes.items()
            )
            if near_bus or clipped_truck:
                if hubs is None:
                    hubs = bus_hubs(cameras, RIG, ground_point)
                measured = axle_body(hubs, boxes, body_image_box, cameras=cameras, rig=RIG)
                if measured:
                    measured["lastAxlePairS"] = time
                    return measured
            arguments = (kind, point, boxes, RIG, semantic, road_heading(point, roadbeds), lamps, directions)
            body = fit_body(*arguments)
            wide = boxes.get("front-wide")
            broad_side = wide and wide[0][2] >= 55 and wide[0][3] >= 30
            clipped_front = len(boxes) >= 2 and any(
                name.startswith("front-") and (x < 3 or x+w > 317) and h > 30
                for name, ((x, y, w, h), _) in boxes.items()
            )
            if kind == "car" and np.linalg.norm(point) < 12 and (clipped_front or broad_side):
                if car_hubs is None:
                    car_hubs = wheel_hubs(cameras, RIG, ground_point, CAR)
                measured = axle_body(car_hubs, boxes, body_image_box, CAR, cameras=cameras, rig=RIG, semantic=semantic)
                if measured and (clipped_front or measured.get("rimConfirmationViews")):
                    return measured
            if (not semantic or len(boxes) < 3 or np.linalg.norm(point) > 12
                    or (body and body["worstViewIoU"] >= 0.74 and body["boxIoU"] >= 0.78)):
                return body
            front = {k: b for k, b in boxes.items() if k.startswith("front-")}
            flank = {k: b for k, b in boxes.items() if k.endswith("pillar")}
            if len(front) < 2 or not flank or any(
                x > 3 and x + w < 317 and y + h < 177 for (x, y, w, h), _ in boxes.values()
            ):
                return body
            # The two windshield focal lengths and the independent pillar
            # viewpoint see different portions of a close body. Require the
            # same paint before refitting its shared physical extent.
            a, b = paint_color(cameras, semantic, front), paint_color(cameras, semantic, flank)
            if a is None or b is None or np.max(np.abs(np.subtract(a, b))) > 23:
                return body
            candidate = fit_body(*arguments, silhouette_fit=True)
            if (candidate and candidate["cameraCount"] >= 3 and candidate["worstViewIoU"] >= 0.72
                    and candidate["boxIoU"] >= 0.76 and (not body or (
                        candidate["worstViewIoU"] > body["worstViewIoU"] + 0.03
                        and candidate["boxIoU"] >= body["boxIoU"]
                    ))):
                return candidate
            return body

        # A long side can cover the right edge of one image and the left edge
        # of the next. Its two bottom-centre rays hit different parts of one
        # body. Require a single 3D fit to explain both clipped image boxes.
        for i, g in enumerate(groups):
            if not g or g["kind"] not in VEHICLES or np.linalg.norm(g["p"]) > 14:
                continue

            def at_seam(boxes):
                return any(b[0] < 4 or b[0] + b[2] > 316 for b, _ in boxes.values())

            for j in range(i + 1, len(groups)):
                other = groups[j]
                if not other or other["kind"] not in VEHICLES or g["views"] & other["views"]:
                    continue
                if not (at_seam(g["boxes"]) or at_seam(other["boxes"])):
                    continue
                separation = np.linalg.norm(g["p"] - other["p"])
                long_side = separation > 5.2
                if long_side:
                    if separation > 9 or "bus" not in (g["kind"], other["kind"]) or not semantic:
                        continue
                    # On a close bus, rays in the front and side lenses may
                    # land near different axles. Require agreeing paint before
                    # testing one long body against all the current images.
                    a = paint_color(cameras, semantic, g["boxes"])
                    b = paint_color(cameras, semantic, other["boxes"])
                    if a is None or b is None or np.max(np.abs(np.subtract(a, b))) >= 22:
                        continue
                weight = g["weight"] + other["weight"]
                p = (g["weight"] * g["p"] + other["weight"] * other["p"]) / weight
                boxes = g["boxes"] | other["boxes"]
                kind = "bus" if long_side else g["kind"]
                body = measured_body(kind, p, boxes)
                similar = False
                if body and semantic and body["worstViewIoU"] >= 0.61 and body["boxIoU"] >= 0.66:
                    a = paint_color(cameras, semantic, g["boxes"])
                    b = paint_color(cameras, semantic, other["boxes"])
                    similar = a is not None and b is not None and np.max(np.abs(np.subtract(a, b))) < 27
                matches = body and (body["worstViewIoU"] >= 0.67 or similar)
                if long_side:
                    matches = body and body["lengthM"] >= 8 and body["worstViewIoU"] >= 0.74
                if matches and body["cameraCount"] >= 2 and supports_merged_views(body, boxes):
                    g.update(kind=kind, p=p, weight=weight, boxes=boxes, views=g["views"] | other["views"], body=body)
                    groups[j] = None
        groups = [g for g in groups if g]
        for g in groups:
            if g["kind"] in VEHICLES:
                if not g.get("body"):
                    g["body"] = measured_body(g["kind"], g["p"], g["boxes"])
                if g["body"]:
                    # A matched wheel remains a camera observation when its
                    # detector box disappears. Compare the same axle centres.
                    g["views"].update(g["body"].get("rimConfirmationViews", ()))
                g["paint"] = paint_color(cameras, semantic, g["boxes"]) if semantic else None
        register_exposed_corners(groups, ground_point, body_image_box)
        self.tracks = {i: t for i, t in self.tracks.items() if time - t["seen"] <= 0.65}
        # Keep a bus associated through detector clipping while its wheels
        # or a calibrated stereo view still measure its position.
        for tid, track in self.tracks.items():
            previous = track["body"]
            if not previous or ("lastAxlePairS" not in previous and track["kind"] != "bus"):
                continue
            predicted = (track["worldCenter"] + (time - track["seen"]) * track["velocity"] - origin) @ rotation
            if np.linalg.norm(predicted) > 19:
                continue
            angle = previous["axisDeg"] + math.degrees(track["yawAtExposure"] - heading)
            body = None
            if "lastAxlePairS" in previous:
                if hubs is None:
                    hubs = bus_hubs(cameras, RIG, ground_point)
                body = follow_bus_axles(previous, predicted, angle, hubs, time)
            if (body is None and track.get("paint") is not None and previous["lengthM"] >= 8
                    and 1.1 < abs(predicted[0]) < 6 and 3 < predicted[1] < 16
                    and abs(math.cos(math.radians(angle))) > 0.80
                    and ((track["velocity"] @ rotation)[1] < -0.7 or previous.get("stereoFaceViews"))):
                body = measure_bus_face(cameras, RIG, predicted, previous, track["paint"])
            if body is None:
                continue
            if any("measuredTrack" in g and math.dist(g["body"]["center"], body["center"]) < 1.5 for g in groups):
                continue
            candidates = [g for g in groups if g["kind"] in VEHICLES and "measuredTrack" not in g]
            projected = {}
            for name in {name for g in candidates for name in g["boxes"]}:
                rect = body_image_box(body, name)
                if rect is not None:
                    x, y, right, bottom = rect
                    projected[name] = ([x, y, right - x, bottom - y], 1)
            score, idx = max(((image_agreement(projected, g["boxes"]), i) for i, g in enumerate(candidates)),
                             default=(0., -1))
            if score > .55:
                group = candidates[idx]
            else:
                group = dict(kind="bus", boxes={}, views=set(), score=track["score"],
                             color=None, paint=track["paint"])
                groups.append(group)
            if not (group.get("body") or {}).get("wheelbaseM"):
                group["body"] = body
            center = np.asarray(group["body"]["center"])
            yaw = math.radians(group["body"]["axisDeg"])
            axis = np.array([math.sin(yaw), math.cos(yaw)])
            side = np.array([axis[1], -axis[0]])
            half_length, half_width = body["lengthM"] / 2, body["widthM"] / 2
            group["p"] = (center - axis * np.clip(center @ axis, -half_length, half_length)
                          - side * np.clip(center @ side, -half_width, half_width))
            group["kind"] = "bus"
            group["views"].update(body.get("stereoFaceViews") or body["wheelViews"])
            group["measuredTrack"] = tid
        matches = []
        for tid, track in self.tracks.items():
            age = time - track["seen"]
            pred = (track["pos"] + track["velocity"] * age - origin) @ rotation
            for j, g in enumerate(groups):
                if "measuredTrack" in g:
                    if g["measuredTrack"] == tid:
                        matches.append((-1, tid, j))
                    continue
                cost = gate(g, {**track, "p": pred})
                if ({g["kind"], track["kind"]} == {"bicycle", "motorcycle"} and age < 0.26
                        and np.linalg.norm(g["p"] - pred) < 1.0):
                    agreement = image_agreement(track["boxes"], g["boxes"])
                    if agreement >= 0.45:
                        cost = 1.0 - agreement
                # Bottom-centre rays hit different faces as a car passes a
                # camera seam. Associate reconstructed body centres whenever
                # both observations support an extent.
                if track["worldCenter"] is not None and g.get("body") and compatible(g, track):
                    predicted = (track["worldCenter"] + track["velocity"] * age - origin) @ rotation
                    delta = np.asarray(g["body"]["center"]) - predicted
                    radius = max(1, np.linalg.norm(predicted))
                    along = delta @ predicted / radius
                    across = (delta[0] * predicted[1] - delta[1] * predicted[0]) / radius
                    cost = min(
                        cost, math.hypot(along / (1.8 + 0.07 * radius), across / (1.0 + 0.025 * radius))
                    )
                if (
                    g["kind"] in VEHICLES
                    and compatible(g, track)
                    and age < 0.26
                    and np.linalg.norm(g["p"] - pred) < 3.0 + 20 * age
                ):
                    agreement = image_agreement(track["boxes"], g["boxes"])
                    if agreement >= 0.45:
                        cost = min(cost, 1.0 - agreement + 0.03 * np.linalg.norm(g["p"] - pred))
                if cost < 1.5:
                    matches.append((cost, tid, j))
        used, assigned = set(), {}
        for _, tid, j in sorted(matches):
            if tid not in used and j not in assigned:
                used.add(tid)
                assigned[j] = tid
        for j, group in enumerate(groups):
            pos = rotation @ group["p"] + origin
            body = group.get("body")
            world_center = rotation @ np.asarray(body["center"]) + origin if body else None
            sample = (time, pos, world_center, group["views"])
            history = self.tracks[assigned[j]]["history"] if j in assigned else deque(maxlen=8)
            while history and time - history[0][0] > 1.5:
                history.popleft()
            history.append(sample)
            if j in assigned:
                track = self.tracks[assigned[j]]
                dt = max(0.001, time - track["seen"])
                innovation = pos - (track["pos"] + track["velocity"] * dt)
                if world_center is not None and track["worldCenter"] is not None:
                    delta = world_center - (track["worldCenter"] + track["velocity"] * dt)
                else:
                    delta = innovation
                if world_center is not None and track["worldCenter"] is not None and dt < 0.45:
                    distance = np.linalg.norm(group["p"])
                    if distance > 5 and np.linalg.norm(delta) < 1.3 + 0.045 * distance:
                        # A partial roof or tire can move a monocular fit even while its
                        # real car is stationary. Filter metre-space centres in odometry
                        # coordinates, preserving fast reacquisition at close clearances.
                        world_center = world_center - 0.48 * delta
                        body["center"] = np.round((world_center - origin) @ rotation, 2).tolist()
                        previous = track["body"]["axisDeg"] + math.degrees(track["yawAtExposure"] - heading)
                        turn = (body["axisDeg"] - previous + 90) % 180 - 90
                        body["axisDeg"] = round((previous + 0.52 * turn) % 180, 1)
                velocity = track["velocity"] + 0.26 * delta / dt
                if group["kind"] in VEHICLES:
                    measured = measured_velocity(history, body, heading, road_heading(group["p"], roadbeds))
                    if measured is not None:
                        if track["count"] >= 4:
                            # Limit implausible velocity jumps between exposures,
                            # retaining enough acceleration for an emergency stop.
                            change = measured - track["velocity"]
                            measured = track["velocity"] + change * min(1.0, 9.5 * dt / max(0.01, np.linalg.norm(change)))
                        align_moving_body(body, group["boxes"], measured, track["velocity"], heading)
                        velocity = measured
                    elif track["count"] >= 3:
                        velocity = track["velocity"]
                pos = pos - 0.23 * innovation
                velocity = np.clip(velocity, -36.0, 36.0)
                seen_count = track["count"] + 1
                confirmed = track["confirmed"]
                tid = assigned[j]
            else:
                velocity = np.zeros(2)
                tid, self.next_id = self.next_id, self.next_id + 1
                seen_count = 1
                confirmed = -math.inf
            if len(group["views"]) > 1:
                confirmed = time
            if group["kind"] == "vegetation":
                velocity = np.zeros(2)
            exposures = self.tracks[tid]["windshield"] if tid in self.tracks else None
            registration = None
            if group["kind"] in VEHICLES and any(view in group["boxes"] for view in WINDSHIELDS):
                if exposures is None:
                    exposures = deque(maxlen=8)
                # A car emerging from behind another grows in the image even
                # at constant range. Only compare unobstructed silhouettes.
                visible = {} if body and body.get("occludedSide") else group["boxes"]
                exposures.append((time, origin, rotation, visible))
                if visible:
                    registration = grade_registration(body, (pos - origin) @ rotation, velocity, exposures, RIG, OPTICS)
                    contact, motion = registration or (pos, velocity)
                    optical = approaching_velocity(body, exposures, motion, RIG, OPTICS)
                    if optical is not None:
                        registration = (contact, optical)
            previous = self.tracks.get(tid, {})
            mixed = group.get("cycleAmbiguous") or {group["kind"], previous.get("kind")} == {"bicycle", "motorcycle"}
            self.tracks[tid] = dict(
                pos=pos,
                velocity=velocity,
                history=history,
                windshield=exposures,
                registration=registration,
                kind=group["kind"],
                mixedCycleAt=time if mixed else previous.get("mixedCycleAt", -math.inf),
                seen=time,
                views=sorted(group["views"]),
                score=group["score"],
                color=group["color"],
                count=seen_count,
                confirmed=confirmed,
                body=body,
                worldCenter=world_center,
                yawAtExposure=heading,
                boxes=group["boxes"],
                paint=group.get("paint"),
            )
        rows, threats, cleared = [], [], []
        for tid, t in self.tracks.items():
            age = time - t["seen"]
            if age > 0.001 and t["kind"] in VEHICLES and len(t["views"]) == 1:
                if t["count"] < 3 and time - t["confirmed"] > 0.65:
                    continue
                if not t["body"] and age > 0.21:
                    continue
            contact, motion = t["registration"] or (t["pos"], t["velocity"])
            p = (contact + age * motion - origin) @ rotation
            v = motion @ rotation - [0, ego_speed]
            dx, dz = map(float, p)
            gap = clearance(p)
            projected = min(clearance(p + v * horizon) for horizon in (0.3, 0.6, 0.9))
            known_motion = t["count"] >= 3
            # A single ambiguous coloured patch cannot command the car to stop.
            supported = time - t["confirmed"] <= 0.6 or (t["kind"] != "surface" and known_motion)
            if t["kind"] == "surface" and not supported:
                continue
            side = ("right" if dx > 0 else "left") if abs(dx) > 0.65 else "center"
            radius = 0.30 if t["kind"] in ("pedestrian", "bicycle", "motorcycle") else 0.80
            if t["kind"] == "surface":
                radius = 0.0  # This point is already on the visible face.
            near_side = abs(dx) > 0.60 and -1.6 < dz < 7 and gap - radius < 1.30
            danger = (
                supported
                and age <= 0.25
                and near_side
                and (
                    gap - radius < 0.38
                    or (known_motion and projected - radius < 0.30 and projected < gap - 0.12)
                )
            )
            # Crossing traffic can enter ahead of the bumper without first
            # entering the close side band. Require observed lateral movement.
            crossing = (
                known_motion
                and t["kind"] != "surface"
                and age <= 0.25
                and 2.3 < dz < 18
                and abs(dx) > HALF_WIDTH
                and dx * v[0] < -0.7
                and gap - radius > 0.4
                and projected - radius < 0.30
            )
            row = dict(
                id=tid,
                kind=t["kind"],
                rightM=round(dx, 2),
                forwardM=round(dz, 2),
                relativeRightMps=round(float(v[0]), 2) if known_motion else None,
                relativeForwardMps=round(float(v[1]), 2) if known_motion else None,
                confidence=round(t["score"], 2),
                views=t["views"],
                ageS=round(age, 2),
            )
            if t["kind"] in VEHICLES and np.linalg.norm(t["velocity"]) < 0.5:
                # A consistent ground contact in a shared camera distinguishes
                # a standing road user from a brief noisy zero-speed estimate.
                last, point, _, common = t["history"][-1]
                earliest = last
                for stamp, old, _, views in reversed(t["history"]):
                    common = common & views
                    if not common or earliest - stamp > 0.26 or np.linalg.norm(old - point) > 0.35:
                        break
                    earliest = stamp
                row["stationaryObservedS"] = round(last - earliest, 2)
            rows.append(row)
            if time - t["mixedCycleAt"] <= 0.61:
                row["cycleAmbiguous"] = True
            row["imageBoxes"] = {k: box for k, (box, _) in t["boxes"].items()}
            if t["paint"] is not None:
                row["paintRgb"] = t["paint"]
            if t["body"] is not None:
                if age < 0.001:
                    row["body"] = t["body"]
                else:
                    center = (t["worldCenter"] + age * motion - origin) @ rotation
                    row["body"] = {
                        **t["body"],
                        "center": np.round(center, 2).tolist(),
                        "axisDeg": round(
                            (t["body"]["axisDeg"] + math.degrees(t["yawAtExposure"] - heading)) % 180, 1
                        ),
                        "source": "last observed body, odometry prediction",
                    }
                    if visible_floor and visible_floor(row["body"]):
                        cleared.append(tid)
                        rows.pop()
                        continue
                if (
                    t["kind"] in ("bus", "truck")
                    and t["body"]["lengthM"] < 6
                    and t["body"]["cameraCount"] >= 2
                ):
                    row["detectorClass"] = t["kind"]
                    row["kind"] = "car" if t["body"]["lengthM"] < 5 else "truck"
            if danger or crossing:
                threats.append(
                    dict(
                        id=tid,
                        side=side,
                        clearanceM=round(max(0.0, gap - radius), 2),
                        views=t["views"],
                        kind=t["kind"],
                        crossing=bool(crossing),
                    )
                )
        for tid in cleared:
            del self.tracks[tid]
        self.riders = {tid: item for tid, item in self.riders.items() if time - item[0] <= 0.61}
        merged = associate_riders(rows, semantic or {}, project_detection, self.riders, time)
        # An unclassified visible flank supports a semantic vehicle seen in the same view.
        for surface in (r for r in rows if r["kind"] == "surface" and r["ageS"] <= 0.25):
            candidates = [
                (
                    math.hypot(
                        surface["rightM"] - r["rightM"],
                        surface["forwardM"] - r["forwardM"],
                    ),
                    r["id"],
                    r,
                )
                for r in rows
                if r["kind"] in VEHICLES and set(r["views"]) & set(surface["views"])
            ]
            if candidates:
                distance, tid, target = min(candidates)
                if distance <= 1.5:
                    merged[surface["id"]] = target
                    target["boundary"] = dict(
                        rightM=surface["rightM"],
                        forwardM=surface["forwardM"],
                        views=surface["views"],
                        ageS=surface["ageS"],
                    )
        merge_duplicate_bodies(rows, merged)
        riders = {r["id"]: r["kind"] for r in rows if r.get("riderObserved")}
        for warning in threats:
            target = merged.get(warning["id"])
            while target and target["id"] in merged:
                target = merged[target["id"]]
            if target:
                warning.update(id=target["id"], kind=target["kind"])
            elif warning["id"] in riders:
                warning["kind"] = riders[warning["id"]]
        rows = [r for r in rows if r["id"] not in merged]
        rows.sort(key=lambda r: clearance((r["rightM"], r["forwardM"])))
        self.corner_candidates = len(threats)
        hazard = min(threats, key=lambda h: h["clearanceM"], default=None)
        if hazard:
            self.recent_hazard = (time, hazard)
        elif self.recent_hazard:
            seen, last = self.recent_hazard
            current = next((r for r in rows if r["id"] == last["id"]), None)
            if time - seen <= 0.65 and current and current["ageS"] > 0:
                # A nearby body that drops out of view still occupies the swept
                # path until the short prediction expires or fresh evidence clears it.
                margin = (
                    0.0 if current["kind"] == "surface" else (0.80 if current["kind"] in VEHICLES else 0.30)
                )
                gap = clearance((current["rightM"], current["forwardM"])) - margin
                if gap < 1.3:
                    hazard = {**last, "clearanceM": round(max(0.0, gap), 2), "predicted": True}
        # Preserve every observed actor in the displayed scene before adding
        # distant context. A crowd at the pillars must not evict both lead cars.
        local = [r for r in rows if abs(r["rightM"]) < 16 and -13 < r["forwardM"] < 36]
        selected = {r["id"] for r in local}
        output = (local + [r for r in rows if r["id"] not in selected])[:48]
        if hazard and all(r["id"] != hazard["id"] for r in output):
            output[-1] = next(r for r in rows if r["id"] == hazard["id"])
        self.traffic_trails.update(output, origin, rotation, time, ego_speed)
        return dict(
            tracks=output, trackedCount=len(rows), cornerHazard=hazard, occludedSides=side_visibility,
            rejectedWideBoxes=sorted(rejected),
        )
