"""Measure vehicle motion from calibrated windshield silhouettes and onboard odometry."""

import math

import numpy as np


def visible_box(box):
    x, y, w, h = box
    return min(w, h) >= 9 and min(x, y, 320 - x - w, 180 - y - h) >= 3


WINDSHIELDS = ("front-main", "front-narrow", "front-wide")


def silhouette_pairs(exposures, views, max_age, aspect_tolerance):
    now, _, _, boxes = exposures[-1]
    for then, old_origin, old_rotation, old_boxes in exposures:
        dt = now - then
        if not 0.39 <= dt <= max_age:
            continue
        for view in views:
            if view not in boxes or view not in old_boxes:
                continue
            current, previous = boxes[view][0], old_boxes[view][0]
            if not (visible_box(current) and visible_box(previous)):
                continue
            u, _, w, h = current
            old_u, _, old_w, old_h = previous
            if abs((w / h) / (old_w / old_h) - 1) >= aspect_tolerance:
                continue
            scale = math.sqrt((w / old_w) * (h / old_h))
            yield view, dt, old_origin, old_rotation, u + w / 2, old_u + old_w / 2, scale


def approaching_velocity(body, exposures, velocity, rig, optics):
    """Bound an approaching vehicle's velocity by the expansion of its visible face."""
    if not body or body.get("cameraCount", 0) < 2 or body.get("boxIoU", 0) < 0.73 or body["worstViewIoU"] < 0.65:
        return None
    x, z = body["center"]
    yaw = (body["axisDeg"] + 90) % 180 - 90
    if not (10 < z < 38 and abs(x) < 0.43 * z and abs(yaw) < 24):
        return None
    angle = math.radians(yaw)
    extent = (body["lengthM"] * abs(math.cos(angle)) + body["widthM"] * abs(math.sin(angle))) / 2
    _, origin, rotation, _ = exposures[-1]
    center = origin + rotation @ [x, z]
    slopes, lenses, intervals = [], set(), set()
    for view, dt, old_origin, old_rotation, u, old_u, scale in silhouette_pairs(exposures, WINDSHIELDS, 1.41, 0.1):
        mount_z = rig[view]["position"][2]
        depth = z - mount_z - extent
        old_depth = depth * scale
        # Use front-face depth for image expansion. Its offset from the
        # centre cancels when measuring horizontal motion in the same lens.
        old_x = x + ((old_u - 160) * old_depth - (u - 160) * depth) / optics[view][-1]
        old_center = old_origin + old_rotation @ [old_x, old_depth + mount_z + extent]
        slopes.append((center - old_center) / dt)
        lenses.add(view)
        intervals.add(dt)
    if len(intervals) < 2 or len(slopes) < 3:
        return None
    observed = np.median(slopes, axis=0)
    scatter = np.median(np.linalg.norm(np.asarray(slopes) - observed, axis=1))
    vx, vz = observed @ rotation
    if scatter > 1.65 or velocity @ observed <= 0 or vz >= -2 or abs(vx) > 0.38 * abs(vz):
        return None
    error = velocity - observed
    tolerance = 0.55 + scatter + (0.65 if len(lenses) == 1 else 0)
    return observed + error * min(1.0, tolerance / max(0.001, np.linalg.norm(error)))


def grade_registration(body, point, velocity, exposures, rig, optics):
    if not body or body.get("cameraCount", 0) < 2 or body.get("worstViewIoU", 0) < 0.72 or not exposures:
        return None
    center = np.asarray(body["center"])
    x, z = center
    if not 14 < z < 52 or abs(x) > 0.45 * z or abs(point[1] - z) < body["lengthM"] / 2 + 1.5:
        return None
    _, origin, rotation, boxes = exposures[-1]
    if not ("front-main" in boxes and "front-narrow" in boxes):
        return None

    # Box scale measures depth change independently of where a wheel ray hits
    # a flat road. Compare full silhouettes of similar aspect in the same lens.
    slopes, lenses = [], set()
    for view, dt, old_origin, old_rotation, u, old_u, scale in silhouette_pairs(exposures, WINDSHIELDS[:2], 1.25, 0.12):
        mount_x, _, mount_z = rig[view]["position"]
        depth = z - mount_z
        old_depth = depth * scale
        bearing = (x + mount_x) / depth + (old_u - u) / optics[view][-1]
        prior = old_origin + old_rotation @ [old_depth * bearing - mount_x, old_depth + mount_z]
        slopes.append((origin + rotation @ center - prior) / dt)
        lenses.add(view)
    if not slopes:
        return None
    observed = np.median(slopes, axis=0)
    scatter = np.median(np.linalg.norm(np.asarray(slopes) - observed, axis=1))
    if scatter > 2:
        return None
    delta = velocity - observed
    limited_history = len(slopes) < 3 or len(lenses) < 2
    uncertainty = 1.3 + scatter + (2.7 if limited_history else 0.5)
    corrected = observed + delta * min(1.0, uncertainty / max(0.001, np.linalg.norm(delta)))
    if limited_history and (velocity @ observed <= 0 or np.linalg.norm(velocity) < np.linalg.norm(observed)):
        corrected = velocity

    # An uphill tire ray can land metres beyond even the far bumper. Restore
    # the visible contact only if the fitted road height puts it on this body.
    mount_x, height, mount_z = rig["front-main"]["position"]
    mount = np.array([-mount_x, mount_z])
    level = body.get("roadHeightRelativeM", 0)
    contact = point
    if 0.12 < level < height and point[1] > z + body["lengthM"] / 2:
        raised = mount + (point - mount) * ((height - level) / height)
        angle = math.radians(body["axisDeg"])
        si, cs = math.sin(angle), math.cos(angle)
        dx, dz = raised - center
        along = dx * si + dz * cs
        across = dx * cs - dz * si
        if abs(along) <= body["lengthM"] / 2 + 0.35 and abs(across) <= body["widthM"] / 2 + 0.35:
            contact = raised
    return origin + rotation @ contact, corrected
