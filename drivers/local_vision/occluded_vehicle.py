"""Locate the exposed front corner of a car partially hidden by another vehicle."""

import math

import numpy as np


def covered_side(target, cover):
    x, y, w, h = target
    left, top, width, height = cover
    right, bottom = left + width, top + height
    if top > y + 0.45 * h or bottom < y + h + 3:
        return 0
    # The near vehicle must hide one edge and leave a measurable strip of the other.
    if left < x and x + 0.18 * w < right < x + w - 3:
        return -1
    if right > x + w and x + 3 < left < x + 0.82 * w:
        return 1
    return 0


def register_exposed_corners(groups, ground_point, project):
    vehicles = [group for group in groups if group.get("body")]
    views = ("front-main", "front-narrow")
    for group in vehicles:
        body = group["body"]
        if (group["kind"] != "car" or body["lengthM"] > 5 or body.get("wheelViews")
                or not 17 < body["center"][1] < 52 or not all(view in group["boxes"] for view in views)):
            continue
        yaw = math.radians((body["axisDeg"] + 90) % 180 - 90)
        if abs(yaw) > math.radians(19):
            continue
        for near in vehicles:
            if (near is group or near["body"]["center"][1] + 5 > group["p"][1]
                    or not all(view in near["boxes"] for view in views)):
                continue
            sides = [covered_side(group["boxes"][view][0], near["boxes"][view][0]) for view in views]
            if not sides[0] or sides[0] != sides[1]:
                continue
            # Check the local road height using a third visible body at a comparable
            # range. The occluded object's own box can fit a fictitious road grade.
            levels = [other["body"]["roadHeightRelativeM"] for other in vehicles
                      if other is not near and other is not group and other["body"]["cameraCount"] >= 2
                      and other["body"]["boxIoU"] >= 0.75
                      and not other["body"].get("occludedSide")
                      and math.dist(other["body"]["center"], group["p"]) < 8]
            if not levels or max(map(abs, levels)) > 0.18 or max(levels) - min(levels) > 0.12:
                continue
            level = float(np.median(levels))
            centers = []
            for view in views:
                x, y, w, h = group["boxes"][view][0]
                u = x + w if sides[0] < 0 else x
                if min(x, y, 320 - x - w, 180 - y - h) < 2:
                    break
                corner = ground_point(view, 320, u, y + h, height=level)
                if corner is None:
                    break
                sn, cs = math.sin(yaw), math.cos(yaw)
                # Tires meet the road inboard of the full bumper overhang.
                centers.append(corner + np.array([sn, cs]) * 0.34 * body["lengthM"]
                               + np.array([cs, -sn]) * sides[0] * body["widthM"] / 2)
            if len(centers) != 2 or math.dist(*centers) > 2.1:
                continue
            center = np.mean(centers, axis=0)
            if not near["body"]["center"][1] + 5 < center[1] <= body["center"][1] + 0.5:
                continue
            candidate = {**body, "center": center.round(2).tolist(), "roadHeightRelativeM": round(level, 2)}
            scores = []
            for view in views:
                box = project(candidate, view)
                if box is None:
                    break
                x, y, w, h = group["boxes"][view][0]
                l, t, r, b = map(float, box)
                exposed_error = abs(r - x - w) if sides[0] < 0 else abs(l - x)
                if exposed_error > max(2.6, w * 0.09) or abs(b - y - h) > 2.5 or t > y + 3:
                    break
                area = max(0, min(r, x + w) - max(l, x)) * max(0, min(b, y + h) - max(t, y))
                scores.append(area / max(1, (r - l) * (b - t) + w * h - area))
            if len(scores) == 2:
                candidate.update(source="exposed corner behind observed vehicle",
                                 occludedSide="left" if sides[0] < 0 else "right", cameraCount=2,
                                 boxIoU=round(sum(scores) / 2, 3), worstViewIoU=round(min(scores), 3))
                group["body"] = candidate
                break
