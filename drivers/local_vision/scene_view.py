"""Render exactly the reconstructed road evidence used by the driving policy."""

import base64

import cv2
import numpy as np

from .road_scene import CELL, GROUND, WALK, X, Z

# RGB. Unknown space stays dark; foreground occlusion is distinct from pavement.
COLORS = np.array(
    [
        [27, 34, 42],
        [76, 89, 99],
        [112, 103, 97],
        [46, 53, 63],
        [223, 229, 224],
        [224, 185, 78],
        [238, 232, 203],
    ],
    np.uint8,
)


def draw_scene(grid, scene, choice=None, *, texture=None):
    scale = 4
    canvas = cv2.resize(COLORS[grid], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if texture is not None:
        # Preserve the actual appearance of observed asphalt and curbs.
        # Occluded areas never receive pixels from a vertical vehicle face.
        ground = np.isin(grid, [*GROUND, WALK])
        colored = COLORS[grid].copy()
        colored[ground] = (0.23 * texture[ground] + 0.77 * colored[ground]).astype(np.uint8)
        canvas = cv2.resize(colored, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def pt(x, z):
        return tuple(round(v) for v in ((x / CELL + 48) * scale, (112 - z / CELL) * scale))

    def line(points, color, width=1):
        if len(points) > 1:
            cv2.polylines(
                canvas,
                [np.array([pt(x, z) for x, z in points], np.int32)],
                False,
                color,
                width,
                cv2.LINE_AA,
            )

    def label(x, z, msg, color):
        cv2.putText(canvas, msg, pt(x, z), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (14, 20, 26), 3, cv2.LINE_AA)
        cv2.putText(canvas, msg, pt(x, z), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    evidence = scene.get("map")
    if evidence:
        # Vector roadbed is an explicit navigation prior. Absence of a live
        # ground return never promotes an occluded cell to traversable space.
        palette = np.zeros_like(canvas)
        palette[:] = (24, 34, 41)
        for bed in evidence["roadbeds"]:
            cv2.fillConvexPoly(palette, np.array([pt(*p) for p in bed], np.int32), (51, 64, 72))
        for arm in (
            [] if evidence.get("includesSurroundings") else (scene.get("junction") or {}).get("arms", [])
        ):
            a, b = np.asarray(arm["start"]), np.asarray(arm["end"])
            delta = b - a
            distance = np.linalg.norm(delta)
            if distance < 1:
                continue
            normal = np.array([delta[1], -delta[0]]) / distance
            half = 1.6 * max(1, arm["inLanes"] + arm["outLanes"])
            poly = [a - normal * half, b - normal * half, b + normal * half, a + normal * half]
            cv2.fillConvexPoly(palette, np.array([pt(*v) for v in poly], np.int32), (51, 64, 72))
        visible = cv2.resize(
            np.isin(grid, [*GROUND, WALK]).astype(np.uint8),
            canvas.shape[1::-1],
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        canvas = np.where(visible[:, :, None], canvas, palette)
        if "recentSurfacePng" in evidence:
            recent = cv2.imdecode(
                np.frombuffer(base64.b64decode(evidence["recentSurfacePng"]), np.uint8), cv2.IMREAD_GRAYSCALE
            )
            for kinds, color in ((GROUND, (69, 82, 90)), ([WALK], (94, 91, 86))):
                mask = cv2.resize(
                    np.isin(recent, kinds).astype(np.uint8),
                    canvas.shape[1::-1],
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                canvas[mask & ~visible] = color
        for boundary in evidence["boundaries"]:
            a, b = np.array(boundary["points"])
            length = np.linalg.norm(b - a)
            if length < 0.05:
                continue
            unit = (b - a) / length
            color = (218, 177, 83) if boundary["kind"] == "median" else (149, 167, 173)
            for d in np.arange(0, length, 1.7):
                line([a + unit * d, a + unit * min(length, d + 0.85)], color, 1)
            for p in boundary["evidence"]:
                p = np.array(p)
                line(
                    [p - unit * 0.54, p + unit * 0.54],
                    (255, 213, 100) if boundary["kind"] == "median" else (231, 242, 239),
                    2,
                )
        for mark in evidence.get("markings", []):
            line(mark["points"], (247, 207, 93) if mark["kind"] == "yellow" else (223, 235, 233), 2)
    for arm in (
        [] if evidence and evidence.get("includesSurroundings") else (scene["junction"] or {}).get("arms", [])
    ):
        a, b = np.array(arm["start"]), np.array(arm["end"])
        for t in np.arange(0, 1, 0.19):
            line([a + (b - a) * t, a + (b - a) * min(1.0, t + 0.09)], (121, 139, 155), 1)
    for i in (2, 3):
        for a, b in zip(scene["lane"], scene["lane"][1:]):
            if a[i + 2] != "route prior" and b[i + 2] != "route prior":
                line([(a[i], a[1]), (b[i], b[1])], (200, 196, 152), 1)
    line([(p[0], p[1]) for p in scene["lane"]], (114, 191, 191), 2)
    plan = next((p for p in scene["plans"] if p["name"] == choice), None)
    if plan and choice not in ("yield", "back_off"):
        line([(x, z) for _, x, z in plan["timed"]], (76, 247, 181), 4)
    elif plan and choice == "back_off":
        line(plan["path"], (76, 247, 181), 4)
    signal = scene.get("signal") or {}
    aspects = {"red": (255, 94, 86), "amber": (251, 193, 68), "green": (72, 231, 152)}
    bar = signal.get("lineAt")
    if bar is not None:
        dx, dz = signal["approachDirection"]
        x, z = bar
        for offset in (-1.5, -0.5, 0.5):
            line(
                [(x + dz * offset, z - dx * offset), (x + dz * (offset + 0.65), z - dx * (offset + 0.65))],
                (213, 224, 234),
                3,
            )
    for head in signal.get("heads", []):
        x, z = head["at"]
        if X[0] < x < X[-1] and Z[-1] < z < Z[0]:
            color = aspects.get(head["aspect"], (165, 174, 180))
            cv2.circle(canvas, pt(x, z), 6, (15, 21, 26), -1)
            cv2.circle(canvas, pt(x, z), 4, color, -1)
            if head.get("onApproach"):
                cv2.circle(canvas, pt(x, z), 8, (233, 246, 247), 1)
                label(min(x + 0.9, X[-1] - 5), min(z, Z[0] - 1), head["aspect"].upper(), color)
    for actor in sorted(scene["actors"], key=lambda a: -a["at"][1]):
        x, z = actor["at"]
        if abs(x) > X[-1] + 2 or z < Z[-1] - 2 or z > Z[0] + 2:
            continue
        if any(a in actor["relation"] for a in ("blocking", "crossing", "crosswalk")):
            color = (255, 142, 105)
        elif actor["kind"] in ("pedestrian", "bicycle", "motorcycle"):
            color = (255, 212, 113)
        elif actor["kind"] == "vegetation":
            color = (116, 173, 128)
        else:
            color = (132, 194, 236)
        if actor["ageS"] > 0:
            color = tuple(int(v * 0.7) for v in color)
        forecast = actor["forecast"]
        origin = pt(x, z)
        if forecast:
            line([[x, z], *forecast], color, 1)
        # Positions refer to visible contact points. A silhouette or observed
        # motion can support a directional footprint.
        f = actor["footprint"]
        heading = f["axisDeg"]
        center = pt(*f["center"])
        if heading is not None and actor["kind"] in ("car", "truck", "bus", "bicycle", "motorcycle"):
            dims = (f["widthM"] * scale / CELL, f["lengthM"] * scale / CELL)
            shape = cv2.boxPoints((center, dims, heading)).astype(np.int32)
            fill = actor.get("paintRgb") or tuple(int(v * 0.45) for v in color)
            cv2.fillConvexPoly(canvas, shape, tuple(fill), cv2.LINE_AA)
            cv2.polylines(canvas, [shape], True, color, 2, cv2.LINE_AA)
            # The inner rectangle marks the estimated cabin, without claiming a yaw sign.
            cabin = cv2.boxPoints((center, (dims[0] * 0.63, dims[1] * 0.50), heading)).astype(np.int32)
            cv2.polylines(canvas, [cabin], True, color, 1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, origin, max(4, round(f["widthM"] * scale / CELL / 2)), color, 2, cv2.LINE_AA)
        if (
            "blocking" in actor["relation"]
            or "crossing" in actor["relation"]
            or actor["kind"] in ("pedestrian", "bicycle", "motorcycle")
        ):
            name = "RIDER" if actor.get("cycleAmbiguous") else actor["kind"].upper()
            label(max(X[0] + 0.5, min(x + 1, X[-1] - 7)), z + 0.5, name, color)
    cv2.rectangle(canvas, pt(-0.99, 2.33), pt(0.99, -2.33), (224, 244, 243), -1)
    for side, observation in scene.get("occludedSides", {}).items():
        sign = -1 if side == "left" else 1
        wall = observation.get("stereoWall")
        if wall:
            line([(sign * (wall["faceM"] + wall["slope"] * z), z) for z in (-5, 4)], (245, 198, 133), 3)
            label(sign * wall["faceM"], 4.2, f'WALL {wall["faceM"] - 0.99:.1f} m', (245, 198, 133))
        elif margin := observation.get("observedMargin"):
            x = sign * margin["bodySideLimitM"]
            line([(x, z) for z in margin["observedSpanM"]], (142, 205, 168), 2)
            label(x, 3.8, "SIDE MARGIN", (142, 205, 168))
        else:
            line([(sign * 1.2, -2.33), (sign * 1.2, 2.33)], (252, 176, 95), 3)
    cv2.fillConvexPoly(canvas, np.array([pt(0, 1.75), pt(-0.55, 0.65), pt(0.55, 0.65)]), (33, 67, 75))
    if choice == "yield":
        line([(-1.1, 2.7), (1.1, 2.7)], (255, 160, 103), 4)
    line([(-13, -8.3), (-8, -8.3)], (212, 226, 229), 2)
    label(-13, -7.8, "5 m", (212, 226, 229))
    return canvas
