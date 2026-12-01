"""Render exactly the reconstructed road evidence used by the driving policy."""


import cv2
import numpy as np

from .road_scene import CELL, X, Z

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


def draw_scene(grid, scene, choice=None):
    scale = 4
    canvas = cv2.resize(COLORS[grid], None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def pt(x, z):
        return tuple(round(v) for v in ((x / CELL + 48) * scale, (112 - z / CELL) * scale))

    def line(points, color, width=1):
        if len(points) > 1:
            cv2.polylines(
                canvas, [np.array([pt(x, z) for x, z in points], np.int32)], False, color, width, cv2.LINE_AA
            )

    def label(x, z, msg, color):
        cv2.putText(canvas, msg, pt(x, z), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (14, 20, 26), 3, cv2.LINE_AA)
        cv2.putText(canvas, msg, pt(x, z), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    for arm in (scene["junction"] or {}).get("arms", []):
        a, b = np.array(arm["start"]), np.array(arm["end"])
        for t in np.arange(0, 1, 0.19):
            line([a + (b - a) * t, a + (b - a) * min(1.0, t + 0.09)], (121, 139, 155), 1)
    for i in (2, 3):
        for a, b in zip(scene["lane"], scene["lane"][1:]):
            if a[i + 2] != "route prior" and b[i + 2] != "route prior":
                line([(a[i], a[1]), (b[i], b[1])], (200, 196, 152), 1)
    line([(p[0], p[1]) for p in scene["lane"]], (111, 156, 182), 1)
    plan = next((p for p in scene["plans"] if p["name"] == choice), None)
    if plan and choice not in ("yield", "back_off"):
        line([(x, z) for _, x, z in plan["timed"]], (76, 247, 181), 4)
    elif plan and choice == "back_off":
        line(plan["path"], (76, 247, 181), 4)
    for actor in sorted(scene["actors"], key=lambda a: -a["at"][1]):
        x, z = actor["at"]
        if abs(x) > X[-1] + 2 or z < Z[-1] - 2 or z > Z[0] + 2:
            continue
        if any(a in actor["relation"] for a in ("blocking", "crossing", "crosswalk")):
            color = (255, 142, 105)
        elif actor["kind"] in ("pedestrian", "bicycle"):
            color = (255, 212, 113)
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
            cv2.fillConvexPoly(canvas, shape, tuple(int(v * 0.45) for v in color), cv2.LINE_AA)
            cv2.polylines(canvas, [shape], True, color, 2, cv2.LINE_AA)
            # The inner rectangle marks the estimated cabin, without claiming a yaw sign.
            cabin = cv2.boxPoints((center, (dims[0] * 0.63, dims[1] * 0.50), heading)).astype(np.int32)
            cv2.polylines(canvas, [cabin], True, color, 1, cv2.LINE_AA)
        else:
            cv2.circle(canvas, origin, max(4, round(f["widthM"] * scale / CELL / 2)), color, 2, cv2.LINE_AA)
        if (
            "blocking" in actor["relation"]
            or "crossing" in actor["relation"]
            or actor["kind"] in ("pedestrian", "bicycle")
        ):
            label(max(X[0] + 0.5, min(x + 1, X[-1] - 7)), z + 0.5, actor["kind"].upper(), color)
    cv2.rectangle(canvas, pt(-0.99, 2.33), pt(0.99, -2.33), (224, 244, 243), -1)
    cv2.fillConvexPoly(canvas, np.array([pt(0, 1.75), pt(-0.55, 0.65), pt(0.55, 0.65)]), (33, 67, 75))
    if choice == "yield":
        line([(-1.1, 2.7), (1.1, 2.7)], (255, 160, 103), 4)
    return canvas
