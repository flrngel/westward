"""Associate a clipped windshield corner with a simultaneous two-camera side view."""

import hashlib
import math

import numpy as np
from safetensors import safe_open

FILE = "flank-fusion.safetensors"
SCHEMA = "westward-three-camera-flank-v1"


def meta(parent):
    return {"schema": SCHEMA, "base": hashlib.sha256(parent.read_bytes()).hexdigest()}


def load(path, parent):
    if not path.exists():
        return
    shapes = {"mean": (18,), "scale": (18,), "weights": (18, 3), "offset": (3,)}
    with safe_open(path, framework="numpy") as f:
        keys = set(f.keys())
        if "uncertainty" in keys:
            shapes["uncertainty"] = (1,)
        if f.metadata() != meta(parent) or keys != set(shapes):
            raise ValueError("Incompatible flank projection")
        model = {k: f.get_tensor(k) for k in shapes}
    if (
        any(m.shape != shapes[k] or not np.isfinite(m).all() for k, m in model.items())
        or min(model["scale"]) <= 0
        or ("uncertainty" in model and model["uncertainty"][0] < 0.35)
    ):
        raise ValueError("Invalid flank projection")
    return model


def features(front, side):
    if any(a["kind"] != "car" or a["ageS"] or a.get("cycleAmbiguous") for a in (front, side)):
        return
    if set(front.get("imageBoxes", {})) != {"front-wide"} or not side.get("body"):
        return
    x, z = side["body"]["center"]
    direction = 1 if x > 0 else -1
    cam = "right" if x > 0 else "left"
    names = ["front-wide", cam + "-pillar", cam + "-repeater"]
    if (
        set(side.get("imageBoxes", {})) != set(names[1:])
        or abs(x) > 5.5
        or abs(z) > 2.2
        or abs(front["forwardM"]) > 5
        or max(front["confidence"], side["confidence"]) < 0.4
    ):
        return
    boxes = front["imageBoxes"] | side["imageBoxes"]
    vector = []
    for name in names:
        u, v, w, h = boxes[name]
        if direction < 0:
            u = 320 - u - w
        if w < 20 or h < 22:
            return
        vector.extend([u, v, u + w, v + h])
    if vector[0] < 182 or vector[2] < 316 or vector[6] - vector[4] < 125:
        return
    vector.extend(
        [abs(x), z, abs(front["rightM"]), front["forwardM"], abs(side["rightM"]), side["forwardM"]]
    )
    return vector, direction, boxes


def agreement(body, boxes):
    from .surround_scene import body_image_box

    result = []
    for name, (x, y, w, h) in boxes.items():
        rect = body_image_box(body, name)
        if rect is None:
            result.append(0.0)
            continue
        left, top, right, bottom = map(float, rect)
        area = max(0.0, min(right, x + w) - max(left, x)) * max(0.0, min(bottom, y + h) - max(top, y))
        result.append(area / (w * h + (right - left) * (bottom - top) - area))
    return result


def predict(model, values):
    vector, side, boxes = values
    x, z, axis = map(
        float, ((vector - model["mean"]) / model["scale"]) @ model["weights"] + model["offset"]
    )
    if not (2.6 < x < 4.6 and abs(axis) < 10 and -0.4 < z < 2.4):
        return
    body = {
        "center": [x * side, z],
        "axisDeg": axis * side,
        "widthM": 1.85,
        "lengthM": 4.5,
        "heightM": 1.55,
        "roadHeightRelativeM": 0.0,
        "cameraCount": 3,
        "source": "three-camera flank fit",
    }
    scores = agreement(body, boxes)
    if scores[0] < 0.35 or min(scores[1:]) < 0.5 or sum(scores) < 1.9:
        return
    body.update(boxIoU=sum(scores) / 3, worstViewIoU=min(scores))
    return body


def approve(side, speed, gap):
    # Keep both hypotheses for possible lateral movement and tight following.
    return (
        side["relativeRightMps"] is not None
        and abs(side["relativeRightMps"]) <= 0.5
        and speed >= 0
        and (gap is None or gap >= 2.7 + 0.65 * speed + speed**2 / 7.6)
    )


def update(model, actors, tracks, speed, gap):
    matches = []
    current = {a["id"]: a for a in actors}
    for wide in tracks:
        if wide["id"] not in current or set(wide.get("imageBoxes", {})) != {"front-wide"}:
            continue
        for anchor in tracks:
            if anchor["id"] not in current or not approve(anchor, speed, gap):
                continue
            values = features(wide, anchor)
            if not values:
                continue
            shape = predict(model, values)
            if shape:
                matches.append((wide["id"], anchor["id"], shape))
    for loose, stable, body in matches:
        # Ambiguous pairing must not conceal a distinct car.
        if sum(loose in m[:2] or stable in m[:2] for m in matches) != 1:
            continue
        a = current[stable]
        a["sideCameraFootprint"] = a["footprint"]
        a["footprint"] = body
        a["views"] = sorted(set(a["views"]) | {"front-wide"})
        a["associatedCorner"] = loose
        a["poseAllowanceM"] = a.get("poseAllowanceM", 0.0) + 0.18
        actors.remove(current[loose])


def lateral_clearance(body):
    """Minimum lateral separation of the oriented body and the ego vehicle."""
    yaw = math.radians(body["axisDeg"])
    half = (abs(math.cos(yaw)) * body["widthM"] + abs(math.sin(yaw)) * body["lengthM"]) / 2
    return abs(body["center"][0]) - 0.99 - half


def verified_clearance(model, body, side):
    # Use both cameras' original fit and the joint pose. Project any
    # measured inward motion over the full corner alert horizon.
    inward = min(0.0, math.copysign(1.0, body["center"][0]) * side["relativeRightMps"])
    return float(
        min(lateral_clearance(side["body"]), lateral_clearance(body) - model["uncertainty"][0])
        + 0.9 * inward
    )


def refine_corner(model, packet, count):
    surround = packet["surround"]
    warning = surround["cornerHazard"]
    if (
        count != 1
        or not warning
        or warning.get("predicted")
        or warning["crossing"]
        or warning["views"] != ["front-wide"]
        or warning["kind"] != "car"
    ):
        return
    tracks = surround["tracks"]
    candidate = next((t for t in tracks if t["id"] == warning["id"]), None)
    if not candidate:
        return
    v = packet["vehicle"]["wheelSpeedMps"]
    gap = packet["vision"]["frontGapM"]
    matches = []
    for side in tracks:
        if not approve(side, v, gap):
            continue
        values = features(candidate, side)
        if not values:
            continue
        body = predict(model, values)
        if body:
            matches.append((side, body))
    if len(matches) != 1:
        return
    side, body = matches[0]
    clearance = verified_clearance(model, body, side)
    if clearance > 0.5:
        # A clipped rectangle's bottom centre is on the near face, not
        # the car centre. Do not subtract the actor radius a second time.
        surround["cornerReprojection"] = {
            "original": warning,
            "anchor": side["id"],
            "clearanceM": clearance,
        }
        surround["cornerHazard"] = None
