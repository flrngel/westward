"""Measure whether a forward range is corroborated as a same-lane motor vehicle."""
import json
import math
from pathlib import Path

MOTORS = {"car", "truck", "bus"}
MODEL = None


def features(obj, other, tracks, wide, bands, speed, previous):
    """No absolute position, route, simulator identities or future frames."""
    x, y, w, h = obj["imageBox"]
    gap = obj["gapM"]
    match = next((t for t in tracks if t["ageS"] == 0 and
                  t.get("imageBoxes", {}).get("front-wide" if wide else "front-main") == obj["imageBox"]), {})
    body = match.get("body", {})
    side, z = body.get("center", (50, 100))
    yaw = abs((body.get("axisDeg", 0) + 90) % 180 - 90)
    # Look for another in-lane footprint at this range. Independent tracks
    # projected to the same pixel can be the source of the second view.
    peers = [t["body"] for t in tracks if t.get("body") and t["ageS"] <= .21
             and t["body"]["center"][1] > 1 and abs(t["body"]["center"][0]) < 2.25]
    nearest = min((p["center"][1] - p["lengthM"]/2 - 2.33 for p in peers), default=100)
    focal = 160 / math.tan(math.radians(60 if wide else 25))
    height = h * (gap + 1.67) / focal
    width = w * (gap + 1.67) / focal
    pavement = [b for b in bands if b["forwardRangeM"][0] < gap + 4]
    support = [d for d in previous if d is not None]
    return [
        height, width, min(b["livePavementFraction"] for b in pavement),
        max(b["occludedFraction"] for b in pavement), speed, len(support),
        min((abs(gap - g) for g in support), default=100), min(support, default=100)-gap,
        int(wide), gap, abs(obj["rightM"]), obj["confidence"], int(obj["kind"] == "car"),
        abs(x + w/2 - 160) / max(w, 1), y + h, w, h, w / max(h, 1), int("trackId" in obj),
        min(80., (other["gapM"] if other else 100) - gap), len(match.get("views", [])),
        body.get("boxIoU", 0), abs(side), z - gap, yaw, nearest - gap,
        abs(match.get("relativeRightMps") or 0), abs(match.get("relativeForwardMps") or 0),
        int(bool(body.get("wheelViews"))),
    ]


def probability(model, vector):
    logit = model["bias"]
    for tree in model["trees"]:
        index = 0
        while len(node := tree[index]) > 1:
            col, threshold, left, right = node
            index = left if vector[col] <= threshold else right
        logit += node[0]
    return 1 / (1 + math.exp(-logit))


def provisional(obj, other, tracks, wide, bands, speed, previous):
    global MODEL
    if not obj or obj["kind"] not in MOTORS or obj["gapM"] < 6 or obj.get("trackId") is not None:
        return False
    if MODEL is None:
        MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
    vector = features(obj, other, tracks, wide, bands, speed, previous)
    return eligible(vector) and probability(MODEL, vector) >= MODEL["threshold"]


def eligible(vector):
    # Require live pavement, a moving car and no recent corroborating range.
    return vector[4] > 2.5 and vector[2] >= .90 and vector[3] <= .035 and vector[6] > 2.
