"""Read small amber and red lamps in tracked windshield boxes over time."""

import math, numpy as np, cv2


def lamp_crop(image, box):
    h, w = image.shape[:2]
    sx = w / 320
    sy = h / 180
    x, y, bw, bh = box
    if bw < 9 or bh < 7 or x < 1 or y < 1 or x + bw > 319 or y + bh > 179:
        return None
    x0 = max(0, round(x * sx))
    y0 = max(0, round(y * sy))
    x1 = min(w, round((x + bw) * sx))
    y1 = min(h, round((y + bh) * sy))
    a = image[y0:y1, x0:x1]
    H, W = a.shape[:2]
    if H < 6 or W < 9:
        return
    b, g, r = cv2.split(a.astype("f4"))
    amber = np.minimum(r - g - 8, g - b - 12)
    red = r - np.maximum(b, g)
    local = np.maximum(
        0,
        r * 0.60
        + g * 0.40
        - cv2.GaussianBlur(r * 0.60 + g * 0.40, (0, 0), max(0.9, min(3.0, 0.08 * W))),
    )
    score = [
        np.maximum(0, amber) * np.minimum(1, r / 175.0) + 0.35 * local,
        np.maximum(0, red) * np.minimum(1, r / 175.0) + 0.3 * local,
    ]
    features = []
    for sc in score:
        for start, end in ((0.02, 0.44), (0.56, 0.98)):
            comp = sc[
                int(0.17 * H) : max(2, int(0.89 * H)),
                int(start * W) : max(1, int(end * W)),
            ]
            if not comp.size:
                return
            v = comp.ravel()
            n = min(4, len(v))
            features.extend(
                (
                    float(np.mean(np.partition(v, -n)[-n:])),
                    float(np.mean(v > 45)),
                    float(np.max(v)),
                )
            )
    return features


def temporal_features(views, track, history, now):
    boxes = track.get("imageBoxes", {})
    f = track.get("body") or {}
    x, z = f.get("center", (track["rightM"], track["forwardM"]))
    yaw = f.get("axisDeg")
    yaw = 0 if yaw is None else yaw
    if (
        track["ageS"] > 0.021
        or not 1.2 < z < 53
        or abs(x) > 14
        or track["kind"] not in ("car", "truck", "bus")
        or track.get("cycleAmbiguous")
    ):
        return
    scores = []
    seen = 0
    areas = []
    for name in ("front-main", "front-narrow", "front-wide"):
        box = boxes.get(name)
        v = lamp_crop(views[name], box) if box else None
        if v is not None:
            seen += 1
            areas.append(box[2] * box[3])
        scores.extend(v or [0.0] * 12)
    if not seen:
        return
    v = np.asarray(scores).reshape(3, 12)
    best = v.max(axis=0)
    key = track["id"]
    past = history.get(key, [])
    past = [
        a
        for a in past
        if 0 < now - a[0] <= 1.25 and abs(z - a[2]) < 10 and abs(x - a[3]) < 2.2
    ]
    if past and now - past[-1][0] > 0.61:
        past = []
    hist = [a[1] for a in past] + [best]
    history[key] = [*past, (now, best, z, x)]
    hist = np.asarray(hist)
    lo = hist.min(0)
    hi = hist.max(0)
    return np.r_[
        scores,
        hi,
        lo,
        hi - lo,
        len(past),
        seen,
        math.log1p(max(areas)),
        x,
        z,
        math.sin(math.radians(yaw)),
        f.get("boxIoU", 0.0),
        f.get("cameraCount", 0),
        track.get("relativeForwardMps") or 0.0,
        track.get("relativeRightMps") or 0.0,
    ]


def features(views, track, history, now):
    f = temporal_features(views, track, history, now)
    if f is None:
        return
    patches = []
    weights = []
    for name in ("front-main", "front-narrow", "front-wide"):
        im = views[name]
        box = track["imageBoxes"].get(name)
        patch = np.zeros((6, 8, 5), dtype="f4")
        weight = 0.0
        if box:
            x, y, w, h = box
            sx = im.shape[1] / 320
            sy = im.shape[0] / 180
            if (
                w >= 9
                and h >= 7
                and x >= 1
                and y >= 1
                and x + w <= 319
                and y + h <= 179
            ):
                a = im[
                    round(y * sy) : round((y + h) * sy),
                    round(x * sx) : round((x + w) * sx),
                ]
                if a.shape[0] >= 6 and a.shape[1] >= 8:
                    mini = (
                        cv2.resize(a, (8, 6), interpolation=cv2.INTER_AREA).astype("f4")
                        / 255.0
                    )
                    b, g, r = cv2.split(mini)
                    lum = 0.299 * r + 0.587 * g + 0.114 * b
                    gray = lum - lum.mean()
                    sat = np.maximum.reduce([b, g, r]) - np.minimum.reduce([b, g, r])
                    patch = np.stack(
                        (gray, r - g, g - b, sat, lum - np.flip(lum, axis=1)), axis=-1
                    )
                    weight = min(90.0, np.sqrt(w * h * sx * sy))
        patches.append(patch)
        weights.append(weight)
    if max(weights) == 0.0:
        return
    # The largest image resolves the light bar and the rear glass. Symmetrizing
    # horizontally makes lane side and cutout direction irrelevant to brake state.
    a = patches[np.argmax(weights)]
    p = (a[:, :4] + a[:, ::-1][:, :4]) * 0.5
    return np.r_[
        f,
        p.ravel(),
        max(weights),
        np.average(np.abs(a[:, :, 0] - np.flip(a[:, :, 0], axis=1))),
    ]


_MODEL = None


def candidate(track):
    body = track.get("body")
    return (
        body
        and track["ageS"] <= 0.021
        and track["kind"] in ("car", "truck", "bus")
        and not track.get("cycleAmbiguous")
        and abs(body["center"][0]) < 12
        and 2 < body["center"][1] < 51
    )


def observe(features):
    """Return strong visual evidence or abstain. Unlit lamps do not establish velocity or right-of-way."""
    global _MODEL
    from .oncoming import estimate

    if _MODEL is None:
        import json
        from pathlib import Path

        _MODEL = json.loads(
            Path(__file__).with_name("brake-observation.json").read_text()
        )
    logits = np.asarray([estimate(model, features) for model in _MODEL["models"]])
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    for k in (1, 2):
        if probs[k] >= _MODEL["cuts"][str(k)]:
            return _MODEL["classes"][k], float(probs[k])
    return None


class BrakeObservations:
    def __init__(self):
        self.history = {}
        self.readings = {}

    def update(self, cameras, tracks, now):
        # One sample per 400 ms, exactly as in the labeled camera archive.
        measure = round(now * 60) % 24 == 0
        self.history = {k: v for k, v in self.history.items() if now - v[-1][0] <= 1.25}
        self.readings = {k: v for k, v in self.readings.items() if now - v[0] <= 0.61}
        for track in tracks:
            if not candidate(track):
                continue
            key = track["id"]
            previous = self.readings.get(key)
            if measure:
                vec = features(cameras, track, self.history, now)
                answer = observe(vec) if vec is not None else None
                if answer is None:
                    self.readings.pop(key, None)
                    continue
                state, prob = answer
                changed = (
                    previous is None or previous[1] != state or now - previous[0] > 0.42
                )
                start = now if changed else previous[2]
                self.readings[key] = (now, state, start, prob)
            reading = self.readings.get(key)
            if reading and reading[0] - reading[2] >= 0.39 and now - reading[0] <= 0.23:
                last, state, start, prob = reading
                track["rearLampObservation"] = dict(
                    state=state,
                    probability=round(prob, 3),
                    observedForS=min(2.0, round(last - start, 1)),
                    ageS=round(now - last, 2),
                )


def describe_lamps(state, query):
    """Use the same final native prompt during feature extraction and live control."""
    if any("rearLampObservation" in actor for actor in state["nearbyRoadUsers"]):
        query["maneuver"]["instructions"] += (
            " Rear lamp states are camera estimates. Follow measured motion and available space. "
            "Lit brakes can belong to a rolling car. Unlit brakes do not mean it is moving."
        )
