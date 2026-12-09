# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "scipy>=1.12,<2", "opencv-python-headless==4.14.0.94"]
# ///
"""Score the recorded camera estimate against simultaneous, evaluator-only simulator snapshots."""

from collections import Counter
import argparse
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def road_mask(polygons):
    mask = np.zeros((144, 96), np.uint8)
    for polygon in polygons:
        points = np.asarray(polygon)
        pixels = np.column_stack((47.5 + points[:, 0] / 0.30, 111.5 - points[:, 1] / 0.30))
        cv2.fillPoly(mask, [np.rint(pixels * 16).astype(np.int32)], 1, shift=4)
    return mask[11:112]


def compare(scene, reference):
    def nearby(body):
        x, z = body["center"]
        return abs(x) < 11 and -2 < z < 25

    actual = [a for a in reference["actors"] if a["kind"] in ("car", "van", "bus") and nearby(a)]
    tracked = [
        a
        for a in scene["actors"]
        if a["kind"] in ("car", "truck", "bus") and nearby(a["footprint"])
    ]
    predicted = [a["footprint"] for a in tracked]
    centers, angles, forecasts = [], [], {}
    if actual and predicted:
        distances = np.asarray([[math.dist(a["center"], p["center"]) for p in predicted] for a in actual])
        # Penalize out-of-range pairings before matching, so an in-range
        # match cannot be sacrificed merely to shorten a distant assignment.
        rows, cols = linear_sum_assignment(np.where(distances <= 3.0, distances, 1000))
        for row, col in zip(rows, cols):
            if distances[row, col] > 3:
                continue
            centers.append(float(distances[row, col]))
            actor, truth = tracked[col], actual[row]
            if truth.get("actorId") is not None and len(actor.get("forecast", [])) >= 2:
                # The trajectory is a displacement of the visible contact. Apply
                # it to the fitted body centre when scoring the physical car.
                forecasts[truth["actorId"]] = [
                    c + future - at for c, future, at in zip(predicted[col]["center"], actor["forecast"][1], actor["at"])
                ]
            axis = predicted[col]["axisDeg"]
            if axis is not None:
                angles.append(abs((actual[row]["axisDeg"] - axis + 90) % 180 - 90))
    observed = road_mask(scene["map"]["roadbeds"])
    real = road_mask(reference["pavement"])
    return (
        len(actual),
        len(predicted),
        centers,
        angles,
        int((observed & real).sum()),
        int((observed | real).sum()),
        forecasts,
    )


def forecast_errors(forecasts, origin, reference):
    """Compare 2 s body positions in the coordinate frame of the original exposure."""
    current = reference["observerPose"]
    sine, cosine = math.sin(current["yawRad"]), math.cos(current["yawRad"])
    old_sine, old_cosine = math.sin(origin["yawRad"]), math.cos(origin["yawRad"])
    for actor in reference["actors"]:
        prediction = forecasts.get(actor["actorId"])
        if prediction is None:
            continue
        right, forward = actor["center"]
        dx = current["x"] - origin["x"] - cosine * right + sine * forward
        dz = current["z"] - origin["z"] + sine * right + cosine * forward
        future = [old_sine * dz - old_cosine * dx, old_sine * dx + old_cosine * dz]
        yield abs(prediction[0] - future[0]), math.dist(prediction, future)


def ratio(a, b):
    return round(a / b, 4) if b else None


def signal_sample(scene, reference):
    # Independent near-approach labels only. Unknown observations stay in the denominator.
    ahead = [
        h
        for h in reference.get("signals", [])
        if h["onRoute"]
        and math.cos(math.radians(h["facingDeg"])) > 0.65
        and -3 <= h["stopLine"][1] <= 45
        and abs(h["stopLine"][0]) < 8
    ]
    if not ahead:
        return None
    light = min(ahead, key=lambda h: h["stopLine"][1])
    signal = scene.get("signal") or {}
    reading = signal.get("observed") if signal.get("associated") else None
    errors = [math.dist(h["at"], light["center"]) for h in signal.get("heads", []) if h.get("onApproach")]
    return light["aspect"], reading or "unknown", min(errors, default=None)


def surface_counts(scene, pavement):
    live = np.array([list(row) for row in scene["surfaceRows"]])[11:112]
    road_codes = list("awyc")
    observed = np.isin(live, road_codes)
    supported = observed.copy()
    recent = scene["map"].get("recentSurfacePng")
    if recent is not None:
        history = cv2.imdecode(np.frombuffer(base64.b64decode(recent), np.uint8), cv2.IMREAD_GRAYSCALE)[
            11:112
        ]
        supported |= np.isin(history, [1, 4, 5, 6]) & np.isin(live, list("?o"))
    truth = road_mask(pavement).astype(bool)
    return np.array([[np.sum(mask & truth), mask.sum(), truth.sum()] for mask in (observed, supported)])


def surface_metrics(counts):
    hit, seen, truth = map(int, counts)
    return dict(precision=ratio(hit, seen), recall=ratio(hit, truth), iou=ratio(hit, seen + truth - hit))


def audit(path):
    truth = estimates = matches = samples = intersection = union = known = 0
    distance_sum = heading_sum = 0.0
    camera_counts = np.zeros((2, 3), dtype=np.int64)
    surface_samples = history_samples = 0
    aspects = Counter()
    head_error_sum = paired_heads = 0
    pending = {}
    forecast_count = 0
    lateral_error = position_error = 0.0
    for line in path.open():
        row = json.loads(line)
        reference = row.get("operatorReference")
        if reference is None:
            continue
        if reference["frame"] != row["observationFrame"]:
            raise ValueError("Camera estimate and simulator reference have different exposure frames")
        n, p, distances, headings, overlap, area, forecasts = compare(row["roadScene"], reference)
        frame = reference["frame"]
        if "observerPose" in reference:
            if frame in pending:
                targets, pose = pending[frame]
                for lateral, distance in forecast_errors(targets, pose, reference):
                    lateral_error += lateral
                    position_error += distance
                    forecast_count += 1
            pending = {end: data for end, data in pending.items() if end > frame}
            pending[frame + 120] = (forecasts, reference["observerPose"])
        signal = signal_sample(row["roadScene"], reference)
        if signal:
            actual, observed, error = signal
            aspects[actual, observed] += 1
            if error is not None:
                head_error_sum += error
                paired_heads += 1
        if "surfaceRows" in row["roadScene"]:
            camera_counts += surface_counts(row["roadScene"], reference["pavement"])
            surface_samples += 1
            history_samples += "recentSurfacePng" in row["roadScene"]["map"]
        truth += n
        estimates += p
        matches += len(distances)
        distance_sum += sum(distances)
        known += len(headings)
        heading_sum += sum(headings)
        intersection += overlap
        union += area
        samples += 1
    if not samples:
        raise ValueError("No synchronized operatorReference snapshots in this recording")
    return dict(
        referenceSamples=samples,
        approachSignals=dict(
            region="Nearest route stop line from 3 m behind to 45 m ahead on the incoming approach.",
            referenceSamples=sum(aspects.values()),
            correct=sum(n for (actual, read), n in aspects.items() if actual == read),
            confusion=[dict(actual=a, observed=b, samples=n) for (a, b), n in sorted(aspects.items())],
            localizedSamples=paired_heads,
            meanMatchedHeadErrorM=ratio(head_error_sum, paired_heads),
        ),
        region="Motor vehicles within 11 m lateral, from 2 m behind to 25 m ahead. One-to-one centres within 3 m.",
        mapRegion="Mapped road footprint versus simulator pavement in the forward 30 m, 28.8 m wide.",
        roadIoU=ratio(intersection, union),  # Historical name for pre-trip map footprint IoU.
        pretripMapPavementIoU=ratio(intersection, union),
        cameraPavement=dict(
            samples=surface_samples,
            recentHistorySamples=history_samples,
            live=surface_metrics(camera_counts[0]),
            withRecentObservations=surface_metrics(camera_counts[1]),
        ),
        actualVehicleObservations=truth,
        predictedVehicleObservations=estimates,
        matchedObservations=matches,
        missed=truth - matches,
        extra=estimates - matches,
        precision=ratio(matches, estimates),
        recall=ratio(matches, truth),
        meanMatchedCentreErrorM=ratio(distance_sum, matches),
        twoSecondVehicleForecast=dict(
            matchedEndpoints=forecast_count,
            meanAbsoluteLateralErrorM=ratio(lateral_error, forecast_count),
            meanPositionErrorM=ratio(position_error, forecast_count),
        ),
        matchedWithHeading=known,
        meanUnsignedAxisErrorDeg=ratio(heading_sum, known),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.drive), indent=2))
