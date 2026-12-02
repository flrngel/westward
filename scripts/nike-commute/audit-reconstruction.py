# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26,<3", "scipy>=1.12,<2", "opencv-python-headless>=4.8,<5"]
# ///
"""Score the recorded camera estimate against simultaneous, evaluator-only simulator snapshots."""

from collections import Counter
import argparse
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
    predicted = [
        a["footprint"]
        for a in scene["actors"]
        if a["kind"] in ("car", "truck", "bus") and nearby(a["footprint"])
    ]
    centers, angles = [], []
    if actual and predicted:
        distances = np.asarray([[math.dist(a["center"], p["center"]) for p in predicted] for a in actual])
        # Penalize out-of-range pairings before matching, so an in-range
        # match cannot be sacrificed merely to shorten a distant assignment.
        rows, cols = linear_sum_assignment(np.where(distances <= 3.0, distances, 1000))
        for row, col in zip(rows, cols):
            if distances[row, col] > 3:
                continue
            centers.append(float(distances[row, col]))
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
    )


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


def audit(path):
    truth = estimates = matches = samples = intersection = union = known = 0
    distance_sum = heading_sum = 0.0
    aspects = Counter()
    head_error_sum = paired_heads = 0
    for line in path.open():
        row = json.loads(line)
        reference = row.get("operatorReference")
        if reference is None:
            continue
        if reference["frame"] != row["observationFrame"]:
            raise ValueError("Camera estimate and simulator reference have different exposure frames")
        n, p, distances, headings, overlap, area = compare(row["roadScene"], reference)
        signal = signal_sample(row["roadScene"], reference)
        if signal:
            actual, observed, error = signal
            aspects[actual, observed] += 1
            if error is not None:
                head_error_sum += error
                paired_heads += 1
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
        roadIoU=ratio(intersection, union),
        actualVehicleObservations=truth,
        predictedVehicleObservations=estimates,
        matchedObservations=matches,
        missed=truth - matches,
        extra=estimates - matches,
        precision=ratio(matches, estimates),
        recall=ratio(matches, truth),
        meanMatchedCentreErrorM=ratio(distance_sum, matches),
        matchedWithHeading=known,
        meanUnsignedAxisErrorDeg=ratio(heading_sum, known),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.drive), indent=2))
