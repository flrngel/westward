"""Check event-driven intent and score single-frame versus temporal camera geometry on identical exposures."""

import argparse
import collections
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drivers.local_vision.decision_interval import DecisionInterval
from drivers.local_vision.temporal_scene import RoadUserHistory, axis_delta
from drivers.local_vision.local_map import camera_surface_bands
from drivers.local_vision.road_scene import XX, ROAD, OCCLUDED
from drivers.local_vision.vehicle_masks import phantom_windshield


def clearance_regression():
    # A ramp and bridge formed one windshield-sized low-score car detection.
    box = ([-.44, 41.76, 635.52, 324.14], 2, .322)
    views = ("front-main", "front-wide", "front-narrow")
    boxes = {name: [] for name in views}
    boxes["front-main"].append(box)
    segments = {name: (None, np.zeros((48, 80), np.uint8), np.ones((48, 80))) for name in views}
    assert phantom_windshield(*box, segments, boxes)
    segments["front-narrow"][1][28:36, 34:44] = 13
    assert not phantom_windshield(*box, segments, boxes)
    segments["front-narrow"][1][:] = 0
    boxes["front-wide"].append(([210, 120, 210, 175], 2, .7))
    assert not phantom_windshield(*box, segments, boxes)

    # A confirmed opening should end a stale hold, and a newly blocked
    # corridor must invalidate that decision without waiting for a timeout.
    state = dict(vehicle=dict(speedMph=0), navigation=dict(street="A", nextTurn=None),
                 road=dict(signalForOurApproach="unknown", visibleCrosswalk=False,
                           clearingIntersection=True, continueOnAmber=False, constraint=None, occludedSides=[]),
                 feasiblePaths={"yield": {"targetMph": 0}, "proceed": {"targetMph": 30}},
                 temporal=dict(frontGapM=None))
    schedule = DecisionInterval()
    forced, context, reason = schedule.event(0, state, set(), None, None)
    schedule.commit(0, "yield", reason, context, forced, state)
    state["road"]["forwardCorridor"] = {"visiblePavementM": 18}
    forced, context, reason = schedule.event(.4, state, set(), None, None)
    assert reason == "openLane changed"
    schedule.commit(.4, "proceed", reason, context, forced, state)
    del state["road"]["forwardCorridor"]
    assert schedule.event(.6, state, set(), None, None)[2] == "openLane changed"


def regression():
    memory = RoadUserHistory()

    def exposure(t, angle, ego_yaw=0, center=(2, 18), urgent=False):
        actor = dict(
            id=7,
            kind="car",
            at=center,
            forecast=[],
            ageS=0,
            views=["front-main"],
            confidence=0.55,
            stationaryObservedS=0.5,
            footprint=dict(center=center, axisDeg=angle, source="camera ground edge"),
        )
        memory.update([actor], (0, 0, math.radians(ego_yaw)), t, {7} if urgent else set())
        return actor["footprint"]

    exposure(0, 179)
    assert abs(axis_delta(exposure(0.2, 1)["axisDeg"], 179)) < 3
    yawed = exposure(0.4, 162, 18)["axisDeg"]
    assert abs(axis_delta(yawed + 18, 0)) < 2
    noisy = exposure(0.6, 80, 18)["axisDeg"]
    assert abs(axis_delta(noisy, yawed)) < 13
    assert exposure(0.8, 0, center=(0, 3), urgent=True)["center"] == [0, 3]
    follow = RoadUserHistory()
    follow.restore(json.loads(json.dumps(memory.tracks)))
    assert follow.tracks == memory.tracks

    live = np.full(XX.shape, ROAD)
    no_history = np.zeros(XX.shape)
    clear = camera_surface_bands(live, no_history, no_history)
    covered = camera_surface_bands(np.full_like(live, OCCLUDED), live, np.full(XX.shape, 2))
    assert clear[0]["evidenceWeight"] > clear[-1]["evidenceWeight"]
    assert covered[0]["occludedFraction"] == 1 and covered[0]["livePavementFraction"] == 0
    assert 0 < covered[0]["evidenceWeight"] < clear[0]["evidenceWeight"]
    schedule = DecisionInterval()
    state = dict(
        vehicle=dict(speedMph=0),
        navigation=dict(street="A", nextTurn=None),
        road=dict(
            signalForOurApproach="red",
            visibleCrosswalk=False,
            clearingIntersection=False,
            continueOnAmber=False,
            constraint="red",
            occludedSides=[],
        ),
        feasiblePaths={"yield": {"targetMph": 0}},
        temporal=dict(frontGapM=8),
    )
    for i in range(25):
        forced, context, reason = schedule.event(i / 5, state, set(), 8, None)
        tick = schedule.commit(i / 5, "yield", reason, context, forced, state)
        assert not tick["modelCalled"] and tick["newInterval"] == (i == 0)
    state["road"].update(signalForOurApproach="green", constraint=None)
    state["feasiblePaths"]["proceed"] = {"targetMph": 12}
    forced, context, reason = schedule.event(5, state, set(), 8, None)
    assert schedule.commit(5, "proceed", reason, context, forced, state)["modelCalled"]
    assert schedule.event(5.2, state, set(), 8, None)[2] is None
    assert schedule.event(5.4, state, {12}, 3, 1)[2] is not None
    del state["feasiblePaths"]["proceed"]
    assert schedule.event(5.6, state, {12}, 3, 1)[0]


def audit(log):
    compare = runpy.run_path(str(ROOT / "scripts/nike-commute/audit-reconstruction.py"))["compare"]
    counts = collections.Counter()
    rates = [[], []]
    range_rates = collections.defaultdict(lambda: [[], []])
    reference = [([], []), ([], [])]
    yaw = 0
    last = {}
    with log.open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["decisionInterval"]
            counts["controlTicks"] += 1
            counts["modelCalls"] += step["modelCalled"]
            if abs(row["modelInput"]["vehicle"]["speedMph"]) < 1:
                counts["lowSpeedTicks"] += 1
                counts["lowSpeedCalls"] += step["modelCalled"]
            if step["authority"] == "guard":
                assert not row["answers"] and step["maneuver"] == "yield"
                counts["forcedControlTicks"] += 1
            yaw += sum(s["yawRateDegS"] / 60 for s in row["samples"])
            frame = row["observationFrame"]
            scene = row["roadScene"]
            for a in scene["actors"]:
                if a["kind"] not in ("car", "bus", "truck") or a["ageS"] > 0:
                    continue
                angles = [a[k]["axisDeg"] for k in ("observedFootprint", "footprint")]
                if None in angles:
                    continue
                angles = [val + yaw for val in angles]
                prev = last.get(a["id"])
                if prev and frame - prev[0] == 12:
                    for i in (0, 1):
                        rate = abs(axis_delta(angles[i], prev[1][i])) * 5
                        rates[i].append(rate)
                        distance = a["trackEvidence"]["rangeM"]
                        band = "under8m" if distance < 8 else "8to18m" if distance < 18 else "18mAndBeyond"
                        range_rates[band][i].append(rate)
                last[a["id"]] = frame, angles
            if ref := row.get("operatorReference"):
                for i, key in enumerate(("observedFootprint", "footprint")):
                    candidate = {
                        **scene,
                        "actors": [{**a, "footprint": a.get(key, a["footprint"])} for a in scene["actors"]],
                    }
                    _, _, centers, angles, *_ = compare(candidate, ref)
                    reference[i][0].extend(centers)
                    reference[i][1].extend(angles)
    result = dict(counts)
    for i, name in enumerate(("raw", "temporal")):
        center, angle = reference[i]
        result[name] = dict(
            consecutiveFreshPairs=len(rates[i]),
            axisRateP95DegS=round(float(np.percentile(rates[i], 95)), 2) if rates[i] else None,
            axisRateOver150DegS=sum(r > 150 for r in rates[i]),
            matchedCenters=len(center),
            meanCenterErrorM=round(float(np.mean(center)), 3) if center else None,
            matchedAxes=len(angle),
            meanAxisErrorDeg=round(float(np.mean(angle)), 2) if angle else None,
        )
    result["axisRatesByRange"] = {
        band: dict(
            pairs=len(pair[0]),
            rawP95DegS=round(float(np.percentile(pair[0], 95)), 2),
            temporalP95DegS=round(float(np.percentile(pair[1], 95)), 2),
        )
        for band, pair in sorted(range_rates.items())
    }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path, nargs="?")
    args = p.parse_args()
    regression()
    clearance_regression()
    if args.log:
        print(json.dumps(audit(args.log), indent=2))
