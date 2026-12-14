"""Create future leader-motion targets from an independently recorded traffic reference."""

import argparse
import json
import math
from collections import Counter, deque
from pathlib import Path

import numpy as np

from drivers.local_vision.lane_change import lane_offset
from drivers.local_vision.lane_flow import vector
from drivers.local_vision.lane_traffic import lane_evidence
from drivers.local_vision.road_scene import path_axes


def world(ref, a):
    x, z = a["center"]
    p = ref["observerPose"]
    c, s = math.cos(p["yawRad"]), math.sin(p["yawRad"])
    return (p["x"] - c * x + s * z, p["z"] + s * x + c * z)


def collect(base, output, seed):
    dest = output / f"{seed}.npz"
    if dest.exists():
        return
    sections = json.loads((base / str(seed) / "sections.json").read_text())["segments"]
    folders = list(
        dict.fromkeys([base / str(seed)] + [base / s["directory"] for s in sections])
    )
    X = []
    Y = []
    meta = []
    c = Counter()
    for idx, d in enumerate(folders):
        windows = deque()
        anchor = None
        last_frame = None
        for j, line in enumerate((d / "drive.jsonl").open()):
            r = json.loads(line)
            ref = r.get("operatorReference")
            frame = r["observationFrame"]
            if not ref:
                continue
            if ref["frame"] != frame:
                raise ValueError("Mismatched operator frame")
            if anchor is None:
                anchor = frame
            if (frame - anchor) % 120:
                continue
            if last_frame is not None and frame - last_frame != 120:
                windows.clear()
            last_frame = frame
            wpts = {
                a["actorId"]: world(ref, a)
                for a in ref["actors"]
                if a["kind"] not in ("pedestrian", "bike", "loose-bike")
            }
            for w in list(windows):
                pt = wpts.get(w[1])
                dt = frame - w[0]
                if pt is None or dt < 0:
                    windows.remove(w)
                    c["unseen"] += 1
                    continue
                w[2] += math.dist(pt, w[3])
                w[3] = pt
                if dt == 6 * 60:
                    w[4] = w[2]
                if dt >= 12 * 60:
                    windows.remove(w)
                    if dt != 720 or w[4] is None:
                        continue
                    X.append(w[5])
                    Y.append([w[2], w[4], w[2] - w[4]])
                    meta.append([idx, w[0], w[6], w[7]])
                    c["retained"] += 1
            if j % 5:
                continue
            sc = r["roadScene"]
            st = r["modelInput"]
            bus = st["vehicle"]
            lane = sc["lane"]
            v = max(0, bus["wheelSpeedMps"])
            if (
                abs(bus["yawRateDegS"]) > 7
                or abs(sc.get("laneOffsetFromItineraryM", 0)) > 0.55
                or sc["crosswalk"]
                or sc["junction"]
                and abs(sc["junction"]["distanceM"]) < 18
            ):
                continue
            opts = sc["map"]["laneOptions"]
            way = next((w for w in opts if w["range"][0] <= 1 < w["range"][1]), None)
            if not way:
                continue
            pitch = way["pitch"]
            own = lane_evidence(sc["actors"], lane, 0, pitch)
            available = [(s, lane_offset(opts, s, max(30.0, 3 * v))) for s in (-1, 1)]
            available = [(s, x) for s, x in available if x is not None] or [(0, None)]
            for side, shift in available:
                adj = (
                    lane_evidence(sc["actors"], lane, shift, pitch)
                    if shift is not None
                    else {
                        "nearestClearanceM": None,
                        "nearestPaceMps": None,
                        "observedVehicles": 0,
                    }
                )
                pair = {"current": own, "adjacent": adj}
                for direction in (0, side) if side else (0,):
                    inp = vector(st, pair, direction)
                    if inp is None:
                        continue
                    obs = adj if direction else own
                    offset = shift if direction else 0
                    if not 3 <= obs["nearestClearanceM"] <= 34:
                        continue
                    truth = []
                    for a in ref["actors"]:
                        if (
                            a["kind"] in ("pedestrian", "bike", "loose-bike")
                            or abs(math.remainder(a["axisDeg"], 360)) > 35
                        ):
                            continue
                        x, z = a["center"]
                        ang = math.radians(a["axisDeg"])
                        g = (
                            z
                            - 2.33
                            - 0.5
                            * (
                                abs(math.cos(ang)) * a["lengthM"]
                                + abs(math.sin(ang)) * a["widthM"]
                            )
                        )
                        if (
                            z < 0
                            or abs(x - path_axes(lane, z)[0] - offset) > pitch * 0.44
                        ):
                            continue
                        truth.append((max(0, g), a))
                    truth.sort(key=lambda k: k[0])
                    if not truth or abs(truth[0][0] - obs["nearestClearanceM"]) > max(
                        1.2, 0.11 * obs["nearestClearanceM"]
                    ):
                        continue
                    if len(truth) > 1 and truth[1][0] - truth[0][0] < 2.8:
                        continue
                    key = truth[0][1]["actorId"]
                    if key not in wpts:
                        continue
                    windows.append(
                        [
                            frame,
                            key,
                            0.0,
                            wpts[key],
                            None,
                            inp,
                            direction,
                            int(shift is not None),
                        ]
                    )
                    c["matched"] += 1
        print("captured", seed, idx, dict(c), flush=True)
    np.savez_compressed(
        dest, x=np.array(X, "f4"), y=np.array(Y, "f4"), m=np.array(meta, "i4")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in (8421, 17389, 29443):
        collect(args.archive, args.output, seed)
