"""Measure legal passing gaps previously discarded solely for having a vehicle ahead."""

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
from drivers.local_vision.road_scene import CODES, path_axes
from drivers.local_vision.lane_change import check_change, lane_offset
from drivers.local_vision.lane_traffic import observed_choices
from drivers.local_vision.trajectory_planner import forecast_intersection

TABLE = np.zeros(256, dtype="u1")
for k, c in enumerate(CODES):
    TABLE[ord(c)] = k


def scenes(row):
    sc = row["roadScene"]
    st = row["modelInput"]
    ob = row["observation"]
    nav = ob["routeEstimate"]
    v = st["vehicle"]["wheelSpeedMps"]
    s = sc["signal"]
    if (
        not 1.4 < v < 17
        or sc["occludedSides"]
        or sc["crosswalk"]
        or sc["stopPositionM"] is not None
        or abs(sc["laneOffsetFromItineraryM"]) > 0.3
        or row["plannerState"].get("changeFrom") is not None
        or ob["surround"].get("cornerHazard")
        or (nav.get("nextTurn") or {}).get("distanceM", 1e5) < 100
        or s["aspect"] in ("red", "amber")
        or (s.get("mappedLineM") is not None and s["mappedLineM"] < 40)
        or sc["junction"]
        and -8 < sc["junction"]["distanceM"] < 28
    ):
        return
    lane, opts, actors = sc["lane"], sc["map"]["laneOptions"], sc["actors"]
    gap = ob["vision"]["frontGapM"]
    pitch = next((q["pitch"] for q in opts if q["range"][0] <= 0 <= q["range"][1]), 3.2)
    for side, pair in observed_choices(lane, opts, actors, v, pitch).items():
        offset = lane_offset(opts, side, 22)
        if offset is None:
            continue
        blockers = [
            a
            for a in actors
            if 0 < a["at"][1] < min(38.0, (gap if gap is not None else 32.0) + 6)
            and abs(a["at"][0] - path_axes(lane, a["at"][1])[0] - offset) < 2.15
        ]
        if not blockers:
            continue
        c, other = pair["current"], pair["adjacent"]
        if not c["observedVehicles"] or not other["observedVehicles"]:
            continue
        a, b = c["nearestPaceMps"], other["nearestPaceMps"]
        if min(a if a is not None else -99, b if b is not None else -99) < -0.5:
            continue
        if b < a + 1.0 or other["nearestClearanceM"] < 2.7 + 0.55 * v + v * v / (
            2 * 3.4
        ):
            continue
        grid = TABLE[
            np.frombuffer("".join(sc["surfaceRows"]).encode(), dtype="u1")
        ].reshape(len(sc["surfaceRows"]), -1)
        no = check_change(lane, offset, grid, actors, v, forecast_intersection)
        yield (side, pair, no)


def audit(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    totals = {}
    for seed in (8421, 17389, 29443):
        c = Counter()
        last = {}
        with (out / f"{seed}.jsonl").open("w") as w:
            for sec, z in enumerate(
                json.loads((archive / str(seed) / "sections.json").read_text())[
                    "segments"
                ]
            ):
                for line in (archive / z["directory"] / "drive.jsonl").open():
                    row = json.loads(line)
                    for side, pair, no in scenes(row):
                        c[no or "static checks passed"] += 1
                        f = row["observationFrame"]
                        if no or f - last.get((sec, side), -1000) < 180:
                            continue
                        last[(sec, side)] = f
                        print(
                            json.dumps(
                                dict(
                                    section=sec,
                                    frame=f,
                                    side=side,
                                    pair=pair,
                                    menu=list(row["modelInput"]["feasiblePaths"]),
                                    camera=row["inputSHA256"],
                                )
                            ),
                            file=w,
                        )
                        c["separated intervals"] += 1
        totals[seed] = dict(c)
    (out / "report.json").write_text(json.dumps(totals, indent=2))
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    audit(**vars(p.parse_args()))
