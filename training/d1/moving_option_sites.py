"""Independent physical rollout sites for D1 in moving traffic, excluding prior samples."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import collect_native_option_clock as clock
from fit_pedal_step import PARENT


def moving(source, seed, earlier):
    old = {json.loads(line)["input"]["frame"] for line in (earlier / str(seed) / "examples.jsonl").open()}
    groups = defaultdict(list)
    count = 0
    with source.open() as f:
        for line in f:
            r = json.loads(line)
            d = r["decisionInterval"]
            fr = r["observationFrame"]
            if (
                r["revision"] != PARENT
                or r["operator"]["trafficSeed"] != seed
                or d["authority"] not in ("model", "guard")
            ):
                raise ValueError("Expected independent original D1")
            if fr in old or not d["modelCalled"]:
                continue
            s = r["modelInput"]
            menus = set(s["feasiblePaths"])
            motion = menus & {"proceed", "slow_for_traffic"}
            if (
                len(motion) != 1
                or menus - {"yield", "creep", "keep_right"} - motion
                or "yield" not in menus
                or not 1 <= s["vehicle"]["wheelSpeedMps"] <= 16
                or s["road"]["signalForOurApproach"] in ("red", "amber")
                or d["maneuver"] not in motion | {"yield"}
            ):
                continue
            name = next(iter(motion))
            bucket = int(r["observation"]["routeEstimate"]["stationM"] // 250)
            groups[(bucket, name, d["maneuver"] == "yield")].append((r["inputSHA256"], fr))
            count += 1
    candidates = sorted(
        (rank, h, fr, k, hold)
        for (_, k, hold), records in groups.items()
        for rank, (h, fr) in enumerate(sorted(records))
    )
    chosen = {}
    for hold in (True, False):
        limit = (64 if seed == 11003 else 22) + len(chosen)
        for _, _, fr, k, is_hold in candidates:
            if hold == is_hold and len(chosen) < limit and all(abs(fr - t) >= 60 for t in chosen):
                chosen[fr] = k
    return count, chosen


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "earlier", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    args = p.parse_args()
    clock.run(args.source, args.out, args.url, selector=lambda s, k: moving(s, k, args.earlier))
