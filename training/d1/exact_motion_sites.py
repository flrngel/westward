"""Measure short braking decisions with the production controller for exactly one exposure."""

import argparse
import json
from pathlib import Path

from collect_native_option_clock import run
from fit_pedal_step import DEV, PARENT, TRAIN

from drivers.local_vision.compact_d1 import action

SPLIT = {
    "train": {k: TRAIN[k] for k in (135031, 17389, 503011, 503033, 503047, 11003)},
    "validation": {**DEV, 363017: "round347/small/363017/candidate"},
    "test": {
        507013: "round443/starts/507013/reference",
        509017: "round447/starts/509017/reference",
        509033: "round447/starts/509033/reference",
    },
}


def candidate(s):
    if action(s) != "slow_for_traffic":
        return False
    v = s["vehicle"]["wheelSpeedMps"]
    if (
        not 1.0 <= v <= 16
        or s["road"]["signalForOurApproach"] in ("red", "amber")
        or s["road"]["visibleCrosswalk"]
    ):
        return False
    return not any(
        abs(a["rightForwardM"][0]) < 4
        and -2 < a["rightForwardM"][1] < 24
        and a["kind"] not in ("car", "truck", "bus")
        for a in s["nearbyRoadUsers"]
    )


def select(source, seed):
    sites = []
    with source.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            d = row["decisionInterval"]
            if (
                row["observationFrame"] != i * 12
                or d["authority"] not in ("model", "guard")
                or row["revision"] != PARENT
            ):
                raise ValueError("Non-original input")
            if not d["modelCalled"] or not candidate(row["modelInput"]):
                continue
            name = "slow_for_traffic"
            if d["maneuver"] not in ("yield", name):
                continue
            p = row["answers"]["maneuver"]["probabilities"]
            if min(p[name], p["yield"]) < 0.06:
                continue
            sites.append((i * 12, d["maneuver"] == "yield", abs(p[name] - p["yield"]), row["inputSHA256"]))
    # Prefer near ties, reserving at most one label per 1.2 seconds.
    take = {}
    for hold in (True, False):
        limit = 60 if seed == 11003 else 12
        n = 0
        for frame, _, _, _ in sorted((x for x in sites if x[1] == hold), key=lambda t: (t[2], t[3])):
            if any(abs(frame - f) < 72 for f in take):
                continue
            take[frame] = "slow_for_traffic"
            n += 1
            if n >= limit:
                break
    return len(sites), take


def collect(root, out, url):
    seen = set()
    for group in SPLIT.values():
        for seed, name in group.items():
            if seed in seen or seed == 61583:
                raise ValueError("Unexpected training source")
            seen.add(seed)
            source = root / (name + ".jsonl")
            receipt = json.loads(source.with_suffix(".result.json").read_text())
            if (
                receipt["policyRevision"] != PARENT
                or receipt.get("initialAlternative")
                or receipt["seed"] != seed
            ):
                raise ValueError("Unexpected source policy")
            run(source, out, url, selector=select, terminal_ticks=26, exact=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--url", required=True)
    collect(**vars(p.parse_args()))
