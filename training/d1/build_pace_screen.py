"""Estimate when a training candidate is far behind clean independent traffic clocks."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/nike-commute"))
import itertools

from pace_screen import SCHEMA

SEEDS = (8421, 11003, 152003, 152009, 17389, 29443)
SPLITS = tuple(range(500, 14001, 500))


def read(root, seed):
    meta = json.loads((root / f"{seed}-browser-receipt.json").read_text())
    end = meta["actualEnd"]
    if (
        seed == 61583
        or meta["seed"] != seed
        or not meta["reachedGoal"]
        or meta["incident"]
        or end[1] < 14300
        or end[2] != 0
        or end[3] != 1
        or any(end[4:])
        or meta["source"] != "camera browser"
    ):
        raise ValueError(f"Not a clean training trip: {seed}")
    times = []
    digest = hashlib.sha256()
    last = -1
    with (root / f"{seed}-source.jsonl").open("rb") as f:
        for line in f:
            digest.update(line)
            row = json.loads(line)
            fr = row["frame"]
            if last < 0:
                if fr or row["odo"] != 0:
                    raise ValueError("Departure required")
                origin = row["remaining"]
            if not last < fr < end[0]:
                raise ValueError("Invalid time order")
            last = fr
            while len(times) < len(SPLITS) and origin - row["remaining"] >= SPLITS[len(times)]:
                times.append(fr)
    if len(times) != len(SPLITS) or digest.hexdigest() != meta["sourceTapeSHA256"]:
        raise ValueError("Mismatched or truncated browser source")
    return {"origin": origin, "end": end[0], "times": times, "digest": digest.hexdigest()}


def checks(rows, seconds, adaptive=False, recovery=False):
    adaptive = adaptive or recovery
    if len(rows) < 2:
        raise ValueError("Need independent suffixes to measure clock spread")
    schedule = []
    for i in range(len(SPLITS)):
        fastest, second = sorted(r["end"] - r["times"][i] for r in rows)[:2]
        # When two independent drives have nearly the same fastest suffix,
        # a full extra 90 seconds admits many slow starts. Keep the upper
        # allowance wherever their travel times disagree. Round outward.
        slack = min(90, 10 + math.ceil((second - fastest) / 60)) if adaptive else 90
        frame = math.ceil(((seconds + slack) * 60 - fastest) / 12) * 12
        if recovery:
            # One long queue can be offset by a later clear segment.
            # Permit one change of reference trip, with at least five
            # observed intervals per leg. Keep the original spread if
            # it gives the candidate longer to recover.
            for j in range(i + 5, len(SPLITS) - 4):
                first_leg = min(r["times"][j] - r["times"][i] for r in rows)
                second_leg = min(r["end"] - r["times"][j] for r in rows)
                recoverable = (seconds + 10) * 60 - first_leg - second_leg
                frame = max(frame, math.ceil(recoverable / 12) * 12)
        if adaptive and schedule:
            # A narrower margin must not place two checks at the same instant.
            # Allow at least 27 seconds to cover the next 500 m.
            frame = max(frame, schedule[-1] + 27 * 60)
        schedule.append(frame)
    return schedule


def build(root, out, adaptive=False, recovery=False):
    rows = {k: read(root, k) for k in SEEDS}
    seconds = 1800
    origin = rows[SEEDS[0]]["origin"]
    validation = {}
    for k, r in rows.items():
        if abs(r["origin"] - origin) > 0.01:
            raise ValueError("Mixed origins")
        hold = checks([v for s, v in rows.items() if s != k], seconds, adaptive, recovery)
        misses = [t > c for t, c in zip(r["times"], hold, strict=True)]
        stopped = any(a and b for a, b in itertools.pairwise(misses))
        validation[k] = {"actualSeconds": r["end"] / 60, "wouldStop": stopped}
        if stopped and r["end"] <= 60 * (seconds + 10):
            raise ValueError("Early stop rejected a near-target independent trip")
    schedule = checks(list(rows.values()), seconds, adaptive, recovery)
    schedule = [f for f in schedule if f < seconds * 60]
    data = {
        "schema": SCHEMA,
        "seconds": seconds,
        "routeIndex": 2,
        "trafficDensity": "moderate",
        "checkFrames": schedule,
        "remainingM": [origin - s for s in SPLITS[: len(schedule)]],
        "sources": {str(k): r["digest"] for k, r in rows.items()},
        "heldOut": validation,
    }
    if recovery:
        data["margin"] = "adaptive-or-two-leg-recovery-plus-10"
    elif adaptive:
        data["margin"] = "fastest-two-spread-plus-10-max-90"
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(validation)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--adaptive",
        action="store_true",
        help="Use the fastest two independent suffix clocks to set slack.",
    )
    p.add_argument(
        "--recovery",
        action="store_true",
        help="Allow an adaptive screen candidate a faster two-leg recovery on independent traffic.",
    )
    build(**vars(p.parse_args()))
