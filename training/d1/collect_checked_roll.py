"""Measure the original choice versus one checked D1 approach followed by a matched continuation."""

import argparse
import json
import math
from pathlib import Path

from collect_native_option_clock import run
from exact_motion_sites import SPLIT

from drivers.local_vision.checked_roll import CHOICE, applicable


def collect(root, previous, out, url):
    def select(src, seed):
        data = previous / str(seed) / "examples.jsonl"
        saved = {r["input"]["frame"] for r in map(json.loads, data.open())} if data.exists() else set()
        candidates = []
        for row in map(json.loads, src.open()):
            interval = row["decisionInterval"]
            if not interval["modelCalled"] or interval["maneuver"] not in ("yield", "creep"):
                continue
            f = row["observationFrame"]
            if f in saved or not applicable(row["modelInput"]):
                continue
            p = row["answers"]["maneuver"]["probabilities"]
            diff = math.log(max(p.values()) / max(1e-9, p[CHOICE]))
            if diff <= 0.65:
                candidates.append((diff, f))
        take = {}
        for _, f in sorted(candidates):
            if any(abs(f - k) < 36 for k in take):
                continue
            take[f] = CHOICE
        print(seed, len(candidates), len(take), flush=True)
        return len(candidates), take

    for group in ("test", "validation", "train"):
        for source in SPLIT[group].values():
            run(
                (root / source).with_suffix(".jsonl"),
                out,
                url,
                selector=select,
                terminal_ticks=26,
                exact=True,
                compare_creep=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    collect(**vars(p.parse_args()))
