"""Verify every near-tie D1 departure against both exact physical first commands."""

import argparse
import json
import math
from pathlib import Path

from collect_native_option_clock import run
from exact_motion_sites import SPLIT
from fit_pedal_step import PARENT

from drivers.local_vision.departure import BOUND, eligible


def select(source, seed, alternatives):
    frames = {}
    with source.open() as stream:
        for i, r in enumerate(map(json.loads, stream)):
            if r["observationFrame"] != i * 12 or r["revision"] != PARENT:
                raise ValueError("Nonoriginal traffic")
            d = r["decisionInterval"]
            if not d["modelCalled"] or d["maneuver"] != "creep" or eligible(r["modelInput"]) is None:
                continue
            p = r["answers"]["maneuver"]["probabilities"]
            if p["proceed"] * math.exp(BOUND) < p["creep"]:
                continue
            frames[i * 12] = "proceed"
            alternatives[i * 12] = "creep"
    print(seed, len(frames), flush=True)
    return len(frames), frames


def collect(root, out, url):
    for group in ("validation", "test", "train"):
        for seed, name in SPLIT[group].items():
            src = (root / name).with_suffix(".jsonl")
            if seed == 61583 or json.loads(src.with_suffix(".result.json").read_text())["seed"] != seed:
                raise ValueError("Unexpected traffic")
            choices = {}
            count, frames = select(src, seed, choices)
            if not frames:
                dest = out / str(seed)
                dest.mkdir(parents=True, exist_ok=True)
                (dest / "examples.jsonl").touch()
                (dest / "complete.json").write_text(
                    json.dumps({"complete": True, "seed": seed, "selected": 0})
                )
                continue
            run(
                src,
                out,
                url,
                selector=lambda s, k, n=count, f=frames: (n, f),
                terminal_ticks=26,
                exact=True,
                compare_creep=choices,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--url", required=True)
    collect(**vars(p.parse_args()))
