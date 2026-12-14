# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["datasets==5.2.0","pillow>=11","opencv-python-headless>=4.8,<5","onnxruntime>=1.20,<2","huggingface_hub","numpy"]
# ///
"""Measure agreement with driving demonstrations on fixed, maneuver-balanced validation rows."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys

from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drivers.local_vision.inkling_control import WHEEL
from drivers.local_vision.inkling_worker import (
    d1_choice,
    d1_model,
    mini_choice,
    model_arguments,
    model_endpoint,
)
from drivers.local_vision.memory_pressure import require_headroom


def score(args, url):
    ds = load_from_disk(str(args.bundle / "halo" / "validation"))
    by_action = defaultdict(list)
    for index, row in enumerate(ds.select_columns(["messages"])):
        answer = row["messages"][1]["content"]
        if len(answer) == 2:
            by_action[answer[0]].append(index)
    rng = random.Random(6701)
    indices = sorted(
        i
        for _, group in sorted(by_action.items())
        for i in rng.sample(group, min(8, len(group)))
    )
    rows = ds.with_format("arrow")
    model = d1_model(args.d1_dir) if args.model == "d1" else None
    results = []
    for index in indices:
        require_headroom()
        row = rows[index].to_pylist()[0]
        media = row["images"][0]["bytes"]
        prompt, expected = (m["content"] for m in row["messages"])
        predicted = (
            d1_choice(model, media, prompt)
            if model is not None
            else mini_choice(url, media, prompt)
        )
        results.append(
            {"validationRow": index, "expected": expected, "predicted": predicted}
        )
    n = len(results)
    return {
        "model": args.model,
        "n": n,
        "correctManeuver": sum(x["expected"][0] == x["predicted"][0] for x in results),
        "correctJoint": sum(x["expected"] == x["predicted"] for x in results),
        "meanAbsoluteRackError": sum(
            abs(WHEEL[x["expected"][1]] - WHEEL[x["predicted"][1]]) for x in results
        )
        / n,
        "predictions": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    model_arguments(p)
    args = p.parse_args()
    with model_endpoint(args) as url:
        print(json.dumps(score(args, url), indent=2))
