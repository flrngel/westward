"""Derive optional preview checkpoints while preserving every trained weight and parent file."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file, save_file
from drivers.local_vision.learned_preview import FILE, PreviewForest


def build(
    parent,
    out,
    braking_horizon=False,
    queue_approach=False,
    parallel_lane=False,
    intermediate=False,
    moving_occlusion=False,
):
    if (
        not (
            braking_horizon
            or queue_approach
            or parallel_lane
            or intermediate
            or moving_occlusion
        )
        or parent.resolve() == out.resolve()
    ):
        raise ValueError("Give the selected mode a separate checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.safetensors")):
        raise ValueError("Destination already contains weights")
    raw = load_file(str(parent / FILE))
    if braking_horizon:
        raw["recedingHorizonV1"] = np.ones(1, "u1")
    if queue_approach:
        raw["queueApproachV1"] = np.ones(1, "u1")
    if parallel_lane:
        raw["occupiedParallelLaneV1"] = np.ones(1, "u1")
    if moving_occlusion:
        raw["registeredMovingOcclusionV1"] = np.ones(1, "u1")
    if intermediate:
        raw["intermediateProfileV1"] = np.ones(1, "u1")
    for p in parent.glob("*.safetensors"):
        if p.name != FILE:
            shutil.copyfile(p, out / p.name)
    save_file(raw, str(out / FILE))
    before = PreviewForest(parent / FILE)
    after = PreviewForest(out / FILE)
    for k in ("feature", "cut", "children", "value"):
        np.testing.assert_array_equal(getattr(before, k), getattr(after, k))
    meta = dict(
        parentSHA256=hashlib.sha256((parent / FILE).read_bytes()).hexdigest(),
        brakingHorizon=after.braking_horizon,
        queueApproach=after.queue_approach,
        parallelLane=after.parallel_lane,
        intermediate=after.intermediate,
        movingOcclusion=after.moving_occlusion,
    )
    (out / "preview-mode.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "out"):
        p.add_argument(k, type=Path)
    for k in (
        "braking-horizon",
        "queue-approach",
        "parallel-lane",
        "intermediate",
        "moving-occlusion",
    ):
        p.add_argument("--" + k, action="store_true")
    build(**vars(p.parse_args()))
