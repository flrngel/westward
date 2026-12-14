"""Learn initial yield braking from a one-second service stop on paired camera trajectories."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
from fit_meeting_history import DEV, TRAIN, paired_tape
from fit_parallel_clearance import margin
from fit_visual_reserve import parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision import yield_profile as m
from drivers.local_vision.maneuver_features import WEIGHTS

FIT = (8421, 152003, 152009, 509033, 11003)


def collect(root, seed, native):
    src, frames = paired_tape(root, seed, native)
    with src.open() if native else gzip.open(src) as stream:
        for y in map(json.loads, stream):
            s = y["roadScene" if native else "scene"]
            f = y["observationFrame" if native else "frame"]
            o = y["observation"]
            p = s["plans"][1]
            v = o["vehicle"]["wheelSpeedMps"]
            if not p.get("conflict") or f not in frames or f + 180 not in frames:
                continue
            actors = [{**a, "footprint": a.get("observedFootprint", a["footprint"])} for a in s["actors"]]
            x = m.features(p, actors, v, o["vision"]["frontGapM"], o["vision"]["closingMps"])
            if not x:
                continue
            curve = m.stopping_curve(p, v)
            if not curve:
                continue
            zone = bool(s["crosswalk"] or (s.get("junction") and abs(s["junction"]["distanceM"]) < 23))
            eligible = not (
                zone
                or s["stopPositionM"] is not None
                or s["occludedSides"]
                or o["surround"]["cornerHazard"]
            ) and m.supported(x, actors)
            label = margin({"timed": curve}, frames, f, ticks=5)
            yield [f, float(eligible), label, *x]


def run(root, parent, out):
    data = {}
    for k, n in (*TRAIN, *DEV):
        if k == 61583 or k in data:
            raise ValueError("Training requires independent tapes")
        data[k] = np.asarray(list(collect(root, k, n)))
        print(k, len(data[k]), flush=True)

    def learn(exclude=None):
        a = np.vstack([data[k] for k in FIT if k != exclude])
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.12,
            max_iter=100,
            learning_rate=0.08,
            max_leaf_nodes=8,
            min_samples_leaf=14,
            early_stopping=False,
            random_state=307,
        )
        return model.fit(a[:, 3:], np.clip(a[:, 2], -1, 3.0))

    out.mkdir(parents=True, exist_ok=True)
    fitted = learn()
    checkpoint = out / "checkpoint"
    checkpoint.mkdir()
    shutil.copy2(parent / WEIGHTS, checkpoint / WEIGHTS)
    save_file(
        parameters(fitted),
        checkpoint / m.FILE,
        metadata={**m.visual_reserve.meta(parent / WEIGHTS), "schema": m.SCHEMA},
    )
    exported = m.load(checkpoint)

    def evaluate(k):
        x = data[k]
        tree = learn(k) if k in FIT else fitted
        y = tree.predict(x[:, 3:])
        restored = [m.visual_reserve.raw_score(exported, r) for r in x[:, 3:]]
        np.testing.assert_allclose(restored, fitted.predict(x[:, 3:]), atol=1e-8)
        choices = x[(x[:, 1] > 0) & (y >= 0.7)]
        return {
            "count": len(x),
            "samples": len(choices),
            "minimumM": min(choices[:, 2], default=None),
            "mae": float(np.mean(np.abs(np.clip(x[:, 2], -1, 3.0) - y))),
        }

    checks = {k: evaluate(k) for k, x in data.items() if len(x)}
    cv, dev = [
        sum(v["samples"] for k, v in checks.items() if (k in FIT) == known) for known in (True, False)
    ]
    closest = min(v["minimumM"] for v in checks.values() if v["samples"])
    result = {
        "passed": bool(cv >= 120 and dev >= 35 and closest > 0.4),
        "trainSeeds": FIT,
        "checks": checks,
        "cv": cv,
        "development": dev,
        "minimumM": closest,
    }
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(result["passed"], cv, dev, closest)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
