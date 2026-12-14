"""Fit D1 pass costs for a disappearing lead cue using paired physical arrival times."""

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from fit_native_pass_slots import grade, read
from safetensors.numpy import save_file
from scipy.optimize import minimize_scalar
from scipy.special import expit

from drivers.local_vision import pass_margin, through_interval
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.passing_cost import THROUGH


def sample(rows):
    # Drop the explicit pass label at the readout, retaining the original
    # D1 scores. Native drives have to check transfer to the changed prompt.
    for names, p, state, n, lane, h, dt, seed in rows:
        if n != "change_right" or not lane["endsNearSignal"]:
            continue
        paths = {
            **state["feasiblePaths"],
            n: {k: v for k, v in state["feasiblePaths"][n].items() if k != "overtake"},
        }
        yield names, p, {**state, "feasiblePaths": paths}, n, dict(lane, unmarkedTaper=True), h, dt, seed


def fit(rows):
    freq = Counter(r[-1] for r in rows)
    if len(freq) < 4:
        raise ValueError("Insufficient independent paired outcomes")
    times = [r[4]["travelSeconds"] for r in rows]
    z = []
    targets = []
    weights = []
    for names, p, _, n, _, _, dt, seed in rows:
        a = max(p[names.index(k)] for k in THROUGH if k in names)
        logit = math.log(max(p[names.index(n)], 1e-8) / max(a, 1e-8))
        t = np.clip(dt, -40, 40)
        z.append(logit)
        targets.append(expit(logit) + min(1, abs(t) / 8) * (expit(t / 5) - expit(logit)))
        weights.append((1 + abs(t) / 10) / freq[seed])
    z = np.asarray(z)

    def loss(d):
        return np.average(np.logaddexp(0, z + d) - targets * (z + d), weights=weights) + 0.06 * d * d

    res = minimize_scalar(loss, bounds=(-1.8, 0), method="bounded")
    if not res.success or res.fun >= loss(0):
        raise ValueError("No improvement in taper fit")
    return np.array([min(times), max(times), res.x])


def impact(row, model):
    names, p, s, n, g, h, dt, seed = row
    q = pass_margin.predict(names, h, s, p, {n: g}, model)
    old, new = names[np.argmax(p)], names[np.argmax(q)]
    if old != new and (old != n or new not in THROUGH):
        raise ValueError("Changed protected vote")
    return seed, int(old != new), float(-dt if old != new else 0)


def run(data, parent, out):
    groups = {k: list(sample(r)) for k, r in read(data, parent).items()}
    tr = groups["train"]
    head = parent / WEIGHTS
    base = pass_margin.load(parent / pass_margin.FILE, head)
    if not base or "fallback" in base:
        raise ValueError("Expected original pass model")
    folds = {k: fit([r for r in tr if r[-1] != k]) for k in sorted({r[-1] for r in tr})}
    cv = grade(impact(r, {**base, "fallback": folds[r[-1]]}) for r in tr)
    setting = fit(tr)
    model = {**base, "fallback": setting}
    scores = {k: grade(impact(r, model) for r in rows) for k, rows in groups.items()}
    passed = (
        cv["seedsWithMaterialGains"] >= 2
        and all(q["seconds"] >= 0 and q["largestLoss"] <= 3 for q in [cv, *scores.values()])
        and scores["validation"]["seconds"] + scores["test"]["seconds"] > 0
    )
    out.mkdir(exist_ok=True, parents=True)
    if passed:
        timing = through_interval.load(parent)
        dest = out / "checkpoint"
        dest.mkdir()
        for path in parent.glob("*.safetensors"):
            if path.name not in (pass_margin.FILE, through_interval.FILE):
                shutil.copy2(path, dest / path.name)
        save_file(
            model,
            dest / pass_margin.FILE,
            metadata={"schema": pass_margin.SCHEMA, "base": hashlib.sha256(head.read_bytes()).hexdigest()},
        )
        if timing:
            save_file(
                {"setting": np.asarray(timing)},
                dest / through_interval.FILE,
                metadata={"schema": through_interval.SCHEMA, "base": through_interval.identity(dest)},
            )
        restored = pass_margin.load(dest / pass_margin.FILE, dest / WEIGHTS)
        if through_interval.load(dest) != timing:
            raise ValueError("Cadence changed")
        for k, value in model.items():
            np.testing.assert_array_equal(value, restored[k])
        for rows in groups.values():
            for row in rows:
                if impact(row, restored) != impact(row, model):
                    raise ValueError("Changed choice on reload")
    report = {
        "passed": bool(passed),
        "cv": cv,
        "maskedScores": scores,
        "setting": setting.tolist(),
        "trainSeeds": sorted(folds),
        "parent": through_interval.identity(parent),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "parent", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
