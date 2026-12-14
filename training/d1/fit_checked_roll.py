"""Calibrate ambiguous D1 approaches on repeated, physically applied control pairs."""

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
from exact_motion_sites import SPLIT
from fit_coasting import arm_valid
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit

from drivers.local_vision import checked_roll as model


def load_data(dirs, complete=True):
    result = {k: [] for k in SPLIT}
    seen = set()
    for root in dirs:
        for split, group in SPLIT.items():
            for seed in group:
                file = root / str(seed) / "examples.jsonl"
                if not file.exists() and not complete:
                    continue
                rows = list(map(json.loads, file.open()))
                if complete:
                    rc = json.loads((file.parent / "complete.json").read_text())
                    if not rc["complete"] or rc["seed"] != seed or rc["selected"] != len(rows):
                        raise ValueError("Incomplete pair data")
                for y in rows:
                    q, t = y["input"], y["target"]
                    key = (seed, q["frame"])
                    if q["seed"] != seed or seed == 61583 or key in seen:
                        raise ValueError("Unexpected traffic or duplicate")
                    seen.add(key)
                    if t.get("excluded"):
                        continue
                    s = q["state"]
                    x = model.features(s)
                    if x is None:
                        continue
                    a = q["choice"]
                    probs = q["prior"]
                    if (
                        t["holdTicks"] != 1
                        or t["terminalTicks"] != 26
                        or t["frame"] != q["frame"]
                        or not t["repeated"]
                        or a != max(probs, key=probs.get)
                        or (t["selected"] == "move") != (a == model.CHOICE)
                    ):
                        raise ValueError("Invalid physical clock")
                    h, m = t["hold"], t["move"]
                    dt = [
                        (48.2 if l is None else l) - (48.2 if r is None else r)
                        for l, r in zip(h["times"], m["times"], strict=True)
                        if l is not None or r is not None
                    ]
                    action = probs[model.CHOICE]
                    z = math.log(
                        max(1e-9, action) / max(1e-9, max(p for k, p in probs.items() if k != model.CHOICE))
                    )
                    result[split].append(
                        {
                            "k": seed,
                            "f": q["frame"],
                            "x": x,
                            "z": z,
                            "t": round(float(np.mean(dt[-2:])), 3) if dt else 0.0,
                            "early": dt[0] if dt else 0.0,
                            "safe": (arm_valid(h), arm_valid(m)),
                            "s": s,
                            "p": probs,
                            "a": a,
                        }
                    )
    return result


def learn(data):
    rows = [r for r in data if any(r["safe"])]
    x = np.stack([r["x"] for r in rows])
    z = np.array([r["z"] for r in rows])
    y = expit(z)
    weights = np.ones(len(rows))
    for j, r in enumerate(rows):
        if not all(r["safe"]):
            y[j] = float(r["safe"][1])
            weights[j] = 3.0
        elif r["t"] or r["early"]:
            y[j] = expit(4 * r["t"] + r["early"])
            weights[j] = 1 + min(4, abs(r["t"]) * 4)
    weights /= weights.sum()

    def loss(beta):
        u = z + x @ beta
        return weights @ (np.logaddexp(0, u) - u * y) + 0.05 * beta @ beta, x.T @ (
            weights * (expit(u) - y)
        ) + 0.1 * beta

    result = minimize(loss, np.zeros(model.WIDTH), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError("Optimizer failed")
    return result.x


def check(rows, beta):
    for r in rows:
        p = r["p"]
        names = tuple(p)
        prior = np.array(list(p.values()))
        after = model.adjust(names, r["s"], prior, beta)
        if not np.isclose(after.sum(), prior.sum()) or min(after) < 0:
            raise ValueError("Uncalibrated mass")
        if names[np.argmax(after)] != r["a"]:
            yield [r["k"], r["f"], r["a"], all(r["safe"]), r["t"], round(r["early"], 3)]


def grade(data):
    rows = data["train"]
    beta = learn(rows)
    cv = []
    for k in sorted({r["k"] for r in rows}):
        sub = learn([r for r in rows if r["k"] != k])
        cv.extend(check([r for r in rows if r["k"] == k], sub))
    return beta, dict(cv=cv, **{k: list(check(v, beta)) for k, v in data.items()})


def run(previous, extra, parent, out):
    data = load_data((previous, extra))
    beta, comparison = grade(data)
    checks = [r for group in comparison.values() for r in group]
    passed = (
        all(ok and t >= -0.2 for _, _, _, ok, t, _ in checks)
        and all(sum(r[-2] for r in v) >= 0 for v in comparison.values())
        and sum(r[-2] for r in comparison["train"]) > 0
        and sum(r[-1] for r in comparison["cv"]) > 0
        and sum(r[-2] for r in comparison["test"]) > 0
        and len({r[0] for r in comparison["test"]}) >= 2
    )
    out.mkdir(exist_ok=True, parents=True)
    report = {
        "passed": passed,
        "pairs": {k: len(v) for k, v in data.items()},
        "changes": comparison,
        "columns": [
            "traffic",
            "frame",
            "original",
            "bothValid",
            "lastTwoMeanSecondsSaved",
            "firstSecondsSaved",
        ],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(passed, report["pairs"], {k: len(v) for k, v in comparison.items()})
    if passed:
        dest = out / "checkpoint"
        dest.mkdir()
        if len(list(parent.glob("*.safetensors"))) != 1:
            raise ValueError("Use original maneuver checkpoint")
        shutil.copy2(parent / model.WEIGHTS, dest / model.WEIGHTS)
        save_file({"beta": beta}, dest / model.FILE, metadata=model.meta(parent))
        restored = model.load(dest)
        for k, rows in data.items():
            if list(check(rows, restored)) != comparison[k]:
                raise ValueError("Export changed D1 choices")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("previous", "extra", "parent", "out"):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
