"""Estimate a second, positive D1 margin without overriding an existing veto or guard."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from fit_native_pass_slots import grade, read
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit

from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.parallel_lane import candidate
from drivers.local_vision.pass_margin import FILE, SCHEMA, load, predict
from drivers.local_vision.passing_cost import THROUGH


def fit(rows):
    # Include examples already won by a pass in the loss. Only a through winner
    # can be changed by the positive residual at deployment.
    samples = []
    for names, p, s, n, g, h, t, seed in rows:
        i = max((names.index(k) for k in THROUGH if k in names), key=lambda j: p[j])
        check = np.array(p, copy=True)
        check[i] = 1.0
        q = candidate(names, check, s, {n: g})
        if q is None:
            continue
        a, b, x, _ = q
        samples.append((x, np.log(max(1e-8, p[b]) / max(1e-8, p[a])), t, seed))
    x, z, t, k = map(np.array, zip(*samples))
    count = Counter(k)
    t = t.clip(-40.0, 40.0)
    w = np.array([1 / count[s] for s in k]) * (1 + abs(t) / 10)
    w /= w.sum()
    y = expit(z) + np.minimum(1.0, abs(t) / 8) * (expit(t / 5) - expit(z))

    def objective(beta):
        u = z + x @ beta
        return w @ (np.logaddexp(0.0, u) - y * u) + 0.03 * beta @ beta

    solution = minimize(
        objective, np.zeros(3), method="L-BFGS-B", bounds=[(None, None), (0.0, None), (0.0, None)]
    )
    if not solution.success:
        raise ValueError(solution.message)
    return np.r_[solution.x, 0.25]


def impact(r, parent, weights):
    names, p, s, n, g, h, seconds, seed = r

    def choose(m):
        return names[np.argmax(predict(names, h, s, p, {n: g}, m))]

    before = choose(parent)
    after = choose(dict(**parent, advance=weights))
    if before != after and (before not in THROUGH or after != n):
        raise ValueError("Changed a protected action")
    shift = int(before != after)
    return seed, shift, shift * seconds


def run(src, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    model = load(parent / FILE, parent / WEIGHTS)
    if not model or "advance" in model or len(list(parent.glob("*.safetensors"))) != 2:
        raise ValueError("Expected pass-only parent")
    data = read(src, parent)
    rows = data["train"]
    folds = {k: fit([r for r in rows if r[-1] != k]) for k in sorted({r[-1] for r in rows})}
    cv = grade(impact(r, model, folds[r[-1]]) for r in rows)
    beta = fit(rows)
    stats = {k: grade(impact(r, model, beta) for r in group) for k, group in data.items()}
    passed = bool(
        cv["seedsWithMaterialGains"] >= 2
        and all(a["largestLoss"] <= 3 and a["seconds"] >= 0 for a in [cv, *stats.values()])
        and stats["validation"]["seconds"] + stats["test"]["seconds"] > 0
    )
    report = {"cv": cv, "split": stats, "beta": beta.tolist(), "passed": passed}
    if passed:
        dest = out / "checkpoint"
        dest.mkdir()
        shutil.copy2(parent / WEIGHTS, dest / WEIGHTS)
        save_file(
            {**model, "advance": beta},
            str(dest / FILE),
            metadata={"schema": SCHEMA, "base": hashlib.sha256((dest / WEIGHTS).read_bytes()).hexdigest()},
        )
        restored = load(dest / FILE, dest / WEIGHTS)
        for key, v in {**model, "advance": beta}.items():
            np.testing.assert_array_equal(restored[key], v)
        report["verifiedSlots"] = sum(len(g) for g in data.values())
        for group in data.values():
            for names, p, s, n, g, h, _, _ in group:
                args = (names, h, s, p, {n: g})
                np.testing.assert_array_equal(
                    predict(*args, restored), predict(*args, dict(**model, advance=beta))
                )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "parent", "out"):
        parser.add_argument(k, type=Path)
    run(**vars(parser.parse_args()))
