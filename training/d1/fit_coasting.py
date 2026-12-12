"""Fit a native D1 motion residual based on one-tick counterfactuals."""

import argparse
import json
import math
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from exact_motion_sites import SPLIT, candidate
from fit_native_option_clock import danger
from scipy.optimize import minimize
from scipy.special import expit


def inputs(s, prior):
    if not candidate(s):
        return
    a = s["feasiblePaths"]["slow_for_traffic"]
    v = s["vehicle"]["wheelSpeedMps"]
    gap = s["temporal"]["frontGapM"]
    ttc = s["temporal"]["timeToContactS"]
    reduction = v - a["targetMph"] * 0.44704
    if (
        a["targetMph"] > round(v / 0.44704, 1)
        or a.get("brakeReserveAfterS") not in (0.25, 0.5)
        or (ttc is not None and ttc < 2)
        or (gap is not None and gap < 2.7 + 0.8 * v)
    ):
        return
    z = math.log(max(1e-8, prior["slow_for_traffic"]) / max(1e-8, prior["yield"]))
    x = np.array(
        [
            1.0,
            v / 10.0 - 1.0,
            min(1.0, reduction / 2),
            float(a["brakeReserveAfterS"] == 0.5),
            min(2, (gap - 2.7) / v) - 1 if gap is not None else 0.0,
        ]
    )
    return x, z


def adjust(state, prior, weights):
    """Return a D1 answer only if the supported, already checked reduction wins."""
    if max(prior, key=prior.get) != "yield":
        return
    features = inputs(state, prior)
    if features is None:
        return
    x, z = features
    beta, cut = weights
    updated = z + min(0.5, float(x[: len(beta)] @ beta))
    if updated <= cut:
        return
    out = prior.copy()
    pair = prior["yield"] + prior["slow_for_traffic"]
    out["slow_for_traffic"] = pair / (1 + math.exp(-updated))
    out["yield"] = pair - out["slow_for_traffic"]
    if max(out, key=out.get) == "slow_for_traffic":
        return out


def arm_valid(q):
    return bool(
        q["proof"]["frames"] == 324
        and q["prefix"]["frames"] == 12
        and q["onward"]
        and (q["onward"]["frames"] == 2880 or q["arrived"])
        and not any(danger(q[k]) for k in ("prefix", "proof", "onward"))
        and q["proof"]["endSpeed"] < 0.4
        and q["proof"]["minimum"] >= 0.3
        and q["proof"]["minPerson"] >= 0.75
    )


def load_data(root):
    out = {}
    seen = set()
    for split, seeds in SPLIT.items():
        data = []
        for seed in seeds:
            if seed == 61583 or seed in seen:
                raise ValueError("Traffic leakage")
            seen.add(seed)
            p = root / str(seed)
            rc = json.loads((p / "complete.json").read_text())
            if not rc["complete"] or rc["seed"] != seed:
                raise ValueError("Missing exact labels")
            count = 0
            frames = set()
            with (p / "examples.jsonl").open() as f:
                for r in map(json.loads, f):
                    count += 1
                    q = r["input"]
                    a = r["target"]
                    s = q["state"]
                    if q["seed"] != seed or q["frame"] in frames:
                        raise ValueError("Duplicate traffic")
                    frames.add(q["frame"])
                    if a.get("excluded"):
                        continue
                    item = inputs(s, q["prior"])
                    if item is None:
                        continue
                    x, z = item
                    old = q["choice"]
                    if (
                        a.get("holdTicks") != 1
                        or a.get("terminalTicks") != 26
                        or not a["repeated"]
                        or a["frame"] != q["frame"]
                        or old != max(q["prior"], key=q["prior"].get)
                        or (old == "yield") != (a["selected"] == "hold")
                    ):
                        raise ValueError("Bad evidence")
                    h, m = a["hold"], a["move"]
                    markers = [
                        (48.2 if left is None else left) - (48.2 if right is None else right)
                        for left, right in zip(h["times"], m["times"], strict=True)
                        if left is not None or right is not None
                    ]
                    dt = round(float(np.mean(markers[-2:])), 3) if markers else 0.0
                    legal = (arm_valid(h), arm_valid(m))
                    if not all(legal):
                        dt = 0.0
                    data.append(
                        {
                            "seed": seed,
                            "frame": q["frame"],
                            "x": x,
                            "z": z,
                            "dt": dt,
                            "legal": legal,
                            "old": old,
                            "prior": q["prior"],
                            "state": s,
                        }
                    )
            if count != rc["selected"]:
                raise ValueError("Truncated physical options")
        out[split] = data
    return out


def fit(data, decay, k):
    ds = [r for r in data if any(r["legal"])]
    freq = Counter(r["seed"] for r in ds)
    x = np.stack([r["x"][:k] for r in ds])
    z = np.array([r["z"] for r in ds])
    dt = np.array([r["dt"] for r in ds])
    raw = expit(z)
    strength = np.clip(abs(dt) / 0.5, 0, 1)
    y = (1 - strength) * raw + strength * expit(3 * dt)
    for i, r in enumerate(ds):
        if not all(r["legal"]):
            y[i] = float(r["legal"][1])
    w = np.array([1 / math.sqrt(freq[r["seed"]]) for r in ds])
    w /= w.sum()

    def objective(beta):
        u = z + x @ beta
        return w @ (np.logaddexp(0, u) - u * y) + 0.5 * decay * (beta @ beta), x.T @ (
            w * (expit(u) - y)
        ) + decay * beta

    result = minimize(objective, np.zeros(k), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def grade(groups, cut):
    scores = []
    for rows, b in groups:
        for r in rows:
            if r["old"] != "yield":
                continue
            if adjust(r["state"], r["prior"], (b, cut)) is None:
                continue
            scores.append([r["seed"], r["frame"], r["dt"], int(not r["legal"][1])])
    return {
        "changes": scores,
        "gain": round(sum(r[2] for r in scores), 3),
        "unsafe": sum(r[3] for r in scores),
        "loss": min([0] + [r[2] for r in scores]),
    }


def study(sets):
    results = []
    train = sets["train"]
    seeds = sorted({q["seed"] for q in train})
    for reg, k in product((0.003, 0.01, 0.03, 0.1, 0.3), (1, 3, 5)):
        fold = [
            ([r for r in train if r["seed"] == seed], fit([r for r in train if r["seed"] != seed], reg, k))
            for seed in seeds
        ]
        model = fit(train, reg, k)
        for cut in (0.0, 0.05, 0.1, 0.15, 0.2):
            cv = grade(fold, cut)
            tr = grade([(train, model)], cut)
            results.append({"decay": reg, "k": k, "cut": cut, "cv": cv, "train": tr, "b": model.tolist()})
    return results


def good(q):
    return q["gain"] >= 0 and q["loss"] >= -0.2 and not q["unsafe"]


def run(root, out):
    sets = load_data(root)
    out.mkdir(parents=True, exist_ok=True)
    results = study(sets)
    valid = [
        r
        for r in results
        if good(r["cv"]) and good(r["train"]) and min(r["cv"]["gain"], r["train"]["gain"]) > 0
    ]
    report = {"counts": {k: len(v) for k, v in sets.items()}, "trials": results, "passed": False}
    if valid:
        sel = max(
            valid,
            key=lambda r: (
                r["cv"]["gain"],
                r["train"]["gain"],
                -len(r["cv"]["changes"]),
                r["decay"],
                -r["k"],
                r["cut"],
            ),
        )
        w = np.array(sel["b"])
        cut = sel["cut"]
        scores = {k: grade([(rs, w)], cut) for k, rs in sets.items()}
        report.update(selected=sel, scores=scores)
        if all(good(v) for v in scores.values()) and any(
            scores[k]["changes"] for k in ("validation", "test")
        ):
            report["passed"] = True
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report["counts"], len(valid), report.get("scores"), report["passed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
