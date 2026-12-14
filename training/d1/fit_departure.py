"""Distill instructor travel and verify changed D1 votes against physical command pairs."""

import argparse
import functools
import gzip
import json
import operator
from pathlib import Path

import numpy as np
from exact_motion_sites import SPLIT
from fit_coasting import arm_valid
from fit_oblique_motion import TEACHERS, paired_tape
from fit_queue_tracking import export
from scipy.optimize import minimize
from scipy.special import expit

from drivers.local_vision import departure as model


def examples(root, seed):
    src, _ = paired_tape(root, seed, False)
    with gzip.open(src.parent / "teacher-motion.jsonl.gz") as f:
        future = {r["frame"]: r for r in map(json.loads, f)}
    with gzip.open(src) as stream:
        for row in map(json.loads, stream):
            s = row["state"]
            x = model.features(s)
            if x is None or row["changing"]:
                continue
            teacher = future[row["frame"]]
            if row["seed"] != seed or row["pixels"] != teacher["pixels"]:
                raise ValueError("Mismatched instructor")
            arc = teacher["arc"]
            if not arc or len(arc) < 6 or max(abs(p[0]) for p in arc[:6]) > 1.2:
                continue
            plans = {p["name"]: p for p in row["scene"]["plans"] if p["allowed"]}

            def cost(name, plans=plans, arc=arc):
                t, _, z = np.asarray(plans[name]["timed"]).T
                pred = np.interp(np.arange(1, 7) * 0.2, t, z)
                return np.mean(abs(pred - np.array(arc)[:6, 1]))

            yield x, cost("creep") - cost("proceed"), model.eligible(s) is not None


def train(groups):
    data = [
        (x, d, 1.0 / sum(allowed for _, _, allowed in g))
        for g in groups
        if g
        for x, d, supported in g
        if supported and abs(d) > 0.04
    ]
    x, d, w = map(np.asarray, zip(*data, strict=True))
    y = d > 0
    w *= np.minimum(1.0, abs(d) / 0.35)
    w /= w.sum()

    def loss(b):
        z = x @ b
        return (w @ (np.logaddexp(0, z) - y * z) + 0.04 * b @ b, x.T @ (w * (expit(z) - y)) + 0.08 * b)

    fit = minimize(loss, np.zeros(model.WIDTH), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise ValueError("Fit failed")
    return tuple(map(float, fit.x))


def check(data, beta):
    s = [d for x, d, eligible in data if eligible and x @ beta > 0]
    return {
        "examples": len(data),
        "supported": len(s),
        "favor": int(sum(d > 0 for d in s)),
        "gain": float(sum(s)),
    }


def replay(pairs, beta, partial):
    result = {}
    for split, seeds in SPLIT.items():
        sites = []
        for seed in seeds:
            p = pairs / str(seed)
            if partial and not (p / "complete.json").is_file():
                continue
            m = json.loads((p / "complete.json").read_text())
            rows = list(map(json.loads, (p / "examples.jsonl").open()))
            if seed == 61583 or m["seed"] != seed or m["selected"] != len(rows) or not m["complete"]:
                raise ValueError("Incomplete source")
            for r in rows:
                t = r["target"]
                q = r["input"]
                names = tuple(q["prior"])
                if "excluded" in t or q["choice"] != "creep":
                    continue
                if not (
                    q["seed"] == seed
                    and t["frame"] == q["frame"]
                    and t["holdTicks"] == 1
                    and t["terminalTicks"] == 26
                    and t["repeated"]
                    and t["selected"] == "hold"
                    and max(q["prior"], key=q["prior"].get) == "creep"
                ):
                    raise ValueError("Unverified pair")
                prior = list(q["prior"].values())
                if names[np.argmax(model.adjust(names, q["state"], prior, beta))] != "proceed":
                    continue
                h, a = t["hold"], t["move"]
                delta = [
                    (48.2 if u is None else u) - (48.2 if v is None else v)
                    for u, v in zip(h["times"], a["times"], strict=True)
                    if u is not None or v is not None
                ]
                sites.append(
                    {
                        "seed": seed,
                        "frame": t["frame"],
                        "safe": bool("frames" in (a["onward"] or {}) and arm_valid(a)),
                        "early": round(delta[0], 3) if delta else None,
                        "late": round(float(np.mean(delta[-2:])), 3) if delta else None,
                    }
                )
        result[split] = sites
    return result


def fit(root, pairs, parent, out, partial=False):
    out.mkdir(exist_ok=True, parents=True)
    groups = {k: list(examples(root, k)) for k in TEACHERS}
    b = train([groups[k] for k in TEACHERS[:4]])
    scores = {k: check(g, train([groups[j] for j in TEACHERS[:4] if j != k])) for k, g in groups.items()}
    sites = replay(pairs, b, partial)
    checks = functools.reduce(operator.iadd, sites.values(), [])
    passed = (
        not partial
        and bool(checks)
        and all(g["gain"] > 0 for g in scores.values())
        and all(s["safe"] and s["late"] is not None and s["late"] >= -0.2 for s in checks)
        and sum(s["late"] for s in checks) >= 0
    )
    report = {"beta": b, "scores": scores, "pairs": sites, "passed": passed}
    print(report)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    if passed:
        export(parent, out, b, module=model, key="beta")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pairs", "parent", "out"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
