"""Fit D1's relative preference among checked longitudinal maneuvers."""

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import demonstrated_choices as demonstrations
import numpy as np
from extract_fresh_choices import extract
from fit_commute_preferences import SAFETY, cohort
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit

from drivers.local_vision.action_values import (
    FILE,
    NAMES,
    SCHEMA,
    eligible,
    features,
    probabilities,
)
from drivers.local_vision.maneuver_head import ManeuverAdapter


def anchors(root, westward):
    sys.path.insert(0, str(westward))
    from choice import features as get_features
    from choice import records

    out = {}
    for split in demonstrations.SPLITS:
        out[split] = [
            (
                tuple(n),
                h,
                s,
                p,
                {"label": y["label"], "weight": 1.0, "reason": "reference"},
                (0, 0, i),
            )
            for i, ((n, h, s, p, *_), y) in enumerate(
                zip(
                    get_features(root / split),
                    records(root / split / "targets.jsonl"),
                    strict=True,
                )
            )
            if eligible(n)
        ]
    return out


def hidden(h):
    h = np.asarray(h, "f8")
    return h / max(1e-8, np.linalg.norm(h))


def transform(pool, base, feature_fn=features, per_observation=None, *, outcome_basis=False):
    train = [
        r
        for kind, sub in pool.items()
        if kind != "anchors"
        for r in sub["train"]
        if eligible(r[0])
    ]
    hh = np.stack([hidden(r[1]) for r in train])
    if outcome_basis:
        from demonstrated_basis import basis as fitted_basis

        center, basis = fitted_basis(train, base, hh)
    else:
        center = hh.mean(0)
        _, _, vt = np.linalg.svd(hh - center, full_matrices=False)
        basis = vt[:8].T.copy()
    scale = np.maximum(((hh - center) @ basis).std(0), 1e-4)
    rep = {"hiddenMean": center, "basis": basis, "hiddenScale": scale}
    out = {}
    for kind, sub in pool.items():
        out[kind] = {}
        for split, rr in sub.items():
            rows = []
            for names, h, s, raw, y, loc in rr:
                if not eligible(names):
                    continue
                p = np.asarray(base.predict(names, h, s, raw), "f8")
                inds = [i for i, n in enumerate(names) if n in NAMES]
                a = [names[i] for i in inds]
                v = np.clip((hidden(h) - center) @ basis / scale, -4, 4)
                encode = (
                    per_observation(split, loc, s) if per_observation else feature_fn
                )
                xx = np.stack([encode(n, s, v, p[names.index(n)]) for n in a])
                rows.append(
                    {
                        "names": names,
                        "actions": a,
                        "idx": inds,
                        "p": p,
                        "x": xx,
                        "y": y,
                        "loc": loc,
                        "raw": (h, s, raw),
                    }
                )
            out[kind][split] = rows
    X = np.concatenate(
        [q["x"] for k, sub in out.items() if k != "anchors" for q in sub["train"]]
    )
    rep["mean"] = X.mean(0)
    rep["scale"] = np.maximum(0.18, X.std(0))
    for sub in out.values():
        for rr in sub.values():
            for r in rr:
                r["x"] = np.clip((r["x"] - rep["mean"]) / rep["scale"], -4, 4)
    return out, rep


def realized_preference(target, first, second, prior):
    # Both branches were physically run. Equal progress supplies no reason
    # to override the native policy. Use signed *later* progress, including
    # when a brief initial advance disappeared or reversed.
    gain = target.get("continuedGainM")
    if (
        gain is None
        or target["reason"] in SAFETY
        or (first == "yield") == (second == "yield")
    ):
        return None
    seconds = float(target.get("measuredHorizonTicks", 120)) / 5
    deadband = max(0.4, seconds / 24)
    gain = float(gain) * (-1 if first == "yield" else 1)
    excess = np.sign(gain) * max(0.0, abs(gain) - deadband)
    strength = min(1.0, abs(excess) / max(1.0, 0.23 * seconds))
    return float(
        (1 - strength) * expit(prior) + strength * (0.98 if excess > 0 else 0.02)
    )


def comparisons(rows, reference, realized_returns=False):
    tr = []
    bins = Counter((q["loc"][0], q["loc"][1], q["loc"][2] // 240) for q in rows)
    for r in rows:
        a, x, p, loc = r["actions"], r["x"], r["p"][r["idx"]], r["loc"]
        if r["names"][int(np.argmax(r["p"]))] not in NAMES:
            continue
        label = r["y"]["label"]
        if not reference and label not in a:
            continue
        ix = int(p.argmax()) if reference else a.index(label)
        for j in range(len(a)):
            if ix == j:
                continue
            prior = np.log(max(1e-8, p[ix]) / max(1e-8, p[j]))
            y = expit(prior) if reference else 0.97 + 0.03 * expit(prior)
            if realized_returns and not reference and len(a) == len(r["names"]) == 2:
                measured = realized_preference(r["y"], a[ix], a[j], prior)
                if measured is not None:
                    y = measured
            if not reference and r["y"].get("passageGainS") is not None and r["y"]["reason"] not in SAFETY:
                elapsed = r["y"]["passageGainS"] * (-1 if a[ix] == "yield" else 1)
                evidence = min(1.0, max(0.0, abs(elapsed) - 0.15) / 1.25)
                y = (1 - evidence) * expit(prior) + evidence * (0.98 if elapsed > 0 else 0.02)
            w = (
                1.0
                if reference
                else r["y"]["weight"] * (2.0 if r["y"]["reason"] in SAFETY else 1.0)
            ) / ((len(a) - 1) * np.sqrt(bins[(*loc[:2], loc[2] // 240)]))
            tr.append(
                (x[ix] - x[j], prior, y, w * r.get("trainingWeight", 1.0), loc[0])
            )
    if not tr:
        return []
    by = Counter()
    for _, _, _, w, seed in tr:
        by[seed] += w
    return [(x, d, y, w / (len(by) * by[seed])) for x, d, y, w, seed in tr]


def hazard_differences(rows):
    """Preserve the measured stop preference on every paired hazardous training outcome."""
    seen = []
    for r in rows:
        if (
            r["y"]["reason"] not in SAFETY
            or r["y"]["label"] != "yield"
            or len(r["names"]) != 2
            or len(r["actions"]) != 2
        ):
            continue
        i = r["actions"].index("yield")
        seen.append(r["x"][i] - r["x"][1 - i])
    return seen


def solve(sets, amount, reg, hazard_constraints=None):
    primary = [k for k in sets if k.startswith("loop") and sets[k]]
    budgets = {
        "demo": amount,
        "physical": 0.68 - amount,
        "anchors": 0.17,
        **{k: 0.15 / len(primary) for k in primary},
    }
    pairs = [
        (x, p, y, w * budgets[k])
        for k, rows in sets.items()
        if k in budgets
        for x, p, y, w in rows
    ]
    X, P, Y, W = map(np.asarray, zip(*pairs, strict=True))

    def loss(v):
        z = P + X @ v
        return np.sum(W * (np.logaddexp(0, z) - Y * z)) + 0.5 * reg * (v @ v), X.T @ (
            W * (expit(z) - Y)
        ) + reg * v

    if hazard_constraints is not None and len(hazard_constraints):
        # The unconstrained optimum trades rare real incidents against many positive examples.
        # These pairwise margins can always be satisfied by leaving the reference logits unchanged.
        from scipy.optimize import LinearConstraint

        h = np.stack(hazard_constraints)
        result = minimize(
            loss,
            np.zeros(X.shape[1]),
            jac=True,
            method="SLSQP",
            constraints=[LinearConstraint(h, 0, np.inf)],
            options={"maxiter": 200, "ftol": 1e-9},
        )
        if not result.success or np.min(h @ result.x) < -1e-6:
            raise ValueError(
                "The optimizer did not preserve the measured training hazard margins"
            )
        return result.x

    fit = minimize(
        loss,
        np.zeros(X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 120, "ftol": 1e-10},
    )
    return fit.x


def apply(r, w, strength):
    return probabilities(r["names"], r["p"], strength * np.clip(r["x"] @ w, -8, 8))


def measure(pool, split, w, strength, *, predictor=apply):
    results = {}
    for kind, sub in pool.items():
        for r in sub[split]:
            k = cohort(r["loc"][0]) if kind == "physical" else kind
            z = results.setdefault(
                k,
                {
                    "n": 0,
                    "newDanger": 0,
                    "anchorsLost": 0,
                    "correctDelta": 0,
                    "meters": 0.0,
                    "changes": 0,
                    "multiCorrectDelta": 0,
                },
            )
            names = r["names"]
            y = r["y"]
            a = names[int(r["p"].argmax())]
            b = names[int(predictor(r, w, strength).argmax())]
            if y.get("passageGainS") is not None:
                z["passageSeconds"] = z.get("passageSeconds", 0.0) + (
                    int(b != "yield") - int(a != "yield")
                ) * y["passageGainS"]
            z["n"] += 1
            if a == b:
                continue
            z["changes"] += 1
            d = int(b == y["label"]) - int(a == y["label"])
            z["correctDelta"] += d
            if len(names) > 2:
                z["multiCorrectDelta"] += d
            if kind == "anchors":
                z["anchorsLost"] += int(a == y["label"])
            if y["reason"] in SAFETY:
                z["newDanger"] += int(a == "yield" and b != "yield")
            elif y.get("continuedGainM") is not None:
                z["meters"] += (int(b != "yield") - int(a != "yield")) * float(
                    np.clip(y["continuedGainM"], -20, 20)
                )
    return results


def rank(s):
    phys = [v for k, v in s.items() if k not in ("anchors", "demo")]
    if (
        s["anchors"]["anchorsLost"]
        or s["demo"]["correctDelta"] < 1
        or s["demo"]["multiCorrectDelta"] < 0
        or any(v["newDanger"] or v["meters"] < -0.5 for v in phys)
    ):
        return
    gain = sum(v["meters"] for v in phys)
    if gain < 2:
        return
    return s["demo"]["multiCorrectDelta"], s["demo"]["correctDelta"], gain


def run(
    demo,
    data,
    physical,
    media,
    loops,
    anchor,
    westward,
    reference,
    out,
    motion_targets=False,
    outcome_basis=False,
    realized_returns=False,
):
    out.mkdir(parents=True, exist_ok=True)
    demonstrations.build(demo, data, motion_targets=motion_targets)
    base = ManeuverAdapter(reference)
    pools = {
        "demo": demonstrations.extract(demo, data),
        "physical": extract(media, physical),
        "anchors": anchors(anchor, westward),
    }
    for i, (corpus, labels) in enumerate(loops):
        pools[f"loop{i}"] = extract(corpus, labels)
    seeds = [
        {r[-1][0] for k, v in pools.items() if k != "anchors" for r in v[n]}
        for n in demonstrations.SPLITS
    ]
    if any(
        61583 in v or any(v & t for t in seeds[i + 1 :]) for i, v in enumerate(seeds)
    ):
        raise ValueError("Training and evaluation seeds overlap")
    transformed, rep = transform(pools, base, outcome_basis=outcome_basis)
    pairs = {k: comparisons(s["train"], k == "anchors", realized_returns) for k, s in transformed.items()}
    report = {
        "passed": False,
        "motionTargets": motion_targets,
        "outcomeBasis": outcome_basis,
        "realizedReturns": realized_returns,
        "trainPairs": {k: len(v) for k, v in pairs.items()},
        "seeds": list(map(sorted, seeds)),
        "validationSearch": [],
    }
    best = None
    for frac in (0.20, 0.42):
        for reg in (0.006, 0.025):
            w = solve(pairs, frac, reg)
            for strength in (0.25, 0.60, 1.0):
                z = measure(transformed, "validation", w, strength)
                settings = (frac, reg, strength)
                report["validationSearch"].append({"settings": settings, "metrics": z})
                key = rank(z)
                if key is not None and (not best or key > best[0]):
                    best = (key, settings, z, w)
    if best:
        _, settings, val, w = best
        strength = settings[-1]
        ind = measure(transformed, "test", w, strength)
        report.update(
            selected=settings,
            validation=val,
            independent=ind,
            passed=rank(ind) is not None,
        )
        if report["passed"]:
            bundle = out / "checkpoint"
            bundle.mkdir(exist_ok=True)
            parent = bundle / "maneuver-head.safetensors"
            shutil.copy2(reference / parent.name, parent)
            save_file(
                {
                    k: np.ascontiguousarray(x)
                    for k, x in {
                        **rep,
                        "weight": w,
                        "strength": np.array([strength]),
                    }.items()
                },
                bundle / FILE,
                metadata={
                    "schema": SCHEMA,
                    "parent": hashlib.sha256(parent.read_bytes()).hexdigest(),
                },
            )
            loaded = ManeuverAdapter(bundle)
            count = 0
            for sub in transformed.values():
                for split in ("validation", "test"):
                    for q in sub[split]:
                        if not np.allclose(
                            loaded.predict(q["names"], *q["raw"]),
                            apply(q, w, strength),
                            rtol=2e-6,
                            atol=2e-7,
                        ):
                            raise ValueError("Reloaded D1 probabilities changed")
                        count += 1
            report["verifiedAfterReload"] = count
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in (
        "demo",
        "data",
        "physical",
        "media",
        "anchor",
        "westward",
        "reference",
        "out",
    ):
        parser.add_argument(n, type=Path)
    parser.add_argument(
        "--loop", dest="loops", action="append", type=Path, nargs=2, required=True
    )
    parser.add_argument("--motion-targets", action="store_true")
    parser.add_argument("--outcome-basis", action="store_true")
    parser.add_argument("--realized-returns", action="store_true")
    res = run(**vars(parser.parse_args()))
    print({k: v for k, v in res.items() if k != "validationSearch"})
