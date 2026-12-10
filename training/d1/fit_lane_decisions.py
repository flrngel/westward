"""Learn conditional lane choices from the sixty-five-second physical returns of both actions."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from demonstrated_choices import extract
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit

from drivers.local_vision.lane_decisions import FILE, SCHEMA, actions, predict, vector
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter

SEEDS = {
    "train": {112019, 114013, 116009, 118033},
    "validation": {120011, 122021},
    "test": {124067, 126011},
}


def arm(q, shift):
    incident = any(
        q.get(k) for k in ("contacts", "red", "off", "collisions", "disabled")
    )
    completed = (
        not incident
        and not q.get("invalid")
        and q.get("frames") == 3900
        and (not shift or q["settled"])
    )
    return {
        "incident": bool(incident),
        "valid": bool(completed),
        "progress": q.get("progress") if completed else None,
    }


def build(corpus, out):
    out.mkdir(parents=True, exist_ok=True)
    splits = {k: [] for k in SEEDS}
    for f in sorted(corpus.glob("*/*/case.json")):
        r = json.loads(f.read_text())
        a, op = r["input"], r["audit"]
        if (
            not op["bothOrdersIdentical"]
            or not (f.parent.parent / "receipt.json").exists()
        ):
            continue
        k = next((k for k, seeds in SEEDS.items() if a["seed"] in seeds), None)
        if k is None or a["seed"] == 61583:
            raise ValueError("Unregistered lane trial")
        through, shifts = actions(a["menu"], a["state"])
        if not through or not shifts:
            continue
        if set(shifts) != set(op["operatorOnlyReturns"]):
            raise ValueError("Not every offered lane was evaluated")
        obs = {}
        for n, q in op["operatorOnlyReturns"].items():
            if q["frame"] != a["frame"]:
                raise ValueError("Unaligned lane trial")
            keep = arm(q["keep"], False)
            shift = arm(q["shift"], True)
            obs[n] = {
                "keep": keep,
                "shift": shift,
                "delta": shift["progress"] - keep["progress"]
                if keep["valid"] and shift["valid"]
                else None,
            }
        splits[k].append({"input": a, "target": {"arms": obs}})
    for k, rr in splits.items():
        (out / f"{k}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rr))
    return {k: len(rr) for k, rr in splits.items()}


def assemble(rr, head):
    return [
        (n, h, s, np.asarray(head.predict(n, h, s, p), "f8"), y["arms"], loc)
        for n, h, s, p, y, loc in rr
    ]


def relative(raw, h, s, p, n, rep):
    return vector(raw, s, h, p, n, rep)


def fit(rows, row_weights=None, forecast=None, basis_rank=None):
    hh = np.stack([h / max(1e-8, np.linalg.norm(h)) for _, h, *_ in rows]).astype("f8")
    center = hh.mean(0)
    _, _, v = np.linalg.svd(hh - center, full_matrices=False)
    basis = v[: basis_rank or min(5, max(1, len(rows) // 10))].T.copy()
    m = {
        "center": center,
        "basis": basis,
        "spread": np.maximum(1e-4, ((hh - center) @ basis).std(0)),
    }
    if forecast is not None:
        m.update(forecast)
    items = []
    sites = Counter(loc[:2] for *_, loc in rows)
    for index, (n, h, s, p, yy, loc) in enumerate(rows):
        for shift, q in yy.items():
            # Invalid or unfinished shifts have unknown utility. Use their failed
            # certification only for the separate completion estimate.
            items.append(
                (
                    relative(shift, h, s, p, n, m),
                    float(not q["shift"]["valid"]),
                    q["delta"],
                    (
                        row_weights[index]
                        if row_weights is not None
                        else 1 / np.sqrt(sites[loc[:2]])
                    )
                    / len(yy),
                )
            )
    x = np.stack([r[0] for r in items])
    m["mean"] = x.mean(0)
    m["scale"] = np.maximum(x.std(0), 0.22)
    X = np.c_[np.ones(len(x)), np.clip((x - m["mean"]) / m["scale"], -5, 5)]
    danger = np.array([r[1] for r in items])
    cost = np.array([r[3] for r in items])
    cost /= cost.sum()
    width = X.shape[1]

    def classification(w):
        a = X @ w
        regular = np.r_[0.0, w[1:]] * 0.13
        return cost @ (np.logaddexp(0, a) - danger * a) + 0.5 * w @ regular, X.T @ (
            cost * (expit(a) - danger)
        ) + regular

    z = minimize(classification, np.zeros(width), jac=True, method="L-BFGS-B")
    if not z.success:
        raise RuntimeError(z.message)
    mask = np.array([r[2] is not None for r in items])
    if mask.sum() < 6:
        raise ValueError("Too few paired completed maneuvers")
    d = np.clip(np.array([r[2] or 0 for r in items])[mask], -110, 110)
    w = cost[mask].copy()
    w /= w.sum()
    xx = X[mask]
    reg = np.diag([1e-8] + [0.65] * (width - 1))
    value = np.linalg.solve(xx.T @ (w[:, None] * xx) + reg, xx.T @ (w * d))
    m["weights"] = np.stack([z.x, value], axis=1)
    return m


def assess(rows, m):
    res = {
        "cases": len(rows),
        "changedLane": 0,
        "sites": set(),
        "seeds": set(),
        "unsafe": 0,
        "uncertain": 0,
        "meters": 0.0,
        "losses": 0,
        "gains": 0,
        "rescued": 0,
    }
    for n, h, s, p, ys, loc in rows:
        probs = predict(n, h, s, p, m)
        choice = n[int(np.argmax(probs))]
        if choice not in ys:
            continue
        o = ys[choice]
        res["changedLane"] += 1
        res["sites"].add(loc[:2])
        res["seeds"].add(loc[0])
        if o["shift"]["incident"]:
            res["unsafe"] += 1
        elif o["shift"]["valid"] and o["keep"]["incident"]:
            res["rescued"] += 1
        elif o["delta"] is None:
            res["uncertain"] += 1
        else:
            d = o["delta"]
            res["meters"] += d
            res["gains"] += d > 6
            res["losses"] += d < -6
    res["sites"] = len(res["sites"])
    res["seeds"] = len(res["seeds"])
    return res


def passes(r):
    return (
        r["unsafe"] == 0
        and r["uncertain"] == 0
        and r["losses"] == 0
        and r["sites"] >= 2
        and r["seeds"] >= 2
        and (r["meters"] > 12 or r["rescued"] >= 1)
        and r["gains"] + r["rescued"] >= 2
    )


def run(corpus, out, reference, forecast=None):
    dataset = out / "dataset"
    ns = build(corpus, dataset)
    report = {
        "passed": False,
        "cases": ns,
        "seeds": {k: sorted(v) for k, v in SEEDS.items()},
    }
    evidence = lambda: (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    if min(ns.values()) < 3 or ns["train"] < 10:
        report["reason"] = "Insufficient independent camera choices"
        evidence()
        return
    sub = extract(corpus, dataset)
    base = ManeuverAdapter(reference)
    rows = {k: assemble(sub[k], base) for k in sub}
    traffic = None
    if forecast is not None:
        from drivers.local_vision.lane_flow import pack

        traffic = pack(json.loads(forecast.read_text()))
        report["forecastSHA256"] = hashlib.sha256(forecast.read_bytes()).hexdigest()
    m = fit(rows["train"], forecast=traffic)
    best = None
    report["validationSearch"] = []
    for risk in (0.12, 0.30, 0.5):
        for gain in (4.0, 15.0, 32.0, 60.0):
            m["criteria"] = np.array([risk, gain, 6.0])
            z = assess(rows["validation"], m)
            report["validationSearch"].append(
                {"maxUncertified": risk, "minimumProgressM": gain, "outcome": z}
            )
            key = (z["meters"], z["rescued"], z["sites"], -risk)
            relative_ok = True
            if traffic is not None:
                from native_lane_fit import assess as relative_assess

                rel = relative_assess(rows["validation"], m, False)
                report["validationSearch"][-1]["relativeToReference"] = rel
                relative_ok = (
                    rel["newlyUnsafe"] == rel["unmeasured"] == 0
                    and rel["metres"] > 12
                    and rel["seeds"] >= 2
                )
            if relative_ok and passes(z) and (best is None or key > best[0]):
                best = key, m["criteria"].copy(), z
    if best:
        _, m["criteria"], z = best
        test = assess(rows["test"], m)
        report.update(
            selected=m["criteria"].tolist(),
            validation=z,
            independent=test,
            passed=passes(test),
        )
        if traffic is not None:
            from native_lane_fit import assess as relative_assess

            rel = relative_assess(rows["test"], m, False)
            report["independentRelativeToReference"] = rel
            report["passed"] &= (
                rel["newlyUnsafe"] == rel["unmeasured"] == 0
                and rel["metres"] > 12
                and rel["seeds"] >= 2
            )
        if report["passed"]:
            ck = out / "checkpoint"
            ck.mkdir(exist_ok=True)
            parent = ck / WEIGHTS
            shutil.copy2(reference / WEIGHTS, parent)
            save_file(
                {k: np.ascontiguousarray(a, "f8") for k, a in m.items()},
                ck / FILE,
                metadata={
                    "schema": SCHEMA,
                    "parent": hashlib.sha256(parent.read_bytes()).hexdigest(),
                },
            )
            reload = ManeuverAdapter(ck)
            count = 0
            for k in ("validation", "test"):
                for n, h, s, raw, *_ in sub[k]:
                    ref = base.predict(n, h, s, raw)
                    np.testing.assert_allclose(
                        reload.predict(n, h, s, raw),
                        predict(n, h, s, ref, m),
                        rtol=1e-8,
                    )
                    count += 1
            report["verifiedAfterReload"] = count
    evidence()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("corpus", "out", "reference"):
        a.add_argument(name, type=Path)
    a.add_argument("--forecast", type=Path)
    run(**vars(a.parse_args()))
