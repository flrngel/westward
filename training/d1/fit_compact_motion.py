"""Post-train an image-conditioned D1 answer residual on moving traffic and retained controls."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from compact_activations import inputs, key
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit

from drivers.local_vision.compact_motion import (
    FILE,
    WINDOWS,
    features,
    load,
    meta,
    read,
    supported,
)
from drivers.local_vision.through_interval import FILE as INTERVAL
from drivers.local_vision.through_interval import SCHEMA as INTERVAL_SCHEMA
from drivers.local_vision.through_interval import identity
from drivers.local_vision.through_interval import load as interval


def examples(
    native,
    paired,
    cache,
    exact=None,
    dual_horizon=False,
    brief=False,
    switches=None,
    first_step=None,
    slow_step=None,
):
    from collect_d1_switch import results

    pending = results(*switches) if switches else {}
    step = {}
    requested = set()
    if slow_step and not (first_step and exact):
        raise ValueError("Additional slow choices require both first-step and exact archives")
    if first_step:
        if not dual_horizon:
            raise ValueError("First command clocks require a sustained reference")
        from collect_d1_switch import read_pairs
        from measure_first_step import targets

        keys = targets(native, paired)
        requested = {(k, f) for k, rows in keys.items() for f in rows}
        step = read_pairs(keys, first_step)
        if slow_step:
            keys = targets(native, paired, missing_slow=exact)
            sites = {(k, f) for k, rows in keys.items() for f in rows}
            if requested & sites:
                raise ValueError("Overlapping first-command batches")
            requested.update(sites)
            step.update(read_pairs(keys, slow_step))
    sustained = {}
    if dual_horizon:
        if exact is None:
            raise ValueError("Missing one-tick branch clocks")
        sustained = {(q["seed"], q["frame"]): y for _, _, q, y in inputs(native, paired)}
    groups = defaultdict(list)
    for split, folder, q, y in inputs(native, paired, exact):
        with np.load(cache / (key(q, brief) + ".npz")) as record:
            hidden, p = record["h"], record["p"]
            timing = [float(record[k]) for k in ("n", "t", "full_n", "full_t")]
        q = dict(q)
        s = q["state"]
        menu = list(s["feasiblePaths"])
        if (
            p.shape != (len(menu),)
            or not np.isfinite(p).all()
            or abs(p.sum() - 1) > 1.0e-4
            or np.min(p) < 0
        ):
            raise ValueError("Invalid D1 probability")
        h, x, z, i, j = features(hidden, s, p)
        extra = None
        point = (q["seed"], q["frame"])
        # The archive is incomplete by design. An old sustained response
        # must never also count as an observation of the first command.
        if dual_horizon and (not exact or folder != exact / str(q["seed"])):
            y = None
        if point in requested:
            requested.remove(point)
            # Never infer a one-tick result from a four-tick rollout.
            y = None
            if point in step:
                actual, move, hold, y = step.pop(point)
                if (move, hold) != (menu[i], menu[j]) or any(
                    actual[k] != q[k] for k in ("pixels", "prior", "choice", "state", "query")
                ):
                    raise ValueError("Different D1 action or image at the two horizons")
        if point in pending:
            actual, move, hold, measured = pending.pop(point)
            if any(actual[k] != q[k] for k in ("pixels", "prior", "choice", "state", "query")):
                raise ValueError("A switch must start with the exact D1 frame")
            if (move, hold) == (menu[i], menu[j]) and not y:
                y = measured
            else:
                extra = (menu.index(move), menu.index(hold), measured)
        target = np.array([q["prior"][k] for k in menu])
        # Relative probabilities come from the previously trained full-road head.
        old = target[i] / max(1.0e-8, target[i] + target[j])
        groups[split].append(
            {
                "seed": q["seed"],
                "frame": q["frame"],
                "hidden": hidden,
                "p": p,
                "state": s,
                "h": h,
                "x": x,
                "z": z,
                "i": i,
                "j": j,
                "target": old,
                "old": int(np.argmax(target)),
                "outcome": y,
                "extra": extra,
                "sustained": sustained.get((q["seed"], q["frame"])) if dual_horizon else None,
                "timing": timing,
            }
        )
    if pending or step or requested:
        raise ValueError("Missing D1 switch on the camera tapes")
    return groups


def fit(rows, reg, physical):
    freq = Counter(r["seed"] for r in rows)
    y = []
    weight = []
    for r in rows:
        v = r["target"]
        w = 1
        if r["outcome"]:
            delta, valid = r["outcome"]
            # Exact and sustained labels share one verified camera and action
            # pair. On disagreement, keep the full-road prior. On agreement,
            # use the smaller advantage. Invalid arms still get safety labels.
            if r.get("sustained") and all(valid):
                other = r["sustained"][0]
                delta = min((delta, other), key=abs) if delta * other > 0 else 0.0
            target = expit(np.clip(delta, -4.0, 4.0) * 2.0)
            mix = physical * min(1.0, abs(delta) / 0.8)
            if not any(valid):
                # Neither branch passed. Retain the original D1 vote, and any
                # changed action here must still fail the held-out safety gate.
                mix = 0.0
            elif not all(valid):
                mix = 1.0
                target = float(valid[1])
            v = (1 - mix) * v + mix * target
            w = 1 + min(6.0, abs(delta) * 2.0)
        y.append(v)
        weight.append(w / np.sqrt(freq[r["seed"]]))
    y = np.array(y)
    weight = np.asarray(weight)
    weight *= len(rows) / weight.sum()
    design = np.stack([np.r_[r["x"], 4 * r["h"]] for r in rows])
    # Work in the row space without squaring the condition number of the features.
    basis, factor = np.linalg.qr(design.T, mode="reduced")
    z = np.array([r["z"] for r in rows])

    def objective(a):
        adjustment = factor.T @ a
        u = z + adjustment
        loss = weight @ (np.logaddexp(0, u) - y * u) + reg / 2 * (a @ a)
        grad = factor @ (weight * (expit(u) - y)) + reg * a
        return loss, grad

    opt = minimize(
        objective,
        np.zeros(len(rows)),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 750, "ftol": 1.0e-8},
    )
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError(opt.message)
    b = basis @ opt.x
    return {"beta": b[:15], "visual": b[15:] * 4, "threshold": np.array([0.0])}


def scores(rows, m):
    for q in rows:
        p, _ = read(q["hidden"], q["state"], q["p"], m)
        margin = sorted(p, reverse=True)
        yield q, int(np.argmax(p)), float(margin[0] - margin[1])


def grade(records, cut, window=()):
    if len(window) != 3 or window[2] != 2:
        return grade_clock(records, cut, window)
    records = list(records)
    current = grade_clock(records, cut, window)
    alternate = grade_clock(
        (({**q, "outcome": q["sustained"] or q["outcome"]}, i, m) for q, i, m in records), cut, window
    )
    # Where only one label exists it contributes once to either estimate.
    # Keep the worse aggregate gain and the largest individual regression.
    return {
        **current,
        "pairedSeconds": min(current["pairedSeconds"], alternate["pairedSeconds"]),
        "largestLoss": max(current["largestLoss"], alternate["largestLoss"]),
        "unsafeChanges": max(current["unsafeChanges"], alternate["unsafeChanges"]),
        "primarySeconds": current["pairedSeconds"],
        "alternateSeconds": alternate["pairedSeconds"],
    }


def grade_clock(records, cut, window):
    changes = []
    n = fallback = unsupported = unsafe = original = 0
    loss = 0.0
    gain = 0.0
    for r, new, margin in records:
        n += 1
        if window and not supported(r["state"], (cut, *window)):
            original += 1
            continue
        if margin < cut:
            fallback += 1
            continue
        old = r["old"]
        if new == old:
            continue
        delta = None
        i, j, outcome = r["i"], r["j"], r["outcome"]
        extra = r.get("extra")
        if extra and {new, old} == set(extra[:2]):
            i, j, outcome = extra
        if outcome and new in (i, j):
            unsafe += int(not outcome[1][int(new == i)])
        if outcome and {new, old} == {i, j}:
            dt, valid = outcome
            delta = (dt if new == i else -dt) if all(valid) else 0.0
            gain += delta
            loss = max(loss, -delta)
        else:
            unsupported += 1
        names = list(r["state"]["feasiblePaths"])
        changes.append([r["seed"], r["frame"], names[old], names[new], delta])
    return {
        "count": n,
        "reread": fallback,
        "fullOnly": original,
        "changed": len(changes),
        "unsupportedChanges": unsupported,
        "unsafeChanges": unsafe,
        "largestLoss": round(loss, 3),
        "pairedSeconds": round(gain, 3),
        "changes": changes,
    }


def acceptable(q):
    # A compact prompt must earn its use on independent controls. Require
    # a measured benefit or retained actions; open-loop seconds are not a trip.
    return (
        q["unsafeChanges"] == 0
        and q["largestLoss"] <= 0.4
        and q["pairedSeconds"] >= 0
        and q["unsupportedChanges"] <= 0.02 * q["count"]
        and q["reread"] <= 0.24 * q["count"]
    )


def report(
    cache,
    native,
    paired,
    parent,
    out,
    moving=False,
    exact=None,
    through_only=False,
    dual_horizon=False,
    brief=False,
    prefer_latency=False,
    switches=None,
    first_step=None,
    protect_creep=False,
    slow_step=None,
):
    out.mkdir(exist_ok=True, parents=True)
    if dual_horizon and (not moving or through_only):
        raise ValueError("Dual horizon requires moving mode without through-only filtering")
    groups = examples(native, paired, cache, exact, dual_horizon, brief, switches, first_step, slow_step)
    train = groups["train"]
    windows = WINDOWS if moving else [()]
    if dual_horizon:
        windows = [(*w, 2.0) for w in WINDOWS]
    if through_only:
        if not moving or exact is None:
            raise ValueError("Through-only calibration requires moving windows and measured tick outcomes")
        windows = [(*w, 1.0) for w in WINDOWS]
        train = [r for r in train if list(r["state"]["feasiblePaths"])[r["i"]] != "slow_for_traffic"]
    speed = [r["timing"] for rs in groups.values() for r in rs if r["timing"][2]]
    times = np.median(speed, axis=0)
    t = dict(
        zip(
            ("packedTokens", "packedSeconds", "originalTokens", "originalSeconds"),
            map(float, times),
            strict=True,
        )
    )
    diagnostics = {}
    for k, rs in groups.items():
        diagnostics[k] = grade(((r, int(r["p"].argmax()), 1.0) for r in rs), 0)
    folds = sorted({q["seed"] for q in train})
    trials = []
    for reg in (0.6, 2.0, 6.0):
        for mix in (0.45, 0.9):
            preds = []
            for seed in folds:
                m = fit([r for r in train if r["seed"] != seed], reg, mix)
                preds.extend(scores([r for r in train if r["seed"] == seed], m))
            for cutoff in (0.04, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30):
                for window in windows:
                    cv = grade(preds, cutoff, window)
                    trials.append({"reg": reg, "mix": mix, "cut": cutoff, "cv": cv, "window": window})

    def saved(v):
        return (v["count"] - v["fullOnly"]) * (1 - times[1] / times[3]) - v["reread"]

    def retains_roll(scores):
        # The fitted residual adjusts a forward option against yield. A third
        # choice can win on the shorter prompt without a change to its odds.
        # Require an observed clock gain before accepting a new crawl.
        return all(new != "creep" or (dt is not None and dt > 0) for _, _, _, new, dt in scores["changes"])

    if protect_creep and not first_step:
        raise ValueError("Expected measured first-command clocks for crawl calibration")
    valid = [
        q
        for q in trials
        if acceptable(q["cv"])
        and (not first_step or not q["cv"]["unsupportedChanges"])
        and (not protect_creep or retains_roll(q["cv"]))
        and (not moving or saved(q["cv"]) >= 0.08 * len(train))
    ]
    result = {
        "trials": trials,
        "raw": diagnostics,
        "passed": False,
        "latency": t,
        "brief": brief,
        "preferLatency": prefer_latency,
        "firstStep": bool(first_step),
        "protectCreep": protect_creep,
        "supplementalSlowCommands": bool(slow_step),
        "bothHorizons": {
            k: sum(r["outcome"] is not None and r["sustained"] is not None for r in rows)
            for k, rows in groups.items()
        },
        "missingFirstCommands": {
            k: sum(r["outcome"] is None and r["sustained"] is not None for r in rows)
            for k, rows in groups.items()
        },
        "conflictingClocks": {
            k: [
                [r["seed"], r["frame"], r["outcome"][0], r["sustained"][0]]
                for r in rows
                if r["outcome"] and r["sustained"] and r["outcome"][0] * r["sustained"][0] < 0
            ]
            for k, rows in groups.items()
        },
        "measuredPairs": {k: sum(r["outcome"] is not None for r in rows) for k, rows in groups.items()},
    }
    if valid:
        if prefer_latency:
            # Ignore clock differences below the 5% band. Use measured prompt
            # timing and count retries on omitted traffic only.
            best = max(q["cv"]["pairedSeconds"] for q in valid)
            choice = max(
                (q for q in valid if q["cv"]["pairedSeconds"] >= best * 0.95),
                key=lambda q: (saved(q["cv"]), -q["cv"]["unsupportedChanges"]),
            )
        else:
            choice = max(
                valid,
                key=lambda q: (q["cv"]["pairedSeconds"] - q["cv"]["unsupportedChanges"], saved(q["cv"])),
            )
        m = fit(train, choice["reg"], choice["mix"])
        m["threshold"] = np.array([choice["cut"], *choice["window"]])
        stats = {k: grade(scores(rows, m), choice["cut"], choice["window"]) for k, rows in groups.items()}
        ok = all(acceptable(stats[k]) for k in ("validation", "test"))
        if first_step:
            ok = ok and all(acceptable(v) and not v["unsupportedChanges"] for v in stats.values())
        if protect_creep:
            ok = ok and all(retains_roll(v) for v in stats.values())
        result.update(selected=choice, scores=stats, passed=bool(ok and times[1] < times[3] * 0.85))
        if result["passed"]:
            dest = out / "checkpoint"
            dest.mkdir()
            for src in parent.glob("*.safetensors"):
                if src.name not in (INTERVAL, FILE):
                    shutil.copy2(src, dest / src.name)
            save_file(m, str(dest / FILE), metadata=meta(parent, brief))
            config = interval(parent)
            if config is not None:
                save_file(
                    {"setting": np.asarray(config)},
                    str(dest / INTERVAL),
                    metadata={"schema": INTERVAL_SCHEMA, "base": identity(dest)},
                )
                if interval(dest) != config:
                    raise ValueError("Cadence changed")
            live = load(dest)
            for k, rows in groups.items():
                if (
                    grade(scores(rows, live), live["threshold"][0], tuple(live["threshold"][1:]))
                    != stats[k]
                ):
                    raise ValueError("Different live choices")
                for q in rows:
                    args = q["hidden"], q["state"], q["p"]
                    np.testing.assert_array_equal(read(*args, m)[0], read(*args, live)[0])
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print(t, "acceptableCV", len(valid), "passed", result["passed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "native", "parent", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--paired", nargs="+", required=True, type=Path)
    p.add_argument("--moving", action="store_true")
    p.add_argument("--exact", type=Path)
    p.add_argument("--through-only", action="store_true")
    p.add_argument("--dual-horizon", action="store_true")
    p.add_argument("--brief", action="store_true")
    p.add_argument("--prefer-latency", action="store_true")
    p.add_argument("--switches", type=Path, nargs=2, metavar=("REPORT", "ARCHIVE"))
    p.add_argument("--first-step", type=Path)
    p.add_argument(
        "--slow-step", type=Path, help="Exact one-tick trials for missing slower-path comparisons"
    )
    p.add_argument("--protect-creep", action="store_true")
    report(**vars(p.parse_args()))
