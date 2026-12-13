"""Fit a one-second following response from consecutive all-body sweeps on independent camera drives."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from fit_clearance_budget import physical
from fit_moving_reserve import FLOW_TRAIN
from fit_pacing_residual import paired_sweeps
from fit_visual_reserve import NATIVE, TEACHERS, parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision import clearance_budget as chassis
from drivers.local_vision import follow_window as model
from drivers.local_vision import through_interval as interval
from drivers.local_vision.trajectory_planner import pedal_acceleration


def order(t):
    # All sweeps are expressed in the current ego frame. Keep adequate
    # headway at the end of a smooth, constant-acceleration preview.
    v = t["speed"]
    h = 1.2 if t["cap"] <= 30 * 0.44704 else 1.4
    safe = physical(t)
    position = t["future"][-1]
    end = (position - 2.7 - v * (1 + h)) / (h + 0.5)
    # The reserve of the next control is independent of the one-second target.
    low, high = -3.2, 3.55
    for i in range(14):
        mid = (low + high) / 2
        if chassis.budget(v, mid) > safe:
            high = mid
        else:
            low = mid
    return max(-3.2, min(end, t["cap"] - v, low)), safe


def build(root, cache, out):
    out.mkdir(exist_ok=True, parents=True)
    for native, group in ((False, TEACHERS), (True, NATIVE)):
        for seed in group:
            k = f"{seed}{'n' if native else 't'}"
            dest = out / (k + ".npy")
            if dest.exists():
                raise ValueError("Refusing mixed examples")
            with np.load(cache / (k + ".npz")) as batch:
                index = {int(row[0]): row[1:] for row in batch["obs"]}
            a = []
            for packet, scene, t in paired_sweeps(root, seed, native, balanced=True):
                if t["speed"] < 1 or not 3.5 < t["raw"] < 29:
                    continue
                f = t["frame"]
                row = index.pop(f)
                p = scene["plans"][1]
                wanted, safe = order(t)
                v = t["speed"]
                base = pedal_acceleration(v, p["targetMps"], reserve_gain=p.get("reserveGain"))
                # Use only the cached windshield descriptors. Recalculate all
                # geometry, and check these are the same command and sweep.
                x = chassis.base_features(packet, scene, row[1:138])
                if (
                    not np.array_equal(x, row[1:])
                    or safe != row[0]
                    or x[0] != v
                    or x[1] != t["raw"]
                    or not np.isfinite(x).all()
                ):
                    raise ValueError(f"Mismatched camera features on {k} at frame {f}")
                a.append(np.r_[f, chassis.permits(packet, scene), base, wanted, safe, x])
            if index:
                raise ValueError("Unused observations")
            b = np.vstack(a)
            print(k, b.shape, int(b[:, 1].sum()), flush=True)
            np.save(dest, b)


def train(data, keys):
    b = np.vstack([data[k] for k in keys])
    return HistGradientBoostingRegressor(
        learning_rate=0.1,
        max_iter=100,
        max_leaf_nodes=12,
        l2_regularization=2,
        min_samples_leaf=25,
        random_state=1122,
        early_stopping=False,
    ).fit(b[:, 5:], b[:, 3])


def evaluate(data, keys, tree, restored=None, *, damped=False):
    stats = []
    for k in keys:
        rows = data[k]
        rows = rows[rows[:, 1] > 0]
        if not len(rows):
            continue
        forecasts = tree.predict(rows[:, 5:])
        if restored is not None:
            actual = [model.camera.raw_score(restored, r[5:]) for r in rows]
            np.testing.assert_allclose(actual, forecasts, rtol=0, atol=1.0e-12)
        for r, w in zip(rows, forecasts, strict=True):
            f, _, base, goal, safe = r[:5]
            x = r[5:]
            option = model.damped(x, w) if damped else model.demand(x, w)
            if option is None:
                continue
            target, step = option
            stats.append(
                [
                    k,
                    int(f),
                    float(target),
                    float(step - base),
                    float(abs(goal - base)),
                    float(abs(goal - step)),
                    float(safe - chassis.budget(x[0], step)),
                    float(abs(x[3] - step) - abs(x[3] - base)),
                    float(safe - chassis.budget(x[0], base)),
                ]
            )
    return stats


def grade(results, minimum, sources, damped=False):
    if not results:
        return {"passed": False}
    d, old, new, margin, change, previous = np.array([r[3:] for r in results]).T
    seeds = len({k[:-1] for k, *_ in results})
    # A reduced accelerator command may inherit a short reserve. Demand
    # strict improvement in every such case and flag increases separately.
    protected = (d > 0) | (previous >= 0.25)
    regressions = int(((margin < 0.25) & (margin <= previous)).sum())
    return {
        "increased": int((d > 0).sum()),
        "reduced": int((d < 0).sum()),
        "belowMarginBefore": int((previous < 0.25).sum()),
        "belowMarginAfter": int((margin < 0.25).sum()),
        "newOrWorseShortfalls": regressions,
        "count": len(d),
        "seeds": seeds,
        "baseMAE": float(old.mean()),
        "candidateMAE": float(new.mean()),
        "minMarginM": float(margin.min()),
        "deltaMps2": float(d.sum()),
        "meanStepVariation": float(change.mean()),
        "passed": bool(
            len(d) >= minimum
            and seeds >= sources
            and new.mean() < 0.8 * old.mean()
            and (
                bool(
                    (d > 0).any()
                    and (d < 0).any()
                    and not regressions
                    and margin[protected].min() >= 0.25
                    and max(change) < 0
                    and change.mean() < -0.25
                )
                if damped
                else (margin.min() >= 0.25 and d.sum() > 0)
            )
        ),
    }


def fit(cache, parent, out, damped=False):
    out.mkdir(parents=True, exist_ok=True)
    data = {}
    for native, seeds in ((False, TEACHERS), (True, NATIVE)):
        for seed in seeds:
            k = f"{seed}{'n' if native else 't'}"
            b = np.load(cache / (k + ".npy"))
            if seed == 61583 or b.shape[1] != model.WIDTH + 5 or not np.isfinite(b).all():
                raise ValueError("Invalid camera sample")
            data[k] = b
    # Keep the physical transfer traffic out of the new response model.
    trainkeys = sorted(set(FLOW_TRAIN) - {"481091n"})
    dev = sorted(set(data) - set(trainkeys))
    if {k[:-1] for k in trainkeys} & {k[:-1] for k in dev}:
        raise ValueError("Repeated traffic")
    cv = []
    for seed in sorted({k[:-1] for k in trainkeys}):
        tree = train(data, [k for k in trainkeys if k[:-1] != seed])
        cv.extend(evaluate(data, [k for k in trainkeys if k[:-1] == seed], tree, damped=damped))
    fitted = train(data, trainkeys)
    val = evaluate(data, dev, fitted, damped=damped)
    scores = [grade(cv, 100, 4, damped), grade(val, 24, 2, damped)]
    passed = all(s["passed"] for s in scores)
    report = {
        "passed": passed,
        "damped": damped,
        "training": trainkeys,
        "development": dev,
        "scores": scores,
        "omitted": cv,
        "offers": val,
    }
    print(scores, flush=True)
    if passed:
        dest = out / "checkpoint"
        if model.load(parent) or chassis.load(parent):
            raise ValueError("Control window already calibrated")
        shutil.copytree(parent, dest)
        save_file(
            parameters(fitted),
            dest / (model.DAMPED_FILE if damped else model.FILE),
            metadata={
                **model.camera.meta(dest / chassis.WEIGHTS),
                "schema": model.DAMPED_SCHEMA if damped else model.SCHEMA,
            },
        )
        setting = interval.load(parent)
        if setting:
            save_file(
                {"setting": np.asarray(setting)},
                dest / interval.FILE,
                metadata={"schema": interval.SCHEMA, "base": interval.identity(dest)},
            )
            if interval.load(dest) != setting:
                raise ValueError("Intent calibration changed")
        restored = model.load(dest)
        evaluate(data, trainkeys + dev, fitted, restored["damped"] if damped else restored, damped=damped)
    (out / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--clearance-examples",
        type=Path,
        required=True,
        help="Validated examples folder from fit_clearance_budget.py",
    )
    p.add_argument("--damped", action="store_true")
    args = p.parse_args()
    cache = args.out / "examples"
    build(args.root, args.clearance_examples, cache)
    fit(cache, args.parent, args.out, args.damped)
