"""Fit seed-separated D1 lane preferences and preserve the reference when either future is unknown."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from demonstrated_choices import extract
from fit_lane_decisions import assemble, fit
from native_lane_fit import assess
from safetensors.numpy import save_file

from drivers.local_vision.action_values import FILE as ACTION_FILE
from drivers.local_vision.lane_decisions import FILE, predict
from drivers.local_vision.lane_flow import pack
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.selective_lane import validate


def committee(rows, traffic):
    seeds = sorted({r[-1][0] for r in rows})
    groups = [[r for r in rows if r[-1][0] != seed] for seed in seeds]
    ranks = [min(5, max(1, len(g) // 10)) for g in groups]
    model = dict(traffic)
    parts = []
    for g in groups:
        a = fit(g, forecast=traffic, basis_rank=min(ranks))
        rev = [
            (
                n,
                h,
                s,
                p,
                {k: dict(v, shift=v["keep"], keep=v["shift"]) for k, v in y.items()},
                loc,
            )
            for n, h, s, p, y, loc in g
        ]
        b = fit(rev, forecast=traffic, basis_rank=min(ranks))
        for k in ("center", "basis", "mean", "scale", "spread"):
            np.testing.assert_array_equal(a[k], b[k])
        a["weights"] = np.c_[a["weights"], b["weights"][:, 0]]
        parts.append(a)
    for key in ("center", "basis", "spread", "mean", "scale", "weights"):
        model["member" + key.title()] = np.stack([v[key] for v in parts])
    return model, seeds


def harmless(z):
    return z["unmeasured"] == z["newlyUnsafe"] == z["materialLosses"] == 0


def run(corpus, features, forecast, reference, out):
    out.mkdir(exist_ok=True, parents=True)
    raw = extract(corpus, features)
    base = ManeuverAdapter(reference)
    if base.lanes is not None or base.short is not None:
        raise ValueError(
            "Use a maneuver or longitudinal parent without an existing lane head"
        )
    rows = {k: assemble(sub, base) for k, sub in raw.items()}
    disjoint = [{r[-1][0] for r in rows[k]} for k in ("train", "validation", "test")]
    if any(
        61583 in seeds or any(other & seeds for other in disjoint[i + 1 :])
        for i, seeds in enumerate(disjoint)
    ):
        raise ValueError("Overlapping training or scored traffic")
    model, seeds = committee(rows["train"], pack(json.loads(forecast.read_text())))
    report = {
        "eligibleForNativeComparison": False,
        "independentImprovement": False,
        "omittedSeeds": seeds,
        "forecastSHA256": hashlib.sha256(forecast.read_bytes()).hexdigest(),
        "validationSearch": [],
    }
    best = None
    for risk in (0.20, 0.35, 0.50):
        for gain in (6.0, 18.0, 36.0):
            model["limits"] = np.array([risk, gain])
            z = assess(rows["validation"], model, False)
            report["validationSearch"].append({"limits": [risk, gain], "result": z})
            key = (z["metres"], -risk, gain)
            if (
                harmless(z)
                and z["metres"] > 12
                and z["seeds"] >= 2
                and (best is None or key > best[0])
            ):
                best = key, [risk, gain]
    if best:
        _, limits = best
        model["limits"] = np.array(limits)
        validate(model)
        z = assess(rows["test"], model, False)
        report.update(
            selected=limits,
            independent=z,
            independentImprovement=harmless(z) and z["metres"] > 12 and z["seeds"] >= 2,
            eligibleForNativeComparison=harmless(z) and z["metres"] >= 0,
        )
        if report["eligibleForNativeComparison"]:
            ck = out / "checkpoint"
            ck.mkdir(exist_ok=True)
            ref = ck / WEIGHTS
            shutil.copy2(reference / WEIGHTS, ref)
            parent_files = {}
            if base.action_values is not None:
                action = ck / ACTION_FILE
                shutil.copy2(reference / ACTION_FILE, action)
                parent_files["longitudinalParent"] = hashlib.sha256(
                    action.read_bytes()
                ).hexdigest()
            save_file(
                {k: np.ascontiguousarray(v, "f8") for k, v in model.items()},
                ck / FILE,
                metadata={
                    **parent_files,
                    "schema": "westward-selective-lane-decisions-v1",
                    "parent": hashlib.sha256(ref.read_bytes()).hexdigest(),
                },
            )
            reload = ManeuverAdapter(ck)
            count = 0
            for split in ("validation", "test"):
                for n, h, s, p, *_ in raw[split]:
                    np.testing.assert_array_equal(
                        reload.predict(n, h, s, p),
                        predict(n, h, s, base.predict(n, h, s, p), model),
                    )
                    count += 1
            report["verifiedAfterReload"] = count
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "features", "forecast", "reference", "out"):
        a.add_argument(name, type=Path)
    run(**vars(a.parse_args()))
