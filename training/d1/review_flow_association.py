"""Repeat a frozen calibration after recovering physical identities beyond the archived image window."""

import argparse, json
from pathlib import Path
import numpy as np
from fit_flow_clearance import data, models, raw, grade, qualifies


def verify(source, extended, physical, selection, out):
    out.mkdir(parents=True, exist_ok=True)
    rep = {
        "source": "frozen original train labels and validation-selected parameters",
        "seeds": {},
    }
    original = [data(source, s) for s in (8421, 17389, 29443)]
    model = models(original[0], True)
    tuning = json.loads((selection / "report.json").read_text())["optical"]["selected"]
    rep["criteria"] = tuning
    for k, seed in enumerate((8421, 17389, 29443)):
        indices = lambda q: (q["section"], q["frame"])
        records = [json.loads(l) for l in (source / f"{seed}.jsonl").open()]
        again = {
            indices(q): q
            for l in (extended / f"{seed}.jsonl").open()
            if (q := json.loads(l))
        }
        true = {
            indices(q): q
            for l in (physical / f"{seed}.jsonl").open()
            if (q := json.loads(l))
        }
        x, y, loc = original[k]
        y = y.copy()
        near = []
        new = disputed = 0
        for i, r in enumerate(records):
            key = indices(r)
            a = again[key]
            if r["x"] != a["x"] or r["y"] != a["y"] or a["seed"] != seed:
                raise ValueError("Optical features changed")
            if key not in true:
                continue
            t = true[key]
            if t["camera"] != a["camera"] or t["seed"] != seed:
                raise ValueError("Physical labels from different cameras")
            if t["y"] is None:
                if r["y"] is not None:
                    disputed += 1
                y[i] = [-1, 0]
            else:
                if r["y"] is not None:
                    near.append(abs(t["y"][1] - r["y"][1]))
                else:
                    new += 1
                y[i] = t["y"]
        ds = (x, y, loc)
        res = grade(ds, raw(ds, model, True), *tuning[:3], True, tuning[3])
        rep["seeds"][str(seed)] = dict(
            archive=len(records),
            identicalOptical=len(records),
            physical=len(true),
            recovered=new,
            disputed=disputed,
            sharedSpeedMedianErrorMps=float(np.median(near)),
            outcome=res,
        )
    rep["passed"] = all(
        qualifies(rep["seeds"][str(s)]["outcome"]) for s in (17389, 29443)
    )
    (out / "report.json").write_text(json.dumps(rep, indent=2))
    if rep["passed"]:
        import joblib

        joblib.dump(model, out / "optical-fit.joblib")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "extended", "physical", "selection", "out"):
        p.add_argument(k, type=Path)
    verify(**vars(p.parse_args()))
