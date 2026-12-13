import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
from fit_meeting_history import DEV, TRAIN
from fit_visual_reserve import parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision import edge_motion as model
from drivers.local_vision import through_interval
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_planner import forecast_intersection
from drivers.local_vision.visual_reserve import raw_score


def run(root, parent, out):
    out.mkdir(exist_ok=True, parents=True)
    train = [k for k, _ in TRAIN if k != 509033]
    data = {k: np.load(root / f"{k}.npy") for k, _ in (*TRAIN, *DEV) if (root / f"{k}.npy").exists()}
    if any(
        not np.isfinite(v).all() or v.shape[1] != 75 or not np.all(v[:, 0] == k) or k == 61583
        for k, v in data.items()
    ):
        raise ValueError("Invalid features")

    def fit(skip=None):
        q = np.vstack([data[k] for k in train if k != skip])
        tree = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.15,
            max_iter=100,
            max_leaf_nodes=12,
            max_bins=128,
            learning_rate=0.12,
            min_samples_leaf=26,
            l2_regularization=0.01,
            early_stopping=False,
            random_state=843,
        ).fit(q[:, 6:], q[:, 2])
        data_out = parameters(tree)
        f = out / (f"omit-{skip}.safetensors" if skip else model.FILE)
        save_file(
            {"edge": data_out["nodes"], "bias": data_out["bias"]}, f, metadata=model.meta(parent / WEIGHTS)
        )
        pack = model.load(f, parent / WEIGHTS)
        np.testing.assert_allclose(
            [raw_score(pack, v) for v in q[:16, 6:]], tree.predict(q[:16, 6:]), atol=1e-10
        )
        return pack, tree

    main = fit()
    records = []
    changes = []
    for k, q in data.items():
        params, tree = fit(k) if k in train else main
        q = q[[bool(model.supported(list(x))) for x in q[:, 7:]]]
        if not len(q):
            continue
        x = q[:, 7:]
        t = q[:, 6]
        direct = (np.abs(x[:, 2]) + np.sign(x[:, 2]) * t * x[:, 9]) / np.hypot(1.0, x[:, 3])
        u = np.radians(x[:, 4])
        direct -= (abs(np.sin(u)) * x[:, 17] + abs(np.cos(u)) * x[:, 16]) * 0.5
        pred = tree.predict(q[:, 6:])
        records.append(
            (
                k,
                len(q),
                np.mean(abs(direct - q[:, 2])),
                np.mean(abs(pred - q[:, 2])),
                np.mean(pred > q[:, 2]),
            )
        )
        with gzip.open(root / f"{k}.gz") as stream:
            for event in map(json.loads, stream):
                c = event["collision"]
                values = event["x"]
                if not model.supported(values):
                    continue
                actors = event["actors"]
                path = event["path"]
                if event["cross"]:
                    continue
                if model.check(c, actors, event["lane"], params, path, forecast_intersection, values):
                    changes.append([k, event["frame"], event["margin"], event["action"], c["timeS"]])
        print(k, records[-1][1:], len(changes), flush=True)

    groups = []
    for seen in (True, False):
        scores = np.array([v[1:] for v in records if (v[0] in train) == seen])
        groups.append(np.average(scores[:, 1:], axis=0, weights=scores[:, 0]).tolist())
    margins = [c[2] for c in changes]
    passed = (
        len(changes) >= 20
        and min(margins) > 0.55
        and all(after < before * 0.8 for before, after, _ in groups)
    )
    print(len(changes), min(margins, default=None), groups, passed)
    report = {"errors": records, "changes": changes, "omittedAndDevelopment": groups, "passed": passed}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    if passed:
        dest = out / "checkpoint"
        dest.mkdir()
        for file in parent.glob("*.safetensors"):
            if file.name != through_interval.FILE:
                shutil.copy2(file, dest / file.name)
        shutil.copy2(out / model.FILE, dest / model.FILE)
        if (setting := through_interval.load(parent)) is not None:
            save_file(
                {"setting": np.asarray(setting)},
                dest / through_interval.FILE,
                metadata={"schema": through_interval.SCHEMA, "base": through_interval.identity(dest)},
            )
            if through_interval.load(dest) != setting:
                raise ValueError("D1 cadence changed")
        model.load(dest / model.FILE, dest / WEIGHTS)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("root", "parent", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
