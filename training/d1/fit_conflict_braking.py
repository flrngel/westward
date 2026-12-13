"""Learn lower-tail all-body separation over six consecutive braking intervals."""

import argparse
import gzip
import json
import shutil
from pathlib import Path

import numpy as np
from fit_meeting_history import DEV, TRAIN, paired_tape
from fit_parallel_clearance import margin
from fit_visual_reserve import parameters
from safetensors.numpy import save_file
from sklearn.ensemble import HistGradientBoostingRegressor

from drivers.local_vision import conflict_braking as m
from drivers.local_vision import through_interval as renew

FIT = (8421, 152003, 152009, 11003, 503033, 507013)


def collect(root, k, n):
    src, frames = paired_tape(root, k, n)
    with src.open() if n else gzip.open(src) as stream:
        for y in map(json.loads, stream):
            s = y["roadScene" if n else "scene"]
            f = y["observationFrame" if n else "frame"]
            if f not in frames or f + 72 not in frames:
                continue
            e = m.sample(y["observation"], s)
            if not e:
                continue
            x, enabled, q = e
            chosen = n and y["decisionInterval"]["maneuver"] == "yield"
            yield [f, enabled, chosen, margin({"timed": q}, frames, f, ticks=6), *x]


def build(root, out):
    out.mkdir(parents=True)
    for seed, native in (*TRAIN, *DEV):
        dest = out / f"{seed}.npy"
        if seed == 61583 or dest.exists():
            raise ValueError("Unexpected traffic")
        a = np.asarray(list(collect(root, seed, native))).reshape(-1, 4 + m.WIDTH)
        print(seed, len(a), sum(a[:, 1]), sum(a[:, 1] * a[:, 2]), flush=True)
        np.save(dest, a)


def learn(data, exclude=None):
    a = np.vstack([data[k] for k in FIT if k != exclude])
    tree = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.1,
        max_iter=100,
        learning_rate=0.08,
        max_leaf_nodes=8,
        min_samples_leaf=15,
        early_stopping=False,
        random_state=325,
    )
    return tree.fit(a[:, 4:], np.clip(a[:, 3], -1, 3))


def evaluate(data):
    fitted = learn(data)
    rows = []
    for seed, x in data.items():
        if not len(x):
            continue
        tree = learn(data, seed) if seed in FIT else fitted
        y = tree.predict(x[:, 4:])
        for p, (f, enabled, choice, d, *_) in zip(y, x, strict=True):
            if enabled:
                rows.append([seed, f, p, choice, d])
    return np.asarray(rows), fitted


def fit(cache, parent, out):
    keys = {k for k, _ in (*TRAIN, *DEV)}
    if 61583 in keys:
        raise ValueError("Unexpected traffic")
    data = {k: np.load(cache / f"{k}.npy") for k in sorted(keys)}
    pred, tree = evaluate(data)
    summary = {}
    for name, mask in (("omitted", np.isin(pred[:, 0], FIT)), ("development", ~np.isin(pred[:, 0], FIT))):
        subset = pred[mask]
        kept = subset[subset[:, 2] >= m.MINIMUM]
        summary[name] = dict(
            eligible=len(subset),
            proposals=len(kept),
            recordedYields=int(kept[:, 3].sum()),
            minimumM=float(min(kept[:, 4], default=0)),
            seeds=sorted(map(int, set(kept[:, 0]))),
        )
    passed = (
        summary["omitted"]["recordedYields"] >= 70
        and summary["development"]["recordedYields"] >= 15
        and all(v["minimumM"] > 0.4 and len(v["seeds"]) > 2 for v in summary.values())
    )
    if passed:
        dest = out / "checkpoint"
        dest.mkdir()
        for file in parent.glob("*.safetensors"):
            if file.name in (m.FILE, "yield-profile.safetensors"):
                raise ValueError("Competing brake adjustment")
            if file.name != renew.FILE:
                shutil.copy2(file, dest / file.name)
        save_file(
            parameters(tree),
            dest / m.FILE,
            metadata={**m.camera.meta(dest / m.WEIGHTS), "schema": m.SCHEMA},
        )
        setting = renew.load(parent)
        if setting:
            save_file(
                {"setting": np.asarray(setting)},
                dest / renew.FILE,
                metadata={"schema": renew.SCHEMA, "base": renew.identity(dest)},
            )
            if renew.load(dest) != setting:
                raise ValueError("Different renewal policy")
        restored = m.load(dest)
        x = np.vstack(list(data.values()))[:, 4:]
        np.testing.assert_allclose(
            [m.camera.raw_score(restored, row) for row in x], tree.predict(x), atol=1.0e-10, rtol=0
        )
    report = dict(passed=passed, train=FIT, **summary)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "parent", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    build(args.root, args.out / "examples")
    fit(args.out / "examples", args.parent, args.out)
