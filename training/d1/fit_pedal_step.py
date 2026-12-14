"""Calibrate a monotone two-feature logistic response on real D1 pedal reversals."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit, logit

from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.rolling_pace import observation
from drivers.local_vision.rolling_release import (
    FILE,
    SCHEMA,
    discontinuity,
    load,
    release,
)
from drivers.local_vision.trajectory_planner import pedal_acceleration

PARENT = "99f6b7b041a515b1d132b2c5c6e5c626711afe8fa1d52334b816eb9302c6c430"
TRAIN = {
    11003: "round391/source/11003",
    152009: "round374/source/152009",
    481093: "round416/small/reference",
    135031: "round122/origin/drive",
    17389: "round91/small/drive",
    **{i: f"round443/starts/{i}/reference" for i in (503011, 503033, 503047)},
}
DEV = {
    439031: "round379/small/439031/reference",
    367021: "round379/small/367021/reference",
    481091: "round390/small/reference",
}
FRESH = {507013: "round443/starts/507013/reference"}


TRAIN[363017] = "round347/small/363017/reference"


def collect(src, seed):
    run = json.loads(src.with_suffix(".result.json").read_text())
    if (
        seed == 61583
        or run["seed"] != seed
        or run["policyRevision"] != PARENT
        or run["routeIndex"] != 2
        or run["trafficDensity"] != "moderate"
        or run["controlHz"] != 5
        or run["instrumentHz"] != 60
        or run["startFrame"]
        or run.get("initialAlternative")
        or run.get("branchedFrom")
    ):
        raise ValueError(f"Not an independent R17 recording: {src}")
    commands = []
    samples = []
    with src.open() as f:
        for i, line in enumerate(f):
            q = json.loads(line)
            c = q["command"]
            if q["observationFrame"] != 12 * i or any(
                q["operator"]["actualCommand"][k] != v for k, v in c.items()
            ):
                raise ValueError("Missing or intervened interval")
            commands.append(c["brake"])
            eligible = q["decisionInterval"]["maneuver"] == "proceed" and c["throttle"] >= 0.2
            if not eligible:
                continue
            obs = q["observation"]
            scene = q["roadScene"]
            pair = observation(obs, scene)
            if pair is None:
                continue
            x, _ = pair
            v = obs["vehicle"]["wheelSpeedMps"]
            t = scene["plans"][1]["targetMps"]
            eligible = eligible and release(x, v, t, -1.0, 0.0, 1.0) < t
            if not eligible:
                continue
            request = pedal_acceleration(v, t)
            samples.append([seed, i, x[4], request - x[4], request])
    if len(commands) != run["controlTicks"]:
        raise ValueError("Incomplete tape")
    for meta in samples:
        i = meta[1]
        if i + 6 < len(commands):
            yield meta + [max(commands[i + 1 : i + 7]) > 0.05]


def controls(root, cache, paths):
    parts = []
    for seed, name in paths.items():
        src = root / (name + ".jsonl")
        dest = cache / f"step-{seed}.npz"
        with src.open("rb") as f:
            key = hashlib.file_digest(f, "sha256").hexdigest()
        if not dest.exists():
            rows = list(collect(src, seed))
            np.savez_compressed(dest, rows=np.array(rows, dtype=float).reshape(-1, 6), source=key)
        with np.load(dest) as data:
            if str(data["source"]) != key or not (data["rows"][:, 0] == seed).all():
                raise ValueError("Stale step cache")
            parts.append(data["rows"])
    return np.concatenate(parts)


def evaluate(data, flags):
    positive = data[:, 5] > 0
    useful = positive & flags
    return {
        "n": len(data),
        "base": float(positive.mean()),
        "correct": int(useful.sum()),
        "flagged": int(flags.sum()),
        "precision": float(positive[flags].mean()) if flags.any() else 0.0,
        "utility": float(np.where(positive, 1.0, -3.0)[flags] @ data[flags, 4]),
    }


def features(x):
    return np.stack((np.ones(len(x)), -x[:, 2], x[:, 3]), axis=1)


def estimate(x):
    f = features(x)
    y = x[:, -1]

    def loss(w):
        h = f @ w
        return (np.logaddexp(0, h) - y * h).mean() + 0.01 * (w[1:] @ w[1:]), f.T @ (expit(h) - y) / len(
            x
        ) + np.r_[0.0, 0.02 * w[1:]]

    w = minimize(loss, np.zeros(3), jac=True, bounds=[(None, None), (0, None), (0, None)]).x
    return w


def fold(a):
    y = np.zeros(len(a))
    for k in np.unique(a[:, 0]):
        b = a[:, 0] == k
        y[b] = expit(features(a[b]) @ estimate(a[~b]))
    return y


def flags(a, y, t):
    return (a[:, 2] < 0) & (a[:, 3] >= 1) & (y >= t)


def predict(data, p):
    return flags(data, expit(features(data) @ p[:3]), expit(p[3]))


def run(root, parent, out, extra=False):
    base = parent / WEIGHTS
    digest = hashlib.sha256(base.read_bytes())
    if hashlib.sha256(digest.digest()).hexdigest() != PARENT:
        raise ValueError("Wrong original maneuver model")
    out.mkdir(exist_ok=True, parents=True)
    cache = out
    a = controls(root, cache, TRAIN)
    prob = fold(a)
    trials = [
        dict(threshold=t, **evaluate(a, flags(a, prob, t)))
        for t in np.arange(0.60, 0.801, 0.025).round(3).tolist()
    ]
    eligible = [v for v in trials if v["flagged"] >= 20 and v["precision"] >= 0.75 and v["utility"] > 0]
    report = {"trials": trials, "passed": False}
    if eligible:
        q = max(eligible, key=lambda v: v["utility"])
        p = np.r_[estimate(a), logit(q["threshold"])]
        report.update(held=q, parameters=p.tolist())
        d = controls(root, cache, DEV)
        groups = {
            k: evaluate(d[b], predict(d[b], p))
            for k, b in (("departures", d[:, 0] != 481091), ("section", d[:, 0] == 481091))
        }
        report.update(groups=groups)
        if all(t["correct"] >= 2 and t["precision"] > t["base"] for t in groups.values()):
            fresh = dict(FRESH)
            if extra:
                fresh.update({k: f"round448/starts/{k}/reference" for k in (507023, 507037)})
            z = controls(root, cache, fresh)
            checks = evaluate(z, predict(z, p))
            report.update(
                fresh=checks, passed=bool(checks["correct"] and checks["precision"] >= checks["base"])
            )
            if report["passed"]:
                ck = out / "checkpoint"
                ck.mkdir(exist_ok=True)
                shutil.copy2(base, ck / WEIGHTS)
                save_file(
                    {"step": np.asarray(p), "policy": np.asarray([0.0, 0.5])},
                    str(ck / FILE),
                    metadata={"schema": SCHEMA + "-step", "base": digest.hexdigest()},
                )
                model = load(ck / FILE, ck / WEIGHTS)
                union = np.vstack((a, d, z))
                np.testing.assert_array_equal(
                    [discontinuity(model, v[2], v[4]) <= 0 for v in union], predict(union, p)
                )
                report.update(reloaded=len(union))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--extra", action="store_true")
    run(**vars(parser.parse_args()))
