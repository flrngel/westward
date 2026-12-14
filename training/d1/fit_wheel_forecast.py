"""Fit a camera and instrument forecast, leaving each training traffic seed out in turn."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from demonstration_seeds import splits
from safetensors.numpy import save_file
from sklearn.ensemble import ExtraTreesRegressor

from drivers.local_vision.wheel_forecast import WheelForecast, xstate


def examples(full, regular):
    assignments = splits(True)
    rows = {}
    hashes = {}
    for phase, seeds in assignments.items():
        for seed in seeds:
            seen = {}
            digest = None
            for root in [full, regular]:
                c = root / f"camera-{seed}"
                if not c.exists() and root == regular and seed not in splits()[phase]:
                    continue
                receipt = json.loads((c / "summary.json").read_text())
                run = json.loads((root / f"{seed}-browser-receipt.json").read_text())
                tape = root / f"{seed}-source.jsonl"
                with tape.open("rb") as f:
                    h = hashlib.file_digest(f, "sha256").hexdigest()
                if not (
                    h == receipt["sourceTapeSHA256"] == run["sourceTapeSHA256"]
                    and digest in (None, h)
                    and receipt["seed"] == run["seed"] == seed
                    and run["reachedGoal"]
                    and not run["incident"]
                    and receipt["goalSeedExcluded"]
                    and receipt["teacherOnly"]
                ):
                    raise ValueError("Different or incomplete teacher source")
                digest = h
                for path in sorted(c.glob("*.jsonl")):
                    # Motion-envelope receipts include guarded and unavailable choices.
                    # The original reference uses named-choice examples only.
                    if path.name == "envelope.jsonl":
                        continue
                    for line in path.open():
                        q = json.loads(line)["input"]
                        if q["seed"] != seed:
                            raise ValueError("Traffic mismatch")
                        seen.setdefault(q["frame"], q["state"])
            rr = []
            for line in tape.open():
                q = json.loads(line)
                s = seen.pop(q["frame"], None)
                if s is None:
                    continue
                v = q["bus"][-1]
                e = q["evaluator"]
                if abs(s["vehicle"]["wheelSpeedMps"] - v["wheelSpeedMps"]) > 0.005:
                    raise ValueError("Current wheel speed differs")
                a, b = e["future1"], e["future3"]
                if (
                    v["gear"] != "D"
                    or min(a[1], b[1]) < -0.05
                    or abs(a[0]) > 0.65
                    or abs(b[0]) > 2.4
                ):
                    continue
                rr.append((s, np.asarray([a[1], b[1]]), seed))
            if seen or not rr:
                raise ValueError("Unmatched exposure")
            rows[seed] = rr
            hashes[seed] = digest
    return rows, hashes


def baseline(s):
    v = s["vehicle"]
    speed = max(0.0, v["wheelSpeedMps"])
    acc = np.clip(v["longitudinalAccelMps2"], -6, 4)

    def d(t):
        if acc < -0.01:
            t = min(t, speed / -acc)
        return max(0.0, speed * t + 0.5 * acc * t * t)

    return np.array([d(1.0), d(3.0)])


def fit(rows, leaf, depth, weights=None):
    xx = np.stack([xstate(s) for s, y, i in rows])
    v = xx[:, 0]
    y = np.stack([y for s, y, i in rows]) - np.stack([v, 3 * v], axis=1)
    count = Counter(i for _, _, i in rows)
    model = ExtraTreesRegressor(
        n_estimators=72,
        max_depth=depth,
        min_samples_leaf=leaf,
        max_features=0.8,
        random_state=180021,
        n_jobs=1,
    )
    return model.fit(
        xx,
        y,
        sample_weight=np.asarray(
            [1 / count[i] for s, y, i in rows] if weights is None else weights
        ),
    )


def pack(m):
    trees = [e.tree_ for e in m.estimators_]
    shape = (len(trees), max(t.node_count for t in trees))
    left = np.full((*shape, 2), -1, np.int32)
    f = np.full(shape, -2, np.int32)
    c = np.zeros(shape)
    y = np.zeros((*shape, 2))
    for i, t in enumerate(trees):
        k = t.node_count
        left[i, :k] = np.column_stack([t.children_left, t.children_right])
        f[i, :k] = t.feature
        c[i, :k] = t.threshold
        y[i, :k] = t.value[:, :, 0]
    return dict(zip(WheelForecast.keys, [left, f, c, y], strict=True))


def measure(rows, model):
    x = np.stack([xstate(s) for s, y, i in rows])
    v = x[:, 0]
    z = np.stack([v, 3 * v], axis=1)
    p = np.maximum(0, z + model.predict(x))
    truth = np.stack([y for s, y, i in rows])
    err = lambda q: np.mean(abs(truth - q), axis=0).tolist()
    return dict(
        n=len(x),
        constant=err(z),
        acceleration=err(np.stack([baseline(s) for s, y, i in rows])),
        forecast=err(p),
    )


def run(full, regular, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, hashes = examples(full, regular)
    reg = splits(True)
    train = [r for k in reg["train"] for r in rows[k]]
    va = rows[reg["validation"][0]]
    test = rows[reg["test"][0]]
    validation = []
    best = None
    for leaf in (4, 10, 20):
        for depth in (5, 9):
            m = fit(train, leaf, depth)
            q = measure(va, m)
            score = q["forecast"][0] + q["forecast"][1] / 3
            validation.append([leaf, depth, q])
            if best is None or score < best[0]:
                best = (score, leaf, depth, m, q)
    _, leaf, depth, m, q = best
    z = measure(test, m)
    passed = all(
        a["forecast"][i] < min(a["constant"][i], a["acceleration"][i])
        for i in (0, 1)
        for a in (q, z)
    )
    report = dict(
        passed=passed,
        seedHashes=hashes,
        counts={i: len(rr) for i, rr in rows.items()},
        parameters=[leaf, depth],
        validation=validation,
        test=z,
        trainingSeeds=list(reg["train"]),
        folds={},
    )
    if passed:
        for omit in [None, *reg["train"]]:
            name = "all" if omit is None else str(omit)
            sub = (
                m
                if omit is None
                else fit([r for r in train if r[-1] != omit], leaf, depth)
            )
            packet = pack(sub)
            e = WheelForecast(packet)
            expected = np.maximum(
                0,
                sub.predict(np.stack([xstate(s) for s, _, _ in va]))
                + np.array(
                    [
                        [
                            s["vehicle"]["wheelSpeedMps"],
                            3 * s["vehicle"]["wheelSpeedMps"],
                        ]
                        for s, _, _ in va
                    ]
                ),
            )
            np.testing.assert_allclose(
                np.stack([e.travel(s) for s, _, _ in va]),
                expected,
                rtol=1e-10,
                atol=1e-8,
            )
            target = out / f"{name}.safetensors"
            save_file(packet, target)
            report["folds"][name] = hashlib.sha256(target.read_bytes()).hexdigest()
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("full", "regular", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
