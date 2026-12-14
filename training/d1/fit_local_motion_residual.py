"""Fit wheel-travel residuals on verified native states and preserve teacher traffic accuracy."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file
from demonstration_seeds import splits
from fit_wheel_forecast import examples
from student_responses import SEEDS
from drivers.local_vision.local_motion_residual import context, LocalMotionResidual
from drivers.local_vision.wheel_forecast import WheelForecast


def samples(directory):
    manifest = json.loads((directory / "report.json").read_text())
    result = {}
    for name, seed in SEEDS.items():
        if manifest[name]["seed"] != seed:
            raise ValueError("Different student source")
        rows = []
        for line in (directory / f"{name}.jsonl").open():
            q = json.loads(line)
            i = q["input"]
            if i["seed"] != seed or q["audit"]["sourceFrame"] != i["frame"]:
                raise ValueError("Mixed student exposures")
            a, b = q["trajectories"][q["selectedSequence"] or "teacher"]["future"]
            if min(a[1], b[1]) >= -0.05 and abs(a[0]) <= 0.65 and abs(b[0]) <= 2.4:
                rows.append((i["state"], np.array([a[1], b[1]]), seed))
        result[name] = rows
    return result


def prepared(rows, model):
    return (
        np.stack([context(s) for s, _, _ in rows]),
        np.stack([y for _, y, _ in rows]),
        np.stack([model.travel(s) for s, _, _ in rows]),
    )


def score(data, a, b, params=None):
    result = []
    for xx, y, p in data:
        if params:
            sigma, penalty, prior = params
            k = lambda bank: np.exp(
                -0.5
                * np.sum((xx[:, None, :] - bank[None, :, :]) ** 2, axis=2)
                / sigma**2
            )
            kn = k(b[0])
            denom = kn.sum(1) + penalty * len(b[0]) * k(a[0]).mean(1) + prior
            p = np.maximum(0, p + kn @ (b[1] - b[2]) / denom[:, None])
        result.append(np.mean(abs(y - p), axis=0))
    return np.asarray(result)


def run(full, regular, student, previous, out):
    rows, hashes = examples(full, regular)
    reg = splits(True)
    rr = samples(student)
    ref = json.loads((previous / "report.json").read_text())
    if not ref["passed"] or ref["seedHashes"] != {str(k): v for k, v in hashes.items()}:
        raise ValueError("Unexpected reference forecast")

    def load(k):
        path = previous / f"{k}.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref["folds"][k]:
            raise ValueError("Changed reference bytes")
        return load_file(path)

    base = WheelForecast(load("all"))
    tr = [r for k in reg["train"] for r in rows[k]]
    a, b = prepared(tr, base), prepared(rr["train"], base)
    data = {
        part: [prepared(rows[reg[part][0]], base), prepared(rr[part], base)]
        for part in ("validation", "test")
    }
    before = {part: score(data[part], a, b) for part in data}
    wins = lambda s, o: np.all(s[0] <= 1.05 * o[0]) and np.all(s[1] < o[1])
    best = None
    val = []
    for sigma in (0.4, 0.7, 1.1, 1.6, 2.2):
        for penalty in (0.5, 2.0, 8.0, 32.0):
            for prior in (0.05, 0.5, 2.0):
                params = [sigma, penalty, prior]
                sc = score(data["validation"], a, b, params)
                cost = sc[1, 0] + sc[1, 1] / 3
                val.append(dict(parameters=params, errors=sc.tolist()))
                if wins(sc, before["validation"]) and (best is None or cost < best[0]):
                    best = cost, params
    report = dict(
        passed=False,
        seedHashes=hashes,
        trainingSeeds=list(reg["train"]),
        folds={},
        validation=val,
        baseline={k: v.tolist() for k, v in before.items()},
        studentCounts={k: len(v) for k, v in rr.items()},
        studentSourceSHA256=hashlib.sha256(
            (student / "report.json").read_bytes()
        ).hexdigest(),
    )
    out.mkdir(parents=True, exist_ok=True)
    if best:
        params = best[1]
        test = score(data["test"], a, b, params)
        report.update(
            parameters=params,
            test=test.tolist(),
            passed=bool(wins(test, before["test"])),
        )
        if report["passed"]:
            for omit in (None, *reg["train"]):
                tag = "all" if omit is None else str(omit)
                array = load(tag)
                m = WheelForecast(array)
                keep = [r for r in rr["train"] if r[2] != omit]
                if keep:
                    x, y, y0 = prepared(keep, m)
                    bank = np.stack([context(s) for s, _, k in tr if k != omit])
                    array.update(
                        dict(
                            zip(
                                LocalMotionResidual.keys,
                                [bank, x, y - y0, np.asarray(params)],
                                strict=True,
                            )
                        )
                    )
                dest = out / f"{tag}.safetensors"
                save_file(array, dest)
                restored = WheelForecast(load_file(dest))
                if omit is None:
                    for split in data:
                        actual = [
                            np.mean(
                                [abs(restored.travel(s) - y) for s, y, _ in group],
                                axis=0,
                            )
                            for group in (rows[reg[split][0]], rr[split])
                        ]
                        np.testing.assert_allclose(
                            actual, score(data[split], a, b, params), atol=1e-10
                        )
                elif omit == SEEDS["train"]:
                    if restored.local is not None:
                        raise ValueError("Leaked the withheld student traffic")
                report["folds"][tag] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("full", "regular", "student", "previous", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
