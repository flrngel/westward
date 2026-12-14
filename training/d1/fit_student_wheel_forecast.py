"""Adapt the motion forecast to genuine native-driver states and verify it on disjoint traffic."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from demonstration_seeds import splits
from fit_wheel_forecast import examples, fit, measure, pack
from safetensors.numpy import load_file, save_file
from student_responses import SEEDS
from drivers.local_vision.wheel_forecast import WheelForecast


def run(full, regular, student, previous, out):
    out.mkdir(parents=True, exist_ok=True)
    rows, hashes = examples(full, regular)
    reg = splits(True)
    old = json.loads((previous / "report.json").read_text())
    receipt = json.loads((student / "report.json").read_text())
    if not old["passed"] or {str(k): v for k, v in hashes.items()} != old["seedHashes"]:
        raise ValueError("Unverified teacher-only reference")
    leaf, depth = old["parameters"]
    pupils = {}
    for part, seed in SEEDS.items():
        rr = []
        for line in (student / f"{part}.jsonl").open():
            q = json.loads(line)
            i = q["input"]
            if seed != i["seed"] or receipt[part]["seed"] != seed:
                raise ValueError("Mixed native-state traffic")
            # Both sequences were safe. Use the student when its sustained lead was confirmed.
            a, b = q["trajectories"][q["selectedSequence"] or "teacher"]["future"]
            if min(a[1], b[1]) < -0.05 or abs(a[0]) > 0.65 or abs(b[0]) > 2.4:
                continue
            rr.append((i["state"], np.asarray([a[1], b[1]]), seed))
        pupils[part] = rr
    # The published reference must reproduce its original packed-tree forecasts.
    baseline = fit([r for k in reg["train"] for r in rows[k]], leaf, depth)
    packed = WheelForecast(load_file(previous / "all.safetensors"))

    def compare(model, part):
        a = rows[reg[part][0]]
        b = pupils[part]
        return dict(
            teacher=measure(a, model)["forecast"], native=measure(b, model)["forecast"]
        )

    base = {s: compare(baseline, s) for s in ("validation", "test")}
    for part in ("validation", "test"):
        rr = pupils[part]
        err = np.mean([abs(packed.travel(s) - y) for s, y, _ in rr], axis=0)
        np.testing.assert_allclose(err, base[part]["native"], rtol=1e-7, atol=1e-7)

    def make(fraction, omit=None):
        a = [r for k in reg["train"] if k != omit for r in rows[k]]
        b = [r for r in pupils["train"] if r[2] != omit]
        if not b:
            return fit(a, leaf, depth)
        c = Counter(i for s, y, i in a)
        weights = [(1 - fraction) / (len(c) * c[i]) for s, y, i in a] + [
            fraction / len(b)
        ] * len(b)
        return fit(a + b, leaf, depth, weights)

    def won(a, b):
        return all(
            a["native"][i] < b["native"][i]
            and a["teacher"][i] <= b["teacher"][i] * 1.05
            for i in (0, 1)
        )

    head = None
    best = None
    validation = []
    for fraction in (0.08, 0.18, 0.32, 0.48):
        m = make(fraction)
        z = compare(m, "validation")
        validation.append([fraction, z])
        score = z["native"][0] + z["native"][1] / 3
        if won(z, base["validation"]) and (best is None or score < best[0]):
            best = (score, fraction)
            head = m
    tag = hashlib.sha256((student / "report.json").read_bytes()).hexdigest()
    result = dict(
        passed=False,
        seedHashes=hashes,
        parameters=[leaf, depth],
        trainingSeeds=list(reg["train"]),
        folds={},
        studentReceiptSHA256=tag,
        baseline=base,
        nativeCounts={k: len(v) for k, v in pupils.items()},
        validation=validation,
    )
    if best:
        fraction = best[1]
        test = compare(head, "test")
        ok = won(test, base["test"])
        result.update(passed=ok, weightOnStudent=fraction, test=test)
        if ok:
            for omit in [None, *reg["train"]]:
                m = head if omit is None else make(fraction, omit)
                packet = pack(m)
                f = WheelForecast(packet)
                for part in ("validation", "test"):
                    rr = pupils[part]
                    a = measure(rr, m)["forecast"]
                    b = np.mean([abs(f.travel(s) - y) for s, y, _ in rr], axis=0)
                    np.testing.assert_allclose(a, b, atol=1e-8)
                key = "all" if omit is None else str(omit)
                p = out / f"{key}.safetensors"
                save_file(packet, p)
                result["folds"][key] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("full", "regular", "student", "previous", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
