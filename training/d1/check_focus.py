"""Audit split independence and test the first-order D1 learning signal without updating weights."""

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import snapshot_download
from mlx_vlm import load
from scipy.optimize import LinearConstraint, linprog, minimize

from decision_dataset import dump
from local_fit import MODEL, REVISION, features, loss_gradient, rows
from drivers.local_vision.memory_pressure import FOOTPRINT_LIMIT, footprint, require_headroom


def check_files(data):
    manifest = json.loads((data/"manifest.json").read_text())
    seen = set()
    stations = {}
    splits = {}
    for split, meta in manifest["splits"].items():
        folder = data/split
        for name in ("rows", "evidence"):
            if hashlib.sha256((folder/f"{name}.jsonl").read_bytes()).hexdigest() != meta[f"{name}SHA256"]:
                raise ValueError(f"Unexpected {split} {name}")
        records = rows(data, split)
        evidence = [json.loads(line) for line in (folder/"evidence.jsonl").read_text().splitlines()]
        stations[split] = [ev["stationM"] for ev in evidence]
        mass = Counter()
        for row, ev in zip(records, evidence, strict=True):
            if row["pixels"] in seen or row["image"] != f"images/{ev['case']}.png":
                raise ValueError("Overlapping image or mismatched evidence")
            seen.add(row["pixels"])
            if (ev["seed"] == manifest["testSeed"]) != (split == "test"):
                raise ValueError("Test traffic seed leaked across splits")
            if set(row["state"]) != {"task", "vehicle", "navigation", "road", "nearbyRoadUsers", "feasiblePaths", "temporal"}:
                raise ValueError("Unexpected policy input")
            target = row["targetDistribution"]
            if (set(target) != set(row["query"]["maneuver"]["criteria"]) or min(target.values()) < 0
                    or not math.isclose(sum(target.values()), 1.0, abs_tol=1e-5)
                    or max(target, key=target.get) != ev["label"] or ev["label"] != row["label"]):
                raise ValueError("Invalid target")
            changed = row["teacher"] != row["label"]
            mass[changed] += row["sampleWeight"]
            if changed:
                if {t["action"] for t in ev["trials"]} != {row["label"], row["teacher"]}:
                    raise ValueError("Mismatched intervention")
                for action in set(target) - {row["label"], row["teacher"]}:
                    if target[action] != row["teacherDistribution"][action]:
                        raise ValueError("Changed an untested option")
        if len(records) != meta["rows"] or not math.isclose(sum(mass.values()), len(records), abs_tol=1e-6):
            raise ValueError("Incorrect sample weight or row count")
        if split == "train":
            if not all(0.14999 <= r["sampleWeight"] <= 3.00001 for r in records):
                raise ValueError("Training weight out of bounds")
        elif any(r["sampleWeight"] != 1 for r in records):
            raise ValueError("Evaluation weights must be uniform")
        splits[split] = records
    distance = min(abs(t-v) for t in stations["train"] for v in stations["validation"])
    if distance < 35:
        raise ValueError("Validation approach too close to training")
    return splits, round(distance, 2)


def native_scores(example, row):
    # The served FP16 product can tie where a float32 approximation breaks the tie.
    h, embedding, forms, temperature = example[:4]
    logits = mx.array(h[None], dtype=mx.float16) @ mx.array(embedding, dtype=mx.float16).T
    values = np.array(logits.astype(mx.float32))[0][forms]
    scores = values.max(axis=1) / temperature
    probs = np.exp(scores - scores.max())
    probs /= probs.sum()
    names = row["query"]["maneuver"]["criteria"]
    expected = [row["teacherDistribution"][name] for name in names]
    if not np.allclose(probs, expected, atol=1e-6, rtol=0):
        raise ValueError(f"Native probabilities diverged at {row['frame']}")
    return values


def frozen_model():
    require_headroom()
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(96 * 1024**2)
    source = snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                               allow_patterns=["*.safetensors", "*.json", "*.jinja"])
    return load(source)[0]


def readout(model, folder, records):
    require_headroom()
    if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
        raise SystemExit("D1 memory budget reached")
    examples = features(model, folder, records)
    return [(x, native_scores(x, row)) for x, row in zip(examples, records, strict=True)]


def train_signal(group):
    unit = np.ones_like(group[0][0][0])
    gradients = [loss_gradient((*x[:-1], 1.0), unit, native_scores=z)[2] for x, z in group]
    counts = Counter(x[8] for x, _ in group)
    initial = np.array([len(group) / (2 * counts[x[8]]) for x, _ in group])
    return np.array(gradients, dtype=np.float64), initial


def balance_training(data):
    """Find the closest weights to a 50:50 split that avoid opposing a training example."""
    records = rows(data, "train")
    group = readout(frozen_model(), data/"train", records)
    gradients, initial = train_signal(group)
    n = len(records)
    gram = gradients @ gradients.T
    # Entry i,j is the contribution of j to reducing loss i, relative to i on its own.
    if not np.isfinite(gram).all() or np.any(gram.diagonal() <= 0):
        raise ValueError("Degenerate training signal")
    contributions = gram / gram.diagonal()[:, None]
    limits = [(0.15, 3.0)] * n

    # First maximize the worst relative decrease. A common positive margin must exist.
    best = linprog(np.r_[np.zeros(n), -1], A_ub=np.c_[-contributions, np.ones(n)],
                   b_ub=np.zeros(n), A_eq=[np.r_[np.ones(n), 0]], b_eq=[n],
                   bounds=limits + [(None, None)])
    if not best.success or best.x[-1] <= 0:
        raise ValueError("Training signals conflict under the configured weight bounds")
    # Keep half that margin and stay as close to the initial allocation as possible.
    margin = best.x[-1] / 2
    solution = minimize(lambda w: 0.5 * np.sum((w-initial)**2), initial, jac=lambda w: w-initial,
                        bounds=limits, method="SLSQP", options={"ftol": 1e-10},
                        constraints=[LinearConstraint(np.ones(n), n, n),
                                     LinearConstraint(contributions, margin, np.inf)])
    weights = np.round(solution.x, 8)
    if not solution.success or np.min(contributions @ weights - margin) < -1e-6:
        raise ValueError("Could not preserve the requested training margin")
    path = data/"train/rows.jsonl"
    with path.open("w") as out:
        for row, weight in zip(records, weights, strict=True):
            row["sampleWeight"] = float(weight)
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
    corrected = sum(row["sampleWeight"] for row in records if row["teacher"] != row["label"])
    return dict(model=MODEL, revision=REVISION, initialCorrectionShare=0.5, correctionShare=corrected/n,
                minimumWeight=float(weights.min()), maximumWeight=float(weights.max()),
                bestCommonMargin=float(best.x[-1]), minimumRelativeLossDecrease=float(margin))


def diagnose(data):
    records, distance = check_files(data)
    model = frozen_model()
    groups = {name: readout(model, data/name, items) for name, items in records.items()}
    # Differentiate the proposed loss only. No optimizer, parameter assignment or checkpoint.
    unit = np.ones_like(groups["train"][0][0][0])
    gradients, initial = train_signal(groups["train"])
    weights = [r["sampleWeight"] for r in records["train"]]
    updates = -np.array([initial, weights]) @ gradients
    norms = np.linalg.norm(updates, axis=1)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("No usable training gradient")
    baseline, direction = updates / norms[:, None]
    result = dict(model=MODEL, revision=REVISION, minimumDevelopmentSeparationM=distance,
                  scope="Frozen hidden states and D1 final normalization. Directional derivatives only.",
                  splits={})
    for name, group in groups.items():
        by_kind = {"corrections": [], "retention": []}
        for row, (x, scores) in zip(records[name], group, strict=True):
            # Use hard target log likelihood on the evaluation side, ignoring loss weights.
            hard = (*x[:6], 0.0, *x[7:10], 1.0)
            loss, correct, grad = loss_gradient(hard, unit, native_scores=scores)
            changed = row["teacher"] != row["label"]
            if bool(correct) == changed:
                raise ValueError("Analytic readout differs from the native choice")
            by_kind["corrections" if changed else "retention"].append(
                dict(image=row["image"], frame=row["frame"], action=row["label"], probability=math.exp(-loss),
                     initialLogProbabilitySlope=float(-grad @ baseline),
                     logProbabilitySlope=float(-grad @ direction)))
        result["splits"][name] = {}
        for kind, details in by_kind.items():
            slopes = [d["logProbabilitySlope"] for d in details]
            result["splits"][name][kind] = dict(count=len(slopes), positive=sum(x>0 for x in slopes),
                initialPositive=sum(d["initialLogProbabilitySlope"]>0 for d in details),
                meanLogProbabilitySlope=float(np.mean(slopes)), examples=details)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    dump(args.report, diagnose(args.dataset))
