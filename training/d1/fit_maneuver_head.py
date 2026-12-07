"""Fit an onboard D1 residual choice head and evaluate the reloaded local checkpoint."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from check_focus import check_files, frozen_model, readout
from decision_dataset import dump, rows
from drivers.local_vision.maneuver_head import (
    RESTART, WEIGHTS, activations, attach, representation, restart_representation, save_head,
)
from drivers.local_vision.memory_pressure import require_headroom
from local_fit import MODEL, REVISION, infer


def fit_menu(records, names, encode=representation, *, options=None):
    centers = np.stack([encode(x[0], row["state"]) for row, x in records])
    gram = np.stack([activations(x, centers) for x in centers])
    base = np.log([[r["teacherDistribution"][k] for k in names] for r, _ in records])
    target = np.array([[r["targetDistribution"][k] for k in names] for r, _ in records])

    def objective(flat):
        coefficients = flat.reshape(base.shape)
        residual = gram @ coefficients
        logits = base + residual
        # The norm penalty limits logit movement between neighboring camera embeddings.
        loss = -(target * log_softmax(logits, axis=1)).sum() + 0.02 * (coefficients * residual).sum()
        grad = gram @ (softmax(logits, axis=1) - target + 0.04 * coefficients)
        return loss, grad.ravel()

    initial = np.zeros(base.size)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True, options=options)
    if not result.success or not np.isfinite(result.fun) or result.fun >= objective(initial)[0]:
        raise ValueError(f"Optimization failed for {names}: {result.message}")
    stats = dict(actions=names, count=len(records), corrections=sum(r["teacher"] != r["label"] for r, _ in records),
                 steps=result.nit, initialObjective=objective(initial)[0], objective=result.fun)
    return (centers, result.x.reshape(base.shape)), stats


def fit(model, dataset, records, *, restart=False):
    observed = readout(model, dataset / "train", records)
    groups = {}
    for row, (example, _) in zip(records, observed, strict=True):
        names = tuple(row["query"]["maneuver"]["criteria"])
        groups.setdefault(names, []).append((row, example))
    heads, stats = {}, []
    for names, examples in groups.items():
        if any(row["label"] != row["teacher"] for row, _ in examples):
            heads[names], result = fit_menu(examples, names)
            stats.append(result)
    if not heads:
        raise ValueError("Missing measured corrections")
    specialist = None
    if restart:
        specialist, result = fit_menu(groups[RESTART], RESTART, restart_representation)
        stats.append(dict(result, context="restricted side visibility at low speed"))
    return heads, stats, specialist


def evaluate(model, folder, records):
    decisions = []
    for i, (row, evidence) in enumerate(zip(records, rows(folder / "evidence.jsonl"), strict=True)):
        if i % 10 == 0:
            require_headroom()
        result = infer(model, folder, row)
        label = row["label"]
        decisions.append(dict(case=evidence["case"], scenario=evidence["scenario"], stationM=evidence["stationM"],
                              seed=evidence["seed"], frame=row["frame"], target=label, base=row["teacher"],
                              selected=result["choice"], before=row["teacherDistribution"][label],
                              after=result["probabilities"][label]))
    corrections = [e for e in decisions if e["base"] != e["target"]]
    retained = [e for e in decisions if e["base"] == e["target"]]
    return dict(rows=len(records), baseMatches=len(retained), corrections=len(corrections),
                corrected=sum(e["selected"] == e["target"] for e in corrections),
                retained=sum(e["selected"] == e["target"] for e in retained),
                baseNLL=-sum(math.log(e["before"]) for e in decisions) / len(records),
                candidateNLL=-sum(math.log(e["after"]) for e in decisions) / len(records),
                changes=[e for e in decisions if e["base"] != e["selected"]])


def train(dataset, output, *, restart=False):
    if output.exists():
        raise FileExistsError(output)
    groups, distance = check_files(dataset)
    manifest = json.loads((dataset / "manifest.json").read_text())
    if manifest["schema"] != "westward.d1-contrast.v3":
        raise ValueError("Expected the V3 training split")
    model = frozen_model()
    heads, stats, specialist = fit(model, dataset, groups["train"], restart=restart)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        save_head(stage, heads, specialist)
        digest = hashlib.sha256((stage / WEIGHTS).read_bytes()).hexdigest()
        report = dict(model=MODEL, revision=REVISION, checkpointSHA256=digest, menus=stats,
                      dataset=manifest, separationM=distance, scores={})
        # The checkpoint is fixed before either development partition is scored.
        for name in ("validation", "test"):
            readout(model, dataset / name, groups[name])
        attach(model, stage)
        for name, records in groups.items():
            result = evaluate(model, dataset / name, records)
            report["scores"][name] = result
            print(name, {k: v for k, v in result.items() if k != "changes"}, flush=True)
        dump(stage / "evaluation.json", report)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--restart", action="store_true", help="Fit the low-speed side-visibility readout")
    args = parser.parse_args()
    train(args.dataset, args.output, restart=args.restart)
