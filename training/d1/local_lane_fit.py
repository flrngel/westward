"""Fit local maneuver heads on Halo features and stage the validated recipe without submitting it."""

import argparse
import json
import math
import shutil
import sys
from itertools import product
from pathlib import Path

import numpy as np
from decision_dataset import dump
from fit_maneuver_head import fit_menu
from safetensors.numpy import load_file

from drivers.local_vision.maneuver_features import junction_representation
from drivers.local_vision.maneuver_head import (
    RESTART,
    WEIGHTS,
    ManeuverAdapter,
    lane_representation,
    representation,
    restart_representation,
    save_head,
)

# The wider lane kernel needs tighter convergence for equivalent NumPy/Torch predictions.
LANE = ("yield", "proceed")
FACTR = 1000.0
GRAD_TOL = 1e-8


def train(data, targets, path, lane=False, junctions=False):
    """Use the existing full-batch V4 objective, including its separate restart head."""
    groups = {}
    for (names, h, state, prior, _), y in zip(data, targets, strict=True):
        target = np.asarray(y["target"])
        if (target.shape != prior.shape or not np.isfinite(target).all() or min(target) < 0
                or abs(sum(target) - 1) > 1e-6 or names[target.argmax()] != y["label"]):
            raise ValueError("Inconsistent supervision")
        row = {"teacher": names[prior.argmax()], "label": y["label"], "state": state,
                   "teacherDistribution": dict(zip(names, prior)), "targetDistribution": dict(zip(names, target))}
        groups.setdefault(names, []).append((row, (h,)))
    heads, stats = {}, []
    encode = junction_representation if junctions else lane_representation if lane else representation
    for names, examples in groups.items():
        if any(row["teacher"] != row["label"] for row, _ in examples):
            tight = lane and names == LANE
            options = {"ftol": FACTR * np.finfo(float).eps, "gtol": GRAD_TOL} if tight else None
            heads[names], result = fit_menu(examples, names, encode,
                                            options=options)
            stats.append(result)
    specialist, result = fit_menu(groups[RESTART], RESTART, restart_representation)
    path.mkdir(parents=True)
    save_head(path, heads, specialist, lane=lane, **({"junctions": True} if junctions else {}))
    dump(path / "fit.json", stats + [dict(result, restart=True)])


def compare_reference(halo, v4, output):
    receipt = json.loads((v4 / "training.json").read_text())
    folder = halo / "train"
    if (sha(v4 / WEIGHTS) != receipt["sha256"] or
            any(sha(folder / f) != value for f, value in receipt["trainingFiles"].items())):
        raise ValueError("Wrong Halo reference files")
    train(list(features(folder)), records(folder / "targets.jsonl"), output)
    a, b = (load_file(p / WEIGHTS) for p in (v4, output))
    if a.keys() != b.keys() or list(ManeuverAdapter(v4).heads) != list(ManeuverAdapter(output).heads):
        raise ValueError("Changed head structure")
    error = max(float(np.max(abs(a[k] - b[k]))) for k in a)
    if not error <= 1e-6:
        raise ValueError(f"V4 parity failed: {error}")
    return error


def evaluate(heads, folder, prefix):
    inputs = list(features(folder))
    answers = [heads.predict(*x[:4]) for x in inputs]
    labels = records(folder / "targets.jsonl")
    misses, holds, releases = [], [], []
    for i, (x, p, y) in enumerate(zip(inputs, answers, labels, strict=True)):
        names, label = x[0], y["label"]
        if names[p.argmax()] != label:
            misses.append(i)
        if i >= prefix:
            (holds if label == "yield" else releases).append(-math.log(p[names.index(label)]))
    report = {"rows": len(inputs), "correct": len(inputs) - len(misses), "misses": misses,
                  "originalCorrect": prefix - sum(i < prefix for i in misses),
                  "extraHolds": len(holds), "extraReleases": len(releases)}
    if holds and releases:
        report["balancedNLL"] = float((np.mean(holds) + np.mean(releases)) / 2)
    return report


def stage(westward, source, output, targets, lane, junctions=False):
    """Stage the selected encoder and full-batch size in a private copy of V4."""
    code = output / "competition/westward"
    code.mkdir(parents=True)
    for file in ("choice.py", "evaluate.py", "train.py", "recipe.yaml"):
        shutil.copyfile(westward / file, code / file)
    feature = Path("simulator/drivers/local_vision/maneuver_features.py")
    (code / feature).parent.mkdir(parents=True)
    source_feature = Path(__file__).resolve().parents[2] / "drivers/local_vision/maneuver_features.py"
    shutil.copyfile(source_feature if lane else westward / feature, code / feature)
    if junctions:
        with (code / feature).open("a") as f:
            f.write("\nSCHEMA = JUNCTION_SCHEMA\n")
        # The older encoder remains callable from junction_representation.
        for file in ("choice.py", "train.py"):
            module = code / file
            token = "    representation,\n"
            source_text = module.read_text()
            if source_text.count(token) != 1:
                raise ValueError("Unexpected Halo encoder import")
            module.write_text(source_text.replace(token, "    junction_representation as representation,\n"))
    edits = {
        "train.py": {"len(data) != 72": f"len(data) != {len(targets)}",
                     "the 72 unique training rows": f"the {len(targets)} unique training rows"},
        "recipe.yaml": {"per_device_train_batch_size: 72": f"per_device_train_batch_size: {len(targets)}"},
    }
    if lane:
        edits["train.py"].update({
            "def __init__(self, n):": "def __init__(self, n, tight=False):\n        self.tight = tight",
            "1e7,": f"{FACTR} if self.tight else 1e7,",
            "1e-5,": f"{GRAD_TOL} if self.tight else 1e-5,",
            'Search(p.numel()) for p in self.param_groups[0]["params"]':
                f"Search(m.weight.numel(), names == {LANE!r}) for m, names in "
                "zip(model.menus, [*model.names, None], strict=True)",
        })
        edits["recipe.yaml"]["max_steps: 256"] = "max_steps: 768"
    for file, replacements in edits.items():
        content = (code / file).read_text()
        for token, replacement in replacements.items():
            if content.count(token) != 1:
                raise ValueError("Expected the V4 full-batch trainer")
            content = content.replace(token, replacement)
        (code / file).write_text(content)
    folder = output / "features/train"
    shutil.copytree(source, folder)
    (folder / "targets.jsonl").write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in targets))
    dump(output / "files.json", {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob("*")) if p.is_file()})


def experiment(westward, reference, v4, data, output):
    output.mkdir(parents=True)
    error = compare_reference(reference, v4, output / "reproduced-v4")
    manifest = json.loads((data / "manifest.json").read_text())
    meta = manifest["splits"]
    flow = manifest["schema"] in {"westward.d1-flow.v6", "westward.d1-junctions.v7", "westward.d1-tactical.v8"}
    junctions = manifest["schema"] == "westward.d1-junctions.v7"
    root = data / "features"
    folder = root / "train"
    original = meta["train"]["originalRows"]
    inputs = list(features(folder))
    labels = records(folder / "targets.jsonl")
    if (len({x[-1] for x in inputs}) != len(inputs) or len(inputs) != meta["train"]["rows"]
            or records(folder / "inputs.jsonl")[:original] != records(reference / "train/inputs.jsonl")
            or labels[:original] != records(reference / "train/targets.jsonl")):
        raise ValueError("Training split does not extend V4")
    report = {"referenceMaxAbsError": error, "referenceSHA256": sha(v4 / WEIGHTS), "candidates": {}}
    options = report["candidates"]
    validation = root / "validation"
    n = meta["validation"]["originalRows"]
    baseline = evaluate(ManeuverAdapter(v4), validation, n)
    report["referenceValidation"] = baseline
    selected, score = None, (len(baseline["misses"]), baseline["balancedNLL"])
    variants = {}
    for lane, strength in product((False, True), (.2, .4, .6, .75, .9, 1.)):
        name = ("context" if lane else "lane") + f"-{round(strength * 100)}"
        targets = []
        for i, (x, y) in enumerate(zip(inputs, labels, strict=True)):
            names, _, _, p, _ = x
            # On the expanded moving-lead split also balance confirmed near
            # holds. Preserve paired corrections and the full V4 prefix.
            demonstrated = y["label"] == "proceed" or (flow and names == LANE and y["label"] == "yield")
            if i >= original and demonstrated and names[p.argmax()] == y["label"]:
                # Stronger junction imitation displaced a paired creep correction.
                # Keep its soft alternatives while fitting the lane menu independently.
                weight = min(.75, strength) if junctions and names == ("yield", "proceed", "creep") else strength
                target = (1-weight)*p + weight*(np.arange(len(p)) == p.argmax())
                y = {"label": y["label"], "target": target.tolist()}
            targets.append(y)
        variants[name] = targets, lane, junctions and lane
        path = output / name
        train(inputs, targets, path, lane, junctions and lane)
        heads = ManeuverAdapter(path)
        valid = evaluate(heads, validation, n)
        fit = evaluate(heads, folder, original)
        options[name] = {"validation": valid, "train": fit, "sha256": sha(path / WEIGHTS)}
        rank = (len(valid["misses"]), valid["balancedNLL"])
        if not fit["misses"] and set(valid["misses"]) <= set(baseline["misses"]) and rank < score:
            selected, score = name, rank
    report["selected"] = selected
    dump(output / "results.json", report)
    if selected is None:
        raise ValueError("No candidate improved validation while preserving previous choices")
    # Materialize the exact ordered training tensors and targets before opening the test split.
    stage(westward, folder, output / "halo", *variants[selected])
    test = root / "test"
    report["diagnostic"] = {k: evaluate(ManeuverAdapter(path), test, meta["test"]["originalRows"])
                            for k, path in (("v4", v4), (selected, output / selected))}
    dump(output / "results.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("westward", "reference", "v4", "data", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.westward.resolve()))
    from choice import features, records, sha
    experiment(**vars(args))
