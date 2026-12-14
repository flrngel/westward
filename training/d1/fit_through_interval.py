"""Calibrate re-query intervals on observed D1 choices, keeping mandatory events."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from fit_pedal_step import DEV, PARENT, TRAIN
from safetensors.numpy import save_file

from drivers.local_vision.decision_interval import DecisionInterval
from drivers.local_vision.through_interval import (
    AMBER_STOP_CHOICES,
    APPROACH_CHOICES,
    CHOICES,
    FILE,
    MENU_CHOICES,
    RELEASE_CHOICES,
    SCHEMA,
    STOP_CHOICES,
    identity,
    load,
)

VALIDATION = {**DEV, 509017: "round447/starts/509017/reference", 509033: "round447/starts/509033/reference"}


def replay(root, key, name, choices):
    path = root / (name + ".jsonl")
    receipt = json.loads(path.with_suffix(".result.json").read_text())
    if (
        key == 61583
        or receipt["seed"] != key
        or receipt["policyRevision"] != PARENT
        or receipt["startFrame"]
        or receipt.get("branchedFrom")
        or receipt.get("initialAlternative")
    ):
        raise ValueError("Expected unassisted original development controls")
    policies = [DecisionInterval() for _ in choices]
    scores = []
    for p, setting in zip(policies, choices, strict=True):
        p.extension = setting
        scores.append(
            {"seed": key, "setting": setting, "original": 0, "skipped": 0, "extra": 0, "missed": []}
        )
    with path.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            d = row["decisionInterval"]
            if row["observationFrame"] != i * 12 or d["authority"] not in ("model", "guard"):
                raise ValueError("Broken recording")
            state = row["modelInput"]
            active = row["plannerState"]["activeIntent"]
            gap = state["temporal"]["frontGapM"]
            ttc = state["temporal"]["timeToContactS"]
            for p, q in zip(policies, scores, strict=True):
                force, context, trigger = p.event(i / 5.0, state, active["context"]["hazards"], gap, ttc)
                call = bool(trigger and not force)
                if p.extension is None and call != d["modelCalled"]:
                    raise ValueError(f"Reference timing mismatch {key}/{i}")
                if force != (d["authority"] == "guard"):
                    raise ValueError("Changed mandatory control")
                if not call and not force and p.active.get("choice") != d["maneuver"]:
                    q["missed"].append(i * 12)
                q["original"] += int(d["modelCalled"])
                q["extra"] += int(call and not d["modelCalled"])
                q["skipped"] += int(not call and d["modelCalled"])
                # At a newly introduced query the answer is unknown. Charge
                # for the extra call, using logged choices only for playback.
                p.commit(i / 5.0, d["maneuver"], trigger, context, force, state)
    if i + 1 != receipt["controlTicks"] or scores[0]["original"] != receipt["modelCalls"]:
        raise ValueError("Incomplete recording")
    return scores


def calibrate_menu(root, parent, approach=False, release=False, amber=False):
    """Compare each fitted schedule to the loaded through and stop-line intervals."""
    base = load(parent)
    if amber:
        prefix, options = 14, AMBER_STOP_CHOICES
    elif release:
        prefix, options = 11, RELEASE_CHOICES
    elif approach:
        prefix, options = 8, APPROACH_CHOICES
    else:
        prefix, options = 4, MENU_CHOICES
    if base != options[0][:prefix]:
        raise ValueError("Incompatible parent schedule")
    train = {k: replay(root, k, v, [None, base, *options]) for k, v in TRAIN.items()}

    def cost(row):
        return row["original"] - row["skipped"] + row["extra"]

    def saved(rows, i):
        return sum(cost(v[1]) - cost(v[i]) for v in rows.values())

    valid = [
        i
        for i in range(2, len(options) + 2)
        if all(not r[i]["missed"] for r in train.values()) and saved(train, i) > 0
    ]
    report = {"train": train, "passed": False}
    if valid:
        i = max(valid, key=lambda j: saved(train, j))
        setting = options[i - 2]
        val = {k: replay(root, k, v, [None, base, setting]) for k, v in VALIDATION.items()}
        report.update(
            setting=setting,
            validation=val,
            trainCallsSaved=saved(train, i),
            validationCallsSaved=saved(val, 2),
            passed=saved(val, 2) > 0 and not any(r[2]["missed"] for r in val.values()),
        )
    return report


def run(root, parent, out, countdown=False, menu=False, approach=False, release=False, amber=False):
    out.mkdir(exist_ok=True, parents=True)
    if menu or approach or release or amber:
        if countdown or sum((menu, approach, release, amber)) != 1:
            raise ValueError("Fit one extension at a time")
        report = calibrate_menu(root, parent, approach, release, amber)
    else:
        report = calibrate_original(root, parent, countdown)
    if report["passed"]:
        setting = report["setting"]
        ck = out / "checkpoint"
        ck.mkdir(exist_ok=False)
        for f in parent.glob("*.safetensors"):
            shutil.copy2(f, ck / f.name)
        save_file(
            {"setting": np.asarray(setting)},
            str(ck / FILE),
            metadata={"schema": SCHEMA, "base": identity(parent)},
        )
        if load(ck) != setting:
            raise ValueError("Reload mismatch")
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report.get("setting"), report["passed"])


def calibrate_original(root, parent, countdown):

    options = STOP_CHOICES if countdown else CHOICES
    if (parent / FILE).exists():
        raise ValueError("An unmodified parent is required")
    rows = {k: replay(root, k, v, [None, *options]) for k, v in TRAIN.items()}
    report = {"train": rows, "passed": False}
    valid = []
    for i, t in enumerate(options, 1):
        q = rows[11003][i]
        if q["skipped"] - q["extra"] >= 0.05 * q["original"] and not any(
            v[i]["missed"] for v in rows.values()
        ):
            valid.append(t)
    if valid:
        setting = valid[0]
        if countdown:

            def savings(setting):
                i = options.index(setting) + 1
                return sum(v[i]["skipped"] - v[i]["extra"] for v in rows.values())

            setting = max(valid, key=savings)
        val = [replay(root, k, v, [None, setting])[-1] for k, v in VALIDATION.items()]
        report.update(setting=setting, validation=val, passed=not any(q["missed"] for q in val))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--countdown", action="store_true")
    p.add_argument("--menu", action="store_true")
    p.add_argument("--approach", action="store_true")
    p.add_argument("--release", action="store_true")
    p.add_argument("--amber", action="store_true")
    run(**vars(p.parse_args()))
