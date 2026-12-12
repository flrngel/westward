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
    CHOICES,
    FILE,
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


def run(root, parent, out, countdown=False):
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
        if report["passed"]:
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--countdown", action="store_true")
    run(**vars(p.parse_args()))
