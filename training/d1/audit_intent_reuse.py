"""Screen interval-only checkpoint changes until the first different D1 maneuver.

This replays logged observations. It cannot measure a new journey or award a pass.
"""

import argparse
import hashlib
import io
import json
import os
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from build import view
from check_focus import frozen_model
from compare_commute import receipt
from PIL import Image

from drivers.local_vision.camera_runtime import camera_runtime
from drivers.local_vision.decision_interval import DecisionInterval
from drivers.local_vision.maneuver_head import attach
from drivers.local_vision.memory_pressure import (
    FOOTPRINT_LIMIT,
    footprint,
    require_headroom,
)
from drivers.local_vision.through_interval import FILE, identity, load


def restore_query(row):
    from drivers.local_vision.direct_policy import describe_open_lane, maneuver_query
    from drivers.local_vision.trajectory_planner import DESCRIPTIONS

    scene = row["roadScene"]
    state = row["modelInput"]
    choices = state["feasiblePaths"]
    if (
        set(choices) != {"yield", "proceed"}
        or scene["occludedSides"]
        or "laneEndAheadM" in scene
        or any("checkedPassage" in p for p in choices.values())
        or any(
            p.get("checkedTurnPastQueue") or "laneTraffic" in p or "slowerLeadM" in p
            for p in scene["plans"]
            if p["allowed"]
        )
    ):
        raise ValueError(f"No original prompt for this specialized menu at {row['observationFrame']}")
    query, _ = maneuver_query(scene["signal"], {n: DESCRIPTIONS[n] for n in choices})
    if corridor := state["road"].get("forwardCorridor"):
        describe_open_lane({"road": {}}, query, corridor["visiblePavementM"])
    return query


def revision(ck):
    h = hashlib.sha256()
    for shard in sorted(ck.glob("*.safetensors")):
        h.update(hashlib.sha256(shard.read_bytes()).digest())
    return h.hexdigest()


def run(movie, checkpoint, prefix, out):
    started = time.monotonic()
    src = receipt(movie)
    trial = json.loads(prefix.with_suffix(".result.json").read_text())
    parent = identity(checkpoint)
    current = revision(checkpoint)
    if (
        parent != src["policyRevision"]
        or current != trial["policyRevision"]
        or not (checkpoint / FILE).exists()
        or src["decisionInputSchema"] != "road"
        or src["cameraRuntime"] != camera_runtime()
        or any(
            trial[k] != src[k]
            for k in (
                "cameraRuntime",
                "routeIndex",
                "trafficDensity",
                "seed",
                "controlHz",
                "instrumentHz",
                "decisionInputSchema",
            )
        )
        or trial.get("startFrame")
        or trial.get("routeStartM")
        or trial.get("branchedFrom")
        or trial.get("initialAlternative")
    ):
        raise ValueError("Expected the same native drive and an interval-only checkpoint change")
    decision = DecisionInterval()
    decision.extension = load(checkpoint)
    model = None
    calls = shared = inferred = checked = changed = verified = 0
    divergence = None
    with (
        movie.with_suffix(".jsonl").open() as lines,
        prefix.with_suffix(".jsonl").open() as proof,
        ZipFile(movie.with_suffix(".inputs.zip")) as imgs,
    ):
        for i, line in enumerate(lines):
            fr = i * 12
            row = json.loads(line)
            d = row["decisionInterval"]
            prev = row["plannerState"]["activeIntent"]
            state = row["modelInput"]
            original = state["temporal"]
            if (
                row["observationFrame"] != fr
                or row["revision"] != parent
                or d["authority"] not in ("model", "guard")
                or any(row["operator"]["actualCommand"][k] != v for k, v in row["command"].items())
            ):
                raise ValueError("Broken source")
            now = i / 5.0
            active = decision.active
            forced, context, trigger = decision.event(
                now, state, prev["context"]["hazards"], original["frontGapM"], original["timeToContactS"]
            )
            state = {
                **state,
                "temporal": {
                    **original,
                    "trigger": trigger,
                    "previousManeuver": active.get("choice"),
                    "intentAgeS": round(now - active["start"], 2) if active else None,
                },
            }
            query = {}
            if trigger and not forced:
                query = row["modelQuery"] or restore_query(row)
            result = None
            if forced:
                choice = "yield"
            elif not trigger:
                choice = active["choice"]
            else:
                calls += 1
                if d["modelCalled"] and original == state["temporal"]:
                    result = row["answers"]["maneuver"]
                    shared += 1
                else:
                    require_headroom()
                    if model is None:
                        model = frozen_model()
                        attach(model, checkpoint)
                    if footprint(os.getpid()) >= FOOTPRINT_LIMIT:
                        raise MemoryError("D1 replay budget reached")
                    pixels = view(row, imgs.read(f"{fr:07}.jpg"))
                    model.engine.adapter.pass_geometry = row["onboardPassGeometry"]
                    with Image.open(io.BytesIO(pixels)) as image:
                        result = model.system_one(state, query, media=[image.convert("RGB")])["answers"][
                            "maneuver"
                        ]
                    inferred += 1
                choice = result["choice"]
            actual = decision.commit(now, choice, trigger, context, forced, state)
            if i < trial["controlTicks"]:
                x = json.loads(next(proof))
                if (
                    x["revision"] != current
                    or x["observationFrame"] != fr
                    or x["modelInput"] != state
                    or x["modelQuery"] != query
                    or x["decisionInterval"] != actual
                    or any(
                        x[k] != row[k]
                        for k in (
                            "modelViewSHA256",
                            "inputSHA256",
                            "samples",
                            "command",
                            "onboardPassGeometry",
                        )
                    )
                ):
                    raise ValueError(f"Live prefix differs at {fr}")
                if result is not None:
                    check = x["answers"]["maneuver"]["probabilities"]
                    np.testing.assert_allclose(
                        [result["probabilities"][k] for k in check],
                        list(check.values()),
                        rtol=1e-6,
                        atol=1e-6,
                    )
                    verified += 1
                checked += 1
            if choice != d["maneuver"]:
                divergence = {"frame": fr, "original": d["maneuver"], "proposed": choice}
                break
            if actual["modelCalled"] != d["modelCalled"]:
                changed += 1
        if (
            checked != trial["controlTicks"]
            or verified != trial["modelCalls"]
            or (not divergence and i + 1 != src["controlTicks"])
        ):
            raise ValueError("Incomplete transcript")
    report = {
        "kind": "Interval-only replay, no physical result",
        "parent": parent,
        "candidate": current,
        "archivedTicks": src["controlTicks"],
        "scannedTicks": i + 1,
        "originalCalls": src["modelCalls"],
        "proposedCalls": calls,
        "reusedAnswers": shared,
        "newInferences": inferred,
        "changedQueries": changed,
        "verifiedTicks": checked,
        "verifiedCalls": verified,
        "firstDifferentManeuver": divergence,
        "wallSeconds": round(time.monotonic() - started, 2),
    }
    out.write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("movie", "checkpoint", "prefix", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
