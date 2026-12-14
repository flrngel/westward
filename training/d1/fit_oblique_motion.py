"""Fit transverse velocity on independent camera trips. Check the actual swept predictions."""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from fit_queue_tracking import export
from label_body_motion import overlap, paths, transform
from measure_corridor import SECTIONS, TEACHERS, camera_source, load_truth

from drivers.local_vision import depth_rate
from drivers.local_vision import oblique_motion as motion

DEPTH_SECTIONS = {
    481093: "round416/small/reference",
    **{k: f"round443/starts/{k}/reference" for k in (503011, 503033, 503047, 507013)},
    **{k: f"round447/starts/{k}/reference" for k in (509017, 509033)},
}


def paired_tape(root, seed, native):
    if seed == 61583 or seed not in ((11003, *SECTIONS, *DEPTH_SECTIONS) if native else TEACHERS):
        raise ValueError("Expected an independent traffic tape")
    if native and seed in DEPTH_SECTIONS:
        src = (root / DEPTH_SECTIONS[seed]).with_suffix(".jsonl")
        truth = root / "round524/truth"
    else:
        src, truth = camera_source(root, seed, native)
    check = json.loads((truth / f"{seed}.json").read_text())
    if native:
        with src.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    else:
        meta = json.loads((src.parent / "complete.json").read_text())
        digest = meta["source"]
        with gzip.open(src) as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != meta["cameraArchive"]["sha256"]:
                raise ValueError("Changed camera tape")
    if check["source"] != digest or not check["complete"] or check["seed"] != seed:
        raise ValueError("Unpaired physical observations")
    return src, load_truth(truth / f"{seed}.jsonl.gz")


def collect(root, seed, native, *, drift=False, depth=False, optical=False):
    from drivers.local_vision import optical_approach

    traces = {}
    src, frames = paired_tape(root, seed, native)
    with src.open() if native else gzip.open(src) as stream:
        for r in map(json.loads, stream):
            scene = r["roadScene" if native else "scene"]
            frame = r["observationFrame" if native else "frame"]
            obs = r["observation"]
            speed = obs["vehicle"]["wheelSpeedMps"]
            if optical:
                traces = optical_approach.history(traces, frame / 60, speed, obs["surround"]["tracks"])
                if speed < 2:
                    continue
            j = scene["junction"]
            if (
                (speed < 0.5 if depth else speed <= 2)
                or scene["crosswalk"]
                or (not optical and j and abs(j["distanceM"]) < 23)
                or obs["surround"]["cornerHazard"]
                or frame not in frames
                or frame + 180 not in frames
            ):
                continue
            for actor in scene["actors"]:
                # History smooths the rendering after the planner has used
                # the raw observation. Fit in that same pre-smoothing space.
                b = actor.get("observedFootprint", actor["footprint"])
                raw = {**actor, "footprint": b}
                values = motion.features(raw)
                if drift:
                    values = motion.receding_drift(raw, scene["lane"]) if values is None else None
                if depth:
                    values = depth_rate.features(raw, scene["lane"], obs["vision"]["frontGapM"])
                if optical:
                    values = optical_approach.features(raw, scene["lane"], traces)
                    # Scale from object size is observable near junctions too.
                    # Use these for rate estimation only. The planner keeps its
                    # original crossing forecasts at every junction.
                    if values and j and abs(j["distanceM"]) < 23:
                        values = (*values[:3], False)
                if values is None:
                    continue
                world, local = frames[frame]
                future = [frames[frame + i * 12][1] for i in range(1, 16)]
                anchor = np.array(b["center"])
                near = sorted(
                    (np.linalg.norm(transform(car, world)[:2] - anchor), k)
                    for k, car in local.items()
                    if abs(car[5] - b["widthM"]) < 0.85 and abs(car[6] - b["lengthM"]) < 3.5
                )
                match = None
                if near and near[0][0] < 2.2 and (len(near) == 1 or near[1][0] - near[0][0] > 1.1):
                    k = near[0][1]
                    if all(k in cars for cars in future):
                        match = np.stack([transform(cars[k], world) for cars in [local, *future]])
                conflict = scene["plans"][1]["conflict"]
                selected = bool(conflict and actor["id"] == conflict["actor"])
                sweeps = paths(scene, speed)
                if sweeps is None:
                    raise ValueError("Cannot check the physical sweep")
                # Never infer free road from a failed identity match. Compare
                # against every body, even on an unpaired camera detection.
                risk = selected and any(
                    overlap(
                        np.tile(point, (len(cars), 1)),
                        np.stack([transform(car, world) for car in cars.values()]),
                        0.18 if depth or optical else 0.12,
                    )
                    for point, cars in zip(sweeps[0], future, strict=True)
                    if cars
                )
                yield {
                    "seed": seed,
                    "frame": frame,
                    "actor": actor["id"],
                    "match": match,
                    "values": values,
                    "age": actor["ageS"],
                    "margin": actor.get("poseAllowanceM", 0.0) if depth or optical else 0.0,
                    "sweep": sweeps,
                    "shape": b,
                    "selected": selected,
                    "risk": risk,
                }


def fit(rows):
    # Fit the velocity after the short protected prefix. Only the component
    # across the car's reported direction is adjusted, never its depth rate.
    pairs = []
    for row in rows:
        y = row["match"]
        if y is not None:
            vx, _, correction = row["values"][:3]
            if len(row["values"]) == 3:
                pairs.append((correction, y[5, 0] - y[0, 0] - vx))
            else:
                for j in (4, 5, 7, 9):
                    t = j / 5
                    pairs.append(((t - row["values"][3]) * correction, y[j, 0] - y[0, 0] - vx * t))
    a, b = np.asarray(pairs).T
    return float(np.clip((a @ b) / (a @ a), 0, 1))


def boxes(row, t, weight, model):
    b = row["shape"]
    points = np.array([model.displacement(row["values"], weight, u) for u in t])
    return np.column_stack(
        [
            points + b["center"],
            np.tile([math.radians(b["axisDeg"]), b["widthM"], b["lengthM"]], (len(t), 1)),
        ]
    )


def grade(rows, gain, model=motion):
    index = 10 if model is depth_rate else 5
    s = Counter()
    for row in rows:
        b = row["shape"]
        t = np.arange(1, 16) * 0.2

        old, new = boxes(row, t, 0, model), boxes(row, t, gain, model)
        margin = 0.09 * t + 0.3 * row["age"] + row["margin"]
        y = row["match"]
        s["eligible"] += 1
        if y is not None:
            truth = y[index, :2] - y[0, :2] + b["center"]
            s["matched"] += 1
            s["before"] += float(np.linalg.norm(old[index - 1, :2] - truth))
            s["after"] += float(np.linalg.norm(new[index - 1, :2] - truth))
        for i, path in enumerate(row["sweep"]):
            was = overlap(path, old, margin)
            now = overlap(path, new, margin + model.EXTRA_MARGIN)
            if y is not None:
                actual = overlap(path, y[1:], 0.12)
                s["miss"] += int(actual and was and not now)
                s["extra"] += int(not actual and now and not was)
                s["recovered"] += int(not actual and was and not now)
            if not i and row["selected"] and was and not now:
                s["released"] += 1
                s["unsafe"] += int(row["risk"])
    if s["matched"]:
        for k in ("before", "after"):
            s[k] /= s["matched"]
    return dict(s)


def train(root, parent, out, drift=False):
    out.mkdir(exist_ok=True, parents=True)
    train = {k: list(collect(root, k, False, drift=drift)) for k in TEACHERS[:4]}
    all_rows = [row for group in train.values() for row in group]
    gain = fit(all_rows)
    folds = {k: grade(rows, fit([r for r in all_rows if r["seed"] != k])) for k, rows in train.items()}
    validation = {k: grade(collect(root, k, False, drift=drift), gain) for k in TEACHERS[4:]}
    replay = {k: grade(collect(root, k, True, drift=drift), gain) for k in (11003, *SECTIONS)}
    passed = (
        0 < gain <= 1
        and all(
            s.get("matched") and s["after"] < s["before"] for s in [*folds.values(), *validation.values()]
        )
        and all(
            not (s.get("miss") or s.get("unsafe"))
            for s in [*folds.values(), *validation.values(), *replay.values()]
        )
        and sum(s.get("released", 0) for s in replay.values()) > 0
    )
    if passed:
        if drift:
            from drivers.local_vision.maneuver_features import WEIGHTS

            original = motion.load(parent / motion.FILE, parent / WEIGHTS)
            if not isinstance(original, float):
                raise ValueError("Expected original oblique fit")
            gain = (original, gain)
        export(parent, out, gain, module=motion, key="gain")
    report = {"gain": gain, "folds": folds, "validation": validation, "replay": replay, "passed": passed}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--drift", action="store_true")
    train(**vars(parser.parse_args()))
