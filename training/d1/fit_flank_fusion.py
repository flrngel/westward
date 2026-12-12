"""Train a three-camera car pose and verify against independent physical actor sweeps."""

import argparse
import gzip
import json
import math
import shutil
from pathlib import Path

import numpy as np
from fit_oblique_motion import DEPTH_SECTIONS, paired_tape
from label_body_motion import overlap, paths, transform
from measure_corridor import SECTIONS, TEACHERS
from safetensors.numpy import save_file

from drivers.local_vision import flank_fusion as fusion
from drivers.local_vision import through_interval
from drivers.local_vision.maneuver_features import WEIGHTS


def target(world, cars, sign, boxes):
    candidates = []
    for car in cars.values():
        if car[1] not in ("car", "van", "truck", "bus"):
            continue
        x, z, theta, width, length = transform(car, world)
        if not 0 < x * sign < 9 or abs(z) > 6:
            continue
        yaw = (math.degrees(theta) + 90) % 180 - 90
        body = {
            "center": [x, z],
            "axisDeg": yaw,
            "widthM": width,
            "lengthM": length,
            "heightM": 1.55,
            "roadHeightRelativeM": 0.0,
        }
        scores = fusion.agreement(body, boxes)
        candidates.append((sum(scores), car[1], x * sign, z, yaw * sign, scores[0], min(scores[1:])))
    return max(candidates, default=None)


def collect(root, key, native):
    src, frames = paired_tape(root, key, native)
    with src.open() if native else gzip.open(src) as stream:
        for r in map(json.loads, stream):
            fr = r["observationFrame" if native else "frame"]
            if fr not in frames or fr + 180 not in frames:
                continue
            sc = r["roadScene" if native else "scene"]
            obs = r["observation"]
            v = obs["vehicle"]["wheelSpeedMps"]
            scene = obs["surround"]
            p = sc["plans"][1]
            tracks = scene["tracks"]
            hit = p["conflict"]
            for corner in tracks:
                if set(corner.get("imageBoxes", {})) != {"front-wide"}:
                    continue
                for anchor in tracks:
                    values = fusion.features(corner, anchor)
                    if values is None:
                        continue
                    _vector, sign, boxes = values
                    ids = {a["id"] for a in sc["actors"]}
                    if not {anchor["id"], corner["id"]} <= ids:
                        continue
                    world, cars = frames[fr]
                    label = target(world, cars, sign, boxes)
                    active = (
                        not scene["cornerHazard"]
                        and "turnApexAheadM" not in p
                        and fusion.approve(anchor, v, obs["vision"]["frontGapM"])
                    )
                    selected = bool(hit and hit["actor"] == corner["id"])
                    risk = False
                    if selected and active:
                        sweeps = paths(sc, v)
                        if sweeps is None:
                            raise ValueError("Missing sweep")
                        for i, point in enumerate(sweeps[0], 1):
                            others = frames[fr + 12 * i][1]
                            if others and overlap(
                                np.tile(point, (len(others), 1)),
                                np.stack([transform(a, world) for a in others.values()]),
                                0.18,
                            ):
                                risk = True
                                break
                    x, z = anchor["body"]["center"]
                    yield {
                        "seed": key,
                        "frame": fr,
                        "values": values,
                        "anchor": [x * sign, z],
                        "label": label,
                        "active": active,
                        "blocked": selected,
                        "risk": risk,
                    }


def fit(rows):
    data = [
        r
        for r in rows
        if (y := r["label"]) and y[1] == "car" and y[5] > 0.2 and y[6] > 0.4 and abs(y[4]) < 25
    ]
    x = np.asarray([r["values"][0] for r in data])
    y = np.asarray([r["label"][2:5] for r in data])
    mean = x.mean(0)
    scale = np.maximum(0.01, x.std(0))
    a = (x - mean) / scale
    offset = y.mean(0)
    weights = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 8, a.T @ (y - offset))
    return {"mean": mean, "scale": scale, "offset": offset, "weights": weights}


def evaluate(rows, model):
    errors = []
    bad = []
    conflicts = []
    unsafe = []
    for r in rows:
        if not r["active"]:
            continue
        fit = fusion.predict(model, r["values"])
        if not fit:
            continue
        if r["blocked"]:
            conflicts.append(r["frame"])
            if r["risk"]:
                unsafe.append(r["frame"])
        if not r["label"]:
            bad.append(r["frame"])
            continue
        _, kind, x, z, angle, front, side = r["label"]
        sign = r["values"][1]
        cx, cz = fit["center"]
        error = math.hypot(sign * cx - x, cz - z)
        yaw = abs(fit["axisDeg"] * sign - angle)
        errors.append((math.dist(r["anchor"], [x, z]), error, yaw))
        if kind != "car" or error > 1 or yaw > 17 or front < 0.1 or side < 0.35:
            bad.append(r["frame"])
    return {
        "pairs": len(rows),
        "checked": len(errors),
        "errors": np.mean(errors, axis=0).tolist() if errors else None,
        "bad": bad,
        "blocked": conflicts,
        "unsafe": unsafe,
    }


def export(parent, out, model):
    dest = out / "checkpoint"
    dest.mkdir()
    for f in parent.glob("*.safetensors"):
        if f.name not in (through_interval.FILE, fusion.FILE):
            shutil.copy2(f, dest / f.name)
    save_file(model, str(dest / fusion.FILE), metadata=fusion.meta(parent / WEIGHTS))
    setting = through_interval.load(parent)
    if setting is not None:
        save_file(
            {"setting": np.array(setting)},
            str(dest / through_interval.FILE),
            metadata={"schema": through_interval.SCHEMA, "base": through_interval.identity(dest)},
        )
        if through_interval.load(dest) != setting:
            raise ValueError("Different decision cadence")
    loaded = fusion.load(dest / fusion.FILE, dest / WEIGHTS)
    for name, w in model.items():
        np.testing.assert_array_equal(w, loaded[name])


def train(root, parent, out):
    out.mkdir(parents=True, exist_ok=True)
    train = {seed: list(collect(root, seed, False)) for seed in TEACHERS[:4]}
    pool = [r for rows in train.values() for r in rows]
    model = fit(pool)
    folds = {k: evaluate(v, fit([r for r in pool if r["seed"] != k])) for k, v in train.items()}
    held = {k: evaluate(list(collect(root, k, False)), model) for k in TEACHERS[4:]}
    replay = {k: evaluate(list(collect(root, k, True)), model) for k in (11003, *SECTIONS, *DEPTH_SECTIONS)}
    sets = [*folds.values(), *held.values(), *replay.values()]
    passed = (
        all(s["checked"] and s["errors"][1] < s["errors"][0] for s in [*folds.values(), *held.values()])
        and all(not (s["unsafe"] or s["bad"]) for s in sets)
        and sum(bool(s["blocked"]) for s in replay.values()) >= 2
    )
    report = {
        "metric": ["previous center m", "fitted center m", "fitted yaw deg"],
        "folds": folds,
        "held": held,
        "replay": replay,
        "passed": passed,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    if passed:
        export(parent, out, model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
