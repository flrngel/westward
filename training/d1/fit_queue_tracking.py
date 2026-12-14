"""Fit D1's low-speed pedal response on independently recorded camera and wheel sequences."""

import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from measure_corridor import SECTIONS, TEACHERS, camera_source
from safetensors.numpy import save_file

from drivers.local_vision import queue_tracking, through_interval
from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.queue_tracking import room
from drivers.local_vision.trajectory_planner import pedal_acceleration


def collect(root, seed, native, *, opening=False, approach=False):
    if seed not in (set(SECTIONS) | {11003} if native else TEACHERS):
        raise ValueError("Unregistered demonstration")
    src, _ = camera_source(root, seed, native)
    folder = root / ("round415" if seed in SECTIONS else "round414") / "labels"
    name = ("native-" if native else "instructor-") + str(seed)
    manifest = json.loads((folder / (name + ".json")).read_text())
    if native:
        with src.open("rb") as f:
            source = hashlib.file_digest(f, "sha256").hexdigest()
    else:
        receipt = json.loads((src.parent / "complete.json").read_text())
        source = receipt["source"]
        with gzip.open(src, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != receipt["cameraArchive"]["sha256"]:
                raise ValueError("Changed camera input")
        with gzip.open(src.parent / "teacher-motion.jsonl.gz") as f:
            tape = {q["frame"]: q for q in map(json.loads, f)}
    if source != manifest["source"] or manifest["seed"] != seed or seed == 61583:
        raise ValueError("Invalid physical labels")
    with gzip.open(folder / (name + ".jsonl.gz")) as f:
        truth = {q["frame"]: q for q in map(json.loads, f)}
    with src.open() if native else gzip.open(src) as f:
        for row in map(json.loads, f):
            if native and row["decisionInterval"]["maneuver"] != (
                "approach_stop" if approach else "proceed"
            ):
                continue
            frame = row["observationFrame" if native else "frame"]
            s = row["roadScene" if native else "scene"]
            packet = row["observation"]
            plan = s["plans"][1]
            x = room(packet, s, plan, opening=opening, approach=approach)
            if not x:
                continue
            if frame not in truth:
                raise ValueError(f"No physical label for proposed change {name} frame {frame}")
            q = truth[frame]
            v = packet["vehicle"]["wheelSpeedMps"]
            if q["speed"] != v or q["raw"] != packet["vision"]["frontGapM"]:
                raise ValueError("Mismatched physical exposure")
            d = q["meters"]
            lead = max(
                0.0, min((z - d) / dt for z, dt in zip(q["future"], (0.2, 0.4, 0.6, 1.0), strict=True))
            )
            reserve = following_speed_after_step(v, d, lead, 0.2)
            old = pedal_acceleration(v, plan["targetMps"])
            y = None
            if not native:
                tr = tape[frame]
                if row["pixels"] != tr["pixels"] or len(tr["arc"]) < 3:
                    raise ValueError("Unpaired instructor")
                # Fit the smaller of the first interval and sustained demand.
                y = min((tr["arc"][k][2] - v) / t for k, t in ((0, 0.2), (2, 0.6))) - old
            yield {
                "seed": seed,
                "frame": frame,
                "headroom": x,
                "residual": y,
                "margin": reserve - v - old * 0.2,
            }


def fit(rows, *, balance=False):
    # One bounded coefficient, shrunk toward the original pedal law.
    if not rows or any(r["residual"] is None for r in rows):
        raise ValueError("Only demonstrated responses may be fitted")
    x = np.array([r["headroom"] for r in rows])
    y = np.array([r["residual"] for r in rows])
    if balance:
        # Several adjacent exposures of the same restart carry correlated
        # wheel errors. Give each independent drive one vote in the fit.
        seeds = np.asarray([r["seed"] for r in rows])
        weights = np.asarray([1 / np.count_nonzero(seeds == k) for k in seeds])
        x, y = x * np.sqrt(weights), y * np.sqrt(weights)
    return float(np.clip((x @ y) / (0.5 + x @ x), 0.0, 1.0))


def grade(rows, gain):
    effects = [gain * r["headroom"] for r in rows]
    changes = [
        abs(r["residual"]) - abs(r["residual"] - e)
        for r, e in zip(rows, effects, strict=True)
        if r["residual"] is not None
    ]
    return {
        "n": len(rows),
        "signedAccelerationErrorReduction": sum(changes) if changes else None,
        "smallerError": sum(v > 0 for v in changes),
        "shortfalls": sum(r["margin"] < 0.2 * e - 1e-7 for r, e in zip(rows, effects, strict=True)),
    }


def export(parent, out, gain, *, module=queue_tracking, key="sustain"):
    dest = out / "checkpoint"
    dest.mkdir()
    for src in parent.glob("*.safetensors"):
        if src.name not in (through_interval.FILE, module.FILE):
            shutil.copy2(src, dest / src.name)
    save_file({key: np.atleast_1d(gain)}, str(dest / module.FILE), metadata=module.meta(parent / WEIGHTS))
    setting = through_interval.load(parent)
    if setting is not None:
        save_file(
            {"setting": np.asarray(setting)},
            str(dest / through_interval.FILE),
            metadata={"schema": through_interval.SCHEMA, "base": through_interval.identity(dest)},
        )
        if through_interval.load(dest) != setting:
            raise ValueError("Changed cadence")
    if module.load(dest / module.FILE, dest / WEIGHTS) != gain:
        raise ValueError("Gain changed on reload")


def train(root, parent, out, *, opening=False, approach=False):
    out.mkdir(parents=True, exist_ok=True)
    if approach:
        opening = True
        parent_setting = queue_tracking.load(parent / queue_tracking.FILE, parent / WEIGHTS)
        if not isinstance(parent_setting, tuple) or len(parent_setting) != 2:
            raise ValueError("Fit an opening queue model before the stop-line extension")
    teachers = {s: list(collect(root, s, False, opening=opening, approach=approach)) for s in TEACHERS}
    native = {
        s: list(collect(root, s, True, opening=opening, approach=approach)) for s in (11003, *SECTIONS)
    }
    (out / "rows.json").write_text(json.dumps({"teachers": teachers, "native": native}, indent=2))
    train = [r for s in TEACHERS[:4] for r in teachers[s]]
    cv = {
        s: grade(teachers[s], fit([r for r in train if r["seed"] != s], balance=approach))
        for s in TEACHERS[:4]
        if teachers[s]
    }
    gain = fit(train, balance=approach)
    held = {s: grade(teachers[s], gain) for s in TEACHERS[4:]}
    checks = {s: grade(rows, gain) for s, rows in native.items()}
    if approach:
        # One reserved seed has no opening queue at an unconfirmed signal.
        # Retain the empty result in the receipt and require actual examples
        # from at least one separate drive.
        assessed = [q for q in held.values() if q["n"]]
    else:
        assessed = list(held.values())
    ok = (
        bool(assessed)
        and gain > 0
        and len(cv) >= 3
        and all(
            q["n"] and q["signedAccelerationErrorReduction"] > 0 and not q["shortfalls"]
            for q in [*cv.values(), *assessed]
        )
        and sum(x["n"] for x in checks.values()) >= 20
        and all(not x["shortfalls"] for x in checks.values())
    )
    if ok:
        export(parent, out, (*parent_setting, gain) if approach else (gain, 4.0) if opening else gain)
    report = {
        "opening": opening,
        "approach": approach,
        "gain": gain,
        "train": len(train),
        "cv": cv,
        "held": held,
        "native": checks,
        "passed": ok,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--opening", action="store_true")
    p.add_argument("--approach", action="store_true")
    train(**vars(p.parse_args()))
