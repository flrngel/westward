"""Fit acceleration toward D1's short approach target before a planned braking interval."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from fit_queue_tracking import export
from measure_corridor import TEACHERS, camera_source
from scipy.optimize import minimize, minimize_scalar

from drivers.local_vision import reserve_response as response
from drivers.local_vision import trailing_response
from drivers.local_vision.trajectory_planner import DRIVE_ACCEL, pedal_acceleration


def collect(root, seed, trailing=False, continuous=False, *, smooth=False):
    if seed not in TEACHERS or seed == 61583:
        raise ValueError("Expected an independent instructor")
    src, labels = camera_source(root, seed, False)
    receipt = json.loads((src.parent / "complete.json").read_text())
    check = json.loads((labels / f"{seed}.json").read_text())
    if check["seed"] != seed or not check["complete"] or receipt["source"] != check["source"]:
        raise ValueError("Unverified instructor")
    with gzip.open(src, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != receipt["cameraArchive"]["sha256"]:
            raise ValueError("Changed cameras")
    with gzip.open(src.parent / "teacher-motion.jsonl.gz") as f:
        tape = {q["frame"]: q for q in map(json.loads, f)}
    with gzip.open(src) as f:
        for row in map(json.loads, f):
            s = row["scene"]
            v = row["observation"]["vehicle"]["wheelSpeedMps"]
            name = "proceed" if trailing else "slow_for_traffic"
            p = next((q for q in s["plans"] if q["name"] == name and q["allowed"]), None)
            if not p:
                continue
            line = p.get("stopBeforeM", s["stopPositionM"])
            if trailing:
                occupied = (
                    p.get("targetLaneSide")
                    or p.get("turnApexAheadM")
                    or s["rule"]
                    or s["occludedSides"]
                    or s["crosswalk"]
                    or s.get("inboundReserve")
                    or row["observation"]["surround"]["cornerHazard"]
                )
                if not trailing_response.eligible(row["observation"], p["targetMps"], line, occupied, smooth=smooth):
                    continue
            elif not response.eligible(
                p.get("brakeReserveAfterS"), v, p["targetMps"], line, continuous=continuous
            ):
                continue
            fr = row["frame"]
            tr = tape[fr]
            if row["seed"] != seed or row["pixels"] != tr["pixels"]:
                raise ValueError("Unpaired instructor exposure")
            if len(tr["arc"]) < 3:
                continue
            # Only supervise positive acceleration. A demand to brake must
            # come from another maneuver or an independent safety constraint.
            a = min((tr["arc"][j][2] - v) / dt for j, dt in ((0, 0.2), (2, 0.6)))
            yield {
                "seed": seed,
                "frame": fr,
                "speed": v,
                "measured": row["observation"]["vehicle"]["longitudinalAccelMps2"],
                "target": p["targetMps"],
                "desired": max(0.0, min(DRIVE_ACCEL, a)),
            }


def fit(rows, inertial=False, continuous=False):
    # Balance traffic seeds and shrink toward the original gain. Near saturation
    # the actual pedal clips, so fit the clipped forward response directly.
    groups = [[r for r in rows if r["seed"] == k] for k in sorted({r["seed"] for r in rows})]
    if len(groups) < 2:
        raise ValueError("Need independent traffic groups")

    if continuous:
        error = np.array([r["target"] - r["speed"] for r in rows])
        desired = np.array([r["desired"] for r in rows])
        imu = np.array([r["measured"] for r in rows]) / DRIVE_ACCEL
        seeds, ids, counts = np.unique([r["seed"] for r in rows], return_inverse=True, return_counts=True)
        weights = 1 / (len(seeds) * counts[ids])

        def clipped_loss(params):
            gain, slope = params
            acceleration = np.minimum(DRIVE_ACCEL, error * np.clip(gain + slope * imu, 0.8, 2.4))
            return (
                np.dot(weights, (acceleration - desired) ** 2) + 0.25 * (gain - 2.4) ** 2 + 0.5 * slope**2
            )

        result = minimize(
            clipped_loss,
            (1.0, 0.45),
            bounds=((0.8, 2.4), (0.0, 1.6)),
            method="Powell",
            options={"xtol": 1e-8},
        )
        if not result.success or not np.isfinite(result.fun):
            raise ValueError("Unable to fit clipped approach response")
        return (*map(float, result.x), response.SATURATION_ERROR)

    if inertial:
        # Regularize the fitted pedal gain toward the unmodified through
        # response and the effect of the current acceleration toward zero.
        delta = np.array([r["target"] - r["speed"] for r in rows])
        design = delta[:, None] * np.array([[1.0, r["measured"] / 3.55] for r in rows])
        y = np.array([r["desired"] for r in rows])
        penalty = np.diag([0.25, 0.5]) * len(rows)
        weights = np.linalg.solve(design.T @ design + penalty, design.T @ y + penalty @ [2.4, 0.0])
        return tuple(map(float, weights))

    def loss(g):
        return (
            sum(
                np.mean(
                    [
                        (pedal_acceleration(r["speed"], r["target"], reserve_gain=g) - r["desired"]) ** 2
                        for r in group
                    ]
                )
                for group in groups
            )
            / len(groups)
            + 0.25 * (g - 2.4) ** 2
        )

    z = minimize_scalar(loss, bounds=(0.8, 2.4), method="bounded")
    if not z.success or not np.isfinite(z.fun):
        raise ValueError("Unable to fit approach response")
    return float(z.x)


def grade(rows, gain):
    before = []
    after = []
    for r in rows:
        old = pedal_acceleration(r["speed"], r["target"])
        new = pedal_acceleration(
            r["speed"], r["target"], reserve_gain=response.response_gain(gain, r["measured"])
        )
        if not 0 <= new <= old:
            raise ValueError("Positive approach envelope violated")
        before.append(abs(old - r["desired"]))
        after.append(abs(new - r["desired"]))
    if not rows:
        raise ValueError("No instructor support")
    return {"gain": gain, "n": len(rows), "before": float(np.mean(before)), "after": float(np.mean(after))}


def train(root, parent, out, inertial=False, trailing=False, continuous=False):
    if continuous and (trailing or not inertial):
        raise ValueError("Continuous fit requires an inertial braking reserve")
    out.mkdir(exist_ok=True, parents=True)
    groups = {seed: list(collect(root, seed, trailing, continuous)) for seed in TEACHERS}
    (out / "rows.json").write_text(json.dumps(groups))
    train = [r for k in TEACHERS[:4] for r in groups[k]]
    cv = {
        s: grade(groups[s], fit([r for r in train if r["seed"] != s], inertial, continuous))
        for s in TEACHERS[:4]
    }
    gain = fit(train, inertial, continuous)
    held = {s: grade(groups[s], gain) for s in TEACHERS[4:]}
    ok = all(q["after"] < q["before"] for q in [*cv.values(), *held.values()])
    if inertial:
        for seed, scores in {**cv, **held}.items():
            original = fit([r for r in train if r["seed"] != seed])
            scores["constant"] = grade(groups[seed], original)["after"]
            ok = ok and scores["after"] < scores["constant"]
    if ok:
        export(parent, out, gain, module=trailing_response if trailing else response, key="gain")
    report = {"gain": gain, "cv": cv, "held": held, "passed": ok}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--inertial", action="store_true")
    p.add_argument("--trailing", action="store_true")
    p.add_argument("--continuous", action="store_true")
    train(**vars(p.parse_args()))
