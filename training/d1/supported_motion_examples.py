"""Measure when a legal D1 maneuver can reproduce a real three-second demonstration."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from camera_prehistory import CameraHistory, PAST_TICKS
from camera_plan_archive import reuse_complete
from control_preferences import force
from drivers.local_vision.recovery_control import maneuver_command
from drivers.local_vision.sequence_preference import eligible
from measured_action_sequences import merge
from teacher_queue_returns import sha


def measure(q, y):
    s, o, sc = q["state"], q["observation"], q["scene"]
    if not (
        s["temporal"]["trigger"]
        and eligible(tuple(s["feasiblePaths"]))
        and not s["road"].get("merging")
        and not q["changing"]
        and s["vehicle"]["gear"] == "D"
        and y["arc"]
        and y["command"].get("gear", "D") == "D"
        and y["command"].get("indicator", "off") == "off"
    ):
        return
    g = np.asarray(y["arc"])
    if g.shape != (15, 3) or not np.isfinite(g).all() or np.min(g[:, 2]) < -0.05:
        return
    now = o["vehicle"]
    v = now["wheelSpeedMps"]
    if v < 0:
        return
    drag = 0.92 + 0.0024 * v * v - 9.81 * np.sin(np.deg2rad(now["pitchDeg"]))

    def first(command):
        return max(0.0, v + 0.2 * (force(command, v) - drag))

    if abs(first(y["command"]) - g[0, 2]) > 0.23:
        return
    plans = {p["name"]: p for p in sc["plans"] if p["allowed"]}
    z = {}
    for n in s["feasiblePaths"]:
        p = plans[n]
        c = maneuver_command(
            n,
            p,
            now,
            o["vision"],
            o["routeEstimate"],
            sc,
            o["surround"]["cornerHazard"],
        )
        a = np.array([[0.0, 0.0, 0.0], *p["timed"]])
        t = np.arange(1, 16) * 0.2
        pred = np.stack([np.interp(t, a[:, 0], a[:, k]) for k in (1, 2)], axis=1)
        xy = np.linalg.norm(pred - g[:, :2], axis=1)
        # Divide by separate engineering tolerances in meters, m/s and steering units.
        # The least accurate time scale is significant even when the average is small.
        e = [
            abs(first(c) - g[0, 2]) / 0.30,
            abs(c["steer"] - y["command"]["steer"]) / 0.12,
            xy[:5].mean() / (0.5 + 0.10 * abs(g[4, 1])),
            xy.mean() / (0.75 + 0.085 * abs(g[-1, 1])),
            xy[-1] / (1.2 + 0.12 * abs(g[-1, 1])),
        ]
        z[n] = round(float(max(e)), 4)
    best = min(z.values())
    return dict(
        errors=z,
        supported=best <= 1.0,
        futureTravelM=round(float(g[-1, 1]), 4),
        fromRest=v < 0.45,
        nextSpeedMps=round(float(g[-1, 2]), 4),
    )


def build(root, original, out, seed):
    if not reuse_complete(original, root, seed, None, True):
        raise ValueError(
            "A complete, independently replayed instructor and camera archive are required"
        )
    d = root / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    chosen = {}
    history = CameraHistory()
    counts = Counter()
    with (
        gzip.open(d / "camera-choices.jsonl.gz", "rt") as obs,
        gzip.open(d / "teacher-motion.jsonl.gz", "rt") as lab,
    ):
        for l, b in zip(obs, lab, strict=True):
            q, y = json.loads(l), json.loads(b)
            counts["photos"] += 1
            past = history.add(q["frame"])
            if past < PAST_TICKS:
                counts["warmupPhotos"] += 1
                continue
            t = measure(q, y)
            if t is None:
                continue
            counts["eligible"] += 1
            counts["supported"] += int(t["supported"])
            fr = q["frame"]
            # Each 20 s interval contributes at most one matched and one unmatched
            # observation. Hash selection is independent of maneuver and error size.
            category = (fr // 1200, t["supported"])
            sample = hashlib.sha256(f"{seed}/{fr}".encode()).hexdigest()
            if category in chosen and chosen[category][0] <= sample:
                continue
            chosen[category] = (
                sample,
                dict(
                    input=dict(
                        seed=seed,
                        section=fr // 5400,
                        frame=fr,
                        state=q["state"],
                        query=q["query"],
                        menu=list(q["state"]["feasiblePaths"]),
                        pixels=q["pixels"],
                        image=str(Path(str(seed)) / q["image"]),
                    ),
                    target=dict(**t, pastCameraTicks=past),
                ),
            )
    fout = out / f"{seed}.jsonl"
    with fout.open("w") as f:
        for _, r in sorted(chosen.values(), key=lambda a: a[1]["input"]["frame"]):
            i = r["input"]
            with Image.open(root / i["image"]) as im:
                if (
                    im.size != (864, 360)
                    or hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    != i["pixels"]
                ):
                    raise ValueError("Different D1 camera")
            print(json.dumps(r, allow_nan=False), file=f)
    record = dict(
        seed=seed,
        partial=False,
        minimumPastTicks=PAST_TICKS,
        windows=len(chosen),
        counts=dict(counts),
        output=sha(fout),
        source=sha(d / "complete.json"),
        stratifiedSupported=sum(int(k[1]) for k in chosen),
    )
    (out / f"{seed}-receipt.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for a in ("root", "original", "out"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    if a.seed is None:
        merge(a.out)
    else:
        build(**vars(a))
