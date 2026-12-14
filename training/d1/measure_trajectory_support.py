"""Training-only upper bound from measured future motion under the unmodified camera safety checks."""

import argparse, gzip, json
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
from camera_prehistory import CameraHistory, PAST_TICKS
from demonstration_seeds import splits
from drivers.local_vision import learned_preview as lp
from drivers.local_vision.recovery_control import maneuver_command
from drivers.local_vision.road_scene import CODES
from control_preferences import force
from teacher_queue_returns import sha


def demonstration_path(z, nominal):
    # Copy the measured shape only up to its known distance. Beyond it,
    # retain the local path slope. The normal surface and actor checks still run.
    zs = np.r_[0.0, z[:, 1]]
    if np.min(np.diff(zs)) <= 0.006 or zs[-1] < 3.0:
        return nominal
    xs = np.r_[0.0, z[:, 0]]
    orig = np.array(nominal)
    x0 = float(np.interp(zs[-1], orig[:, 1], orig[:, 0]))
    end = float(orig[-1, 1])
    pos = np.arange(0, end, 0.45).tolist() + [end]
    return [
        [
            float(
                np.interp(p, zs, xs)
                if p <= zs[-1]
                else xs[-1] + np.interp(p, orig[:, 1], orig[:, 0]) - x0
            ),
            p,
        ]
        for p in pos
    ]


def calc(p, sc, o, y, g):
    c = maneuver_command(
        p["name"],
        p,
        o["vehicle"],
        o["vision"],
        o["routeEstimate"],
        sc,
        o["surround"]["cornerHazard"],
    )
    v = o["vehicle"]["wheelSpeedMps"]
    e = abs(force(c, v) - force(y["command"], v))
    steer = abs(c["steer"] - y["command"]["steer"])
    a = np.array([[0.0, 0.0, 0.0], *p["timed"]])
    t = np.arange(1, 6) * 0.2
    pred = np.stack([np.interp(t, a[:, 0], a[:, k]) for k in (1, 2)], axis=1)
    ade = np.linalg.norm(pred - g[:5, :2], axis=1).mean()
    return float(e), float(steer), float(ade)


def run(root, ck, out, seed, limit):
    if seed not in splits(True)["train"]:
        raise ValueError("Training-only physical diagnostic")
    d = root / str(seed)
    card = json.loads((d / "complete.json").read_text())
    m = lp.PreviewForest(ck / lp.FILE)
    conv = np.zeros(256, "u1")
    for i, c in enumerate(CODES):
        conv[ord(c)] = i
    hist = CameraHistory()
    c = Counter()
    found = []
    with (
        gzip.open(d / "camera-choices.jsonl.gz", "rt") as fr,
        gzip.open(d / "teacher-motion.jsonl.gz", "rt") as fy,
    ):
        for l, b in zip(fr, fy, strict=True):
            q, y = json.loads(l), json.loads(b)
            if q["frame"] != y["frame"] or q["pixels"] != y["pixels"]:
                raise ValueError("Unpaired camera and label")
            c["photos"] += 1
            if limit and c["photos"] > limit:
                break
            if hist.add(q["frame"]) < PAST_TICKS or not y["arc"]:
                continue
            s, o, sc = q["state"], q["observation"], q["scene"]
            if (
                q["changing"]
                or not s["temporal"]["trigger"]
                or not (0.5 < o["vehicle"]["wheelSpeedMps"] < 17)
                or y["command"].get("indicator", "off") != "off"
            ):
                continue
            g = np.array(y["arc"])
            if np.min(np.diff(g[:, 1])) < -0.02:
                continue
            opts = [p for p in sc["plans"] if p["allowed"]]
            if (
                not opts
                or not s["feasiblePaths"]
                or any(
                    n
                    not in (
                        "proceed",
                        "creep",
                        "yield",
                        "approach_stop",
                        "approach_crosswalk",
                        "approach_junction",
                        "follow",
                        "slow_for_traffic",
                    )
                    for n in s["feasiblePaths"]
                )
            ):
                continue
            dist = max(p["timed"][-1][2] for p in opts)
            if g[-1, 1] < max(dist + 2, 1.15 * dist):
                continue
            c["extra actual travel"] += 1
            costs = [calc(p, sc, o, y, g) for p in opts]
            best = np.min(costs, axis=0)
            table = conv[
                np.frombuffer("".join(q["surface"]).encode(), dtype="u1")
            ].reshape(len(q["surface"]), -1)
            goals = g[[2, 7, 14], 2] - o["vehicle"]["wheelSpeedMps"]
            args = (m, s, sc, o, table, False)
            p0 = lp.checked(*args)
            # These two patches are scoped to this isolated offline process. No deployment imports this file.
            with patch.object(m, "predict", return_value=np.r_[goals, 0.0]):
                p1 = lp.checked(*args)
                with patch.object(
                    lp,
                    "steer_preview",
                    side_effect=lambda path, _: demonstration_path(g, path),
                ):
                    p2 = lp.checked(*args)
            matches = []
            for mode, p in zip(
                ("fitted", "actual speeds", "actual speeds and shape"), (p0, p1, p2)
            ):
                if p is None:
                    matches.append(False)
                    continue
                c[mode + " offered"] += 1
                delta = calc(p, sc, o, y, g)
                improved = (
                    delta[0] + 0.5 < best[0]
                    and delta[1] <= 0.12
                    and delta[2] <= best[2] + 0.1
                )
                c[mode + " improves first command"] += int(improved)
                matches.append(improved)
            if matches[2] and not matches[0]:
                found.append(
                    dict(
                        frame=q["frame"],
                        pixels=q["pixels"],
                        rangeM=o["vision"]["frontGapM"],
                        clock=q["frame"] / 60,
                    )
                )
    r = dict(
        seed=seed,
        counts=dict(c),
        newlyReachable=found,
        source=card["source"],
        model=sha(ck / lp.FILE),
        diagnosticOnly=True,
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / f"{seed}.json").write_text(json.dumps(r, indent=2))
    print(seed, dict(c), len(found))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "ck", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--limit", type=int)
    run(**vars(ap.parse_args()))
