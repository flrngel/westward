"""Match a persistent maneuver to repeated real controls along an independent expert trajectory."""

from camera_prehistory import CameraHistory, PAST_TICKS
from verified_teacher_plan import header
import argparse
import gzip
import hashlib
import json
from collections import Counter, deque
from pathlib import Path
import numpy as np
from PIL import Image
from control_preferences import force
from demonstration_seeds import SEEDS, splits
from drivers.local_vision.action_values import NAMES
from drivers.local_vision.recovery_control import maneuver_command
from teacher_queue_returns import sha


def exposure(q, y):
    fr = q["frame"]
    if fr != y["frame"] or q["pixels"] != y["pixels"]:
        raise ValueError("Mismatched camera and teacher exposure")
    s, sc, o = q["state"], q["scene"], q["observation"]
    menu = tuple(s["feasiblePaths"])
    v = o["vehicle"]["wheelSpeedMps"]
    true = y["command"]
    if not (
        len(menu) >= 2
        and set(menu) <= set(NAMES)
        and v >= 0
        and o["vehicle"]["gear"] == "D"
        and true.get("gear", "D") == "D"
        and true.get("indicator", "off") == "off"
        and not q["changing"]
        and not s["road"].get("merging")
        and y["arc"]
        and len(y["arc"]) == 15
    ):
        return
    efforts = {}
    for p in sc["plans"]:
        n = p["name"]
        if n not in menu or not p["allowed"]:
            continue
        cmd = maneuver_command(
            n,
            p,
            o["vehicle"],
            o["vision"],
            o["routeEstimate"],
            sc,
            o["surround"]["cornerHazard"],
        )
        # Compare only actions following the physical teacher's steering corridor.
        if (
            cmd.get("indicator", "off") != "off"
            or abs(cmd["steer"] - true["steer"]) > 0.105
        ):
            continue
        demand = force(cmd, v)
        teacher_demand = force(true, v)
        # At a stop multiple pedal pressures maintain the same zero motion.
        drag = (
            0.92 + 0.0024 * v * v - 9.81 * np.sin(np.deg2rad(o["vehicle"]["pitchDeg"]))
        )
        realised = y["arc"][0][2]
        measured = max(0.0, v + 0.2 * (teacher_demand - drag))
        if abs(realised - measured) > 0.23:
            return
        err = abs(max(0.0, v + 0.2 * (demand - drag)) - realised) * 5
        efforts[n] = (float(err), float(demand - teacher_demand))
    if len(efforts) >= 2:
        return (q, y, efforts)


def sequence(rows):
    first, y, _ = rows[0]
    menu = tuple(first["state"]["feasiblePaths"])
    shared = [n for n in menu if all(n in e for _, _, e in rows)]
    if len(shared) < 2:
        return
    # These are teacher-forced constituent predictions. No hypothetical route
    # return is attributed to them; an actual native rollout decides promotion.
    costs = {n: np.array([e[n][0] for _, _, e in rows]) for n in shared}
    paired = []
    for a in shared:
        for b in shared:
            if a == b:
                continue
            da = costs[b] - costs[a]
            if (
                da[0] >= 0.18
                and da.mean() >= 0.55
                and np.min(da) >= -0.16
                and sum(da > 0.25) >= len(rows) * 0.65
            ):
                paired.append([a, b, round(float(da.mean()), 4)])
    if not paired:
        return
    return dict(
        pairs=paired,
        ticks=len(rows),
        rmse={n: round(float(np.sqrt(np.mean(z * z))), 4) for n, z in costs.items()},
        futureTravelM=round(sum(float(y["arc"][0][1]) for _, y, _ in rows), 4),
        fromRest=first["state"]["vehicle"]["wheelSpeedMps"] < 0.45,
        nextSpeedMps=float(rows[-1][1]["arc"][0][2]),
    )


def build(root, original, out, seed, first=None):
    if seed not in SEEDS or seed == 61583:
        raise ValueError("Evaluation traffic excluded")
    d = root / str(seed)
    if first is None:
        card = json.loads((d / "complete.json").read_text())
        tape = original / f"{seed}-source.jsonl"
        trip = json.loads((original / f"{seed}-browser-receipt.json").read_text())
        ref = header(original, seed)
        if not (
            card["cameraArchive"]
            and card["model"] is None
            and trip["reachedGoal"]
            and not trip["incident"]
            and card["source"]
            == trip["sourceTapeSHA256"]
            == sha(tape)
            == ref["sourceTapeSHA256"]
            and card["schedule"] == ref["coverage"]["tickMaskSHA256"]
        ):
            raise ValueError("Require verified clean trip and exact sampling")
    out.mkdir(parents=True, exist_ok=True)
    hist = deque(maxlen=7)
    dig = hashlib.sha256()
    stats = Counter()
    saved = -100000
    previous = -12
    history = CameraHistory()
    with (
        gzip.open(d / "camera-choices.jsonl.gz", "rt") as fi,
        gzip.open(d / "teacher-motion.jsonl.gz", "rt") as fy,
        (out / f"{seed}.jsonl").open("w") as log,
    ):
        while first is None or stats["photos"] < first:
            l = fi.readline()
            t = fy.readline()
            if not l and not t:
                break
            dig.update(l.encode())
            q, y = json.loads(l), json.loads(t)
            fr = q["frame"]
            if q["seed"] != seed or fr <= previous:
                raise ValueError("Invalid exposure order")
            if fr != previous + 12:
                hist.clear()
            previous = fr
            stats["photos"] += 1
            past = history.add(fr)
            if past < PAST_TICKS:
                stats["warmupPhotos"] += 1
                continue
            item = exposure(q, y)
            if not item:
                hist.clear()
                continue
            hist.append(item)
            # A deployed decision sees only the FIRST camera and its past memory.
            # The remaining six measures are used exclusively to build supervision.
            if len(hist) != 7 or hist[0][0]["frame"] - saved < 72:
                continue
            start = hist[0][0]
            if not start["state"]["temporal"]["trigger"]:
                continue
            target = sequence(hist)
            if not target:
                continue
            target["pastCameraTicks"] = past - len(hist) + 1
            camera = d / start["image"]
            with Image.open(camera) as im:
                if (
                    im.size != (864, 360)
                    or hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    != start["pixels"]
                ):
                    raise ValueError("Changed model view")
            saved = start["frame"]
            stats["windows"] += 1
            for a, b, _ in target["pairs"]:
                stats[a + " > " + b] += 1
            record = dict(
                input=dict(
                    seed=seed,
                    section=saved // 5400,
                    frame=saved,
                    state=start["state"],
                    query=start["query"],
                    menu=list(start["state"]["feasiblePaths"]),
                    pixels=start["pixels"],
                    image=str(camera.relative_to(root)),
                ),
                target=target,
            )
            print(json.dumps(record), file=log)
    if first is None and (
        stats["photos"] != card["cameraArchive"]["count"]
        or dig.hexdigest() != card["cameraArchive"]["sha256"]
    ):
        raise ValueError("Incomplete sensor archive")
    r = dict(
        seed=seed,
        photos=stats["photos"],
        windows=stats["windows"],
        partial=first is not None,
        minimumPastTicks=PAST_TICKS,
        counts=dict(stats),
        source=dig.hexdigest(),
        output=sha(out / f"{seed}.jsonl"),
    )
    (out / f"{seed}-receipt.json").write_text(json.dumps(r, indent=2))
    print(seed, r["photos"], r["windows"], dict(stats.most_common(8)), flush=True)


def merge(out):
    for k, seeds in splits(True).items():
        with (out / f"{k}.jsonl").open("w") as f:
            for seed in seeds:
                card = json.loads((out / f"{seed}-receipt.json").read_text())
                p = out / f"{seed}.jsonl"
                if (
                    card.get("minimumPastTicks") != PAST_TICKS
                    or card["partial"]
                    or card["output"] != sha(p)
                    or card["windows"] <= 0
                ):
                    raise ValueError("Partial fitting input")
                with p.open() as src:
                    for l in src:
                        f.write(l)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "original", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--first", type=int)
    a = p.parse_args()
    if a.seed is None:
        merge(a.out)
    else:
        build(**vars(a))
