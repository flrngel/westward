"""Derive new short-trajectory targets from immutable real camera packets and later wheel motion."""

import argparse, copy, gzip, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from control_preferences import force
from demonstration_seeds import SEEDS
from drivers.local_vision.learned_preview import FILE, PreviewForest, checked, describe
from drivers.local_vision.road_scene import CODES
from drivers.local_vision.recovery_control import maneuver_command
from teacher_queue_returns import sha


def score(root, checkpoint, out, seed, first):
    if seed not in SEEDS:
        raise ValueError("Held-out score seed cannot enter training")
    src = root / str(seed)
    dest = out / str(seed)
    dest.mkdir(parents=True, exist_ok=True)
    if first is None:
        card = json.loads((src / "complete.json").read_text())
        if not card["cameraArchive"] or card["model"] is not None:
            raise ValueError("Require unchanged teacher histories")
    table = np.zeros(256, "u1")
    table[[ord(c) for c in CODES]] = np.arange(len(CODES))
    model = PreviewForest(checkpoint / FILE)
    stats = Counter()
    digest = hashlib.sha256()
    with (
        gzip.open(src / "camera-choices.jsonl.gz", "rt") as obs,
        gzip.open(src / "teacher-motion.jsonl.gz", "rt") as labels,
        (dest / "choices.jsonl").open("w") as log,
    ):
        while first is None or stats["photos"] < first:
            line = obs.readline()
            truth = labels.readline()
            if not line and not truth:
                break
            q = json.loads(line)
            y = json.loads(truth)
            digest.update(line.encode())
            f = q["frame"]
            if q["seed"] != seed or f != y["frame"] or q["pixels"] != y["pixels"]:
                raise ValueError("Unmatched camera/wheels")
            stats["photos"] += 1
            sc = q["scene"]
            state = q["state"]
            o = q["observation"]
            grid = table[np.frombuffer("".join(q["surface"]).encode(), "u1")].reshape(
                len(q["surface"]), -1
            )
            fitted = checked(model, state, sc, o, grid, q["changing"])
            if fitted is None or not y["arc"]:
                continue
            stats["offered"] += 1
            with Image.open(src / q["image"]) as im:
                if (
                    hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                    != q["pixels"]
                ):
                    raise ValueError("Different camera image")
            img = dest / q["image"]
            if not img.exists():
                img.symlink_to((src / q["image"]).resolve())
            before = list(state["feasiblePaths"])
            query = q["query"]
            describe(state, query, fitted)
            # This is a counterfactual menu at an exact real exposure. The additional
            # action is available for consideration; no outcome is claimed for D1.
            if not state["temporal"]["trigger"]:
                state["temporal"]["trigger"] = "paths changed"
            ts = np.arange(1, 16) * 0.2
            ground = np.asarray(y["arc"])
            v = o["vehicle"]
            measured = {}
            for z in [*sc["plans"], fitted]:
                n = z["name"]
                if not z["allowed"] or n not in state["feasiblePaths"]:
                    continue
                c = maneuver_command(
                    n,
                    z,
                    v,
                    o["vision"],
                    o["routeEstimate"],
                    sc,
                    o["surround"]["cornerHazard"],
                )
                pr = np.array([[0.0, 0.0, 0.0], *z["timed"]])
                track = np.stack(
                    [np.interp(ts, pr[:, 0], pr[:, j]) for j in (1, 2)], axis=1
                )
                err = np.linalg.norm(track - ground[:, :2], axis=1)
                measured[n] = dict(
                    ade3=err.mean(),
                    ade1=err[:5].mean(),
                    end=err[-1],
                    forwardM=track[-1, 1],
                    force=abs(
                        force(c, v["wheelSpeedMps"])
                        - force(y["command"], v["wheelSpeedMps"])
                    ),
                    steer=abs(c["steer"] - y["command"]["steer"]),
                )
            stats["intermediate"] += int(bool(fitted.get("intermediatePace")))
            stats["closer than every original"] += int(
                measured["track_lane"]["ade3"] + 0.12
                < min(measured[k]["ade3"] for k in before)
            )
            stats["model exposures"] += 1
            row = dict(
                input=dict(
                    seed=seed,
                    section=f // 5400,
                    frame=f,
                    state=state,
                    query=query,
                    menu=list(state["feasiblePaths"]),
                    pixels=q["pixels"],
                    image=str(img.relative_to(out)),
                ),
                measured=measured,
                teacherProgressM=float(ground[-1, 1]),
                counterfactualMenu=True,
            )
            print(json.dumps(row), file=log)
    if first is None and (
        stats["photos"] != card["cameraArchive"]["count"]
        or digest.hexdigest() != card["cameraArchive"]["sha256"]
    ):
        raise ValueError("Incomplete sensor stream")
    report = dict(
        stats=dict(stats),
        source=digest.hexdigest(),
        model=sha(checkpoint / FILE),
        partial=first is not None,
    )
    (dest / ("pilot.json" if first is not None else "complete.json")).write_text(
        json.dumps(report, indent=2)
    )
    print(report)


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "checkpoint", "out"):
        pa.add_argument(k, type=Path)
    pa.add_argument("--seed", type=int, required=True)
    pa.add_argument("--first", type=int)
    score(**vars(pa.parse_args()))
