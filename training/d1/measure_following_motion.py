"""Label camera motion with the lowest observed forward lead velocity over 0.6, 1.2 and 2.4 seconds."""

import argparse, json, math
from collections import deque
from pathlib import Path
import numpy as np
from decision_dataset import rows
from lead_camera_motion import ForwardHistory

SEEDS = (8421, 17389, 29443)


def lower_velocity(seq, joint=False):
    def result(v, ok, bumper):
        return (v, ok, max(0.0, bumper)) if joint else (v, ok)

    d, v, gap = seq[0]["truth"], seq[0]["bus"], seq[0]["x"][2]
    relevant = []
    for a in d["actors"]:
        x, z = a["center"]
        ang = math.radians(a["axisDeg"])
        sn, cs = abs(math.sin(ang)), abs(math.cos(ang))
        w = (a["widthM"] * cs + a["lengthM"] * sn) * 0.5
        l = (a["lengthM"] * cs + a["widthM"] * sn) * 0.5
        if z + l > 0 and abs(x) <= 1.18 + w:
            relevant.append((z - l - 2.33, a))
    if not relevant:
        return result(0.0, False, 0.0)
    nearest, a = min(relevant, key=lambda p: p[0])
    ang = math.radians(a["axisDeg"])
    if (
        a["kind"] not in ("car", "van", "truck", "bus")
        or math.cos(ang) < 0.94
        or (not joint and abs(nearest - gap) > max(3.0, 0.16 * gap))
        or any(
            abs(e[1]) < gap + 6 and abs(e[0]) < 2.5
            for z in d.get("fallen", [])
            for e in [z["person"]]
        )
    ):
        return result(0.0, False, nearest)
    dz = yaw = 0.0
    vals = []
    z0 = a["center"][1]
    for i, r in enumerate(seq):
        if not i:
            continue
        for b in r["samples"]:
            omega = math.radians(b["yawRateDegS"]) / 60
            dz += math.cos(yaw + 0.5 * omega) * b["wheelSpeedMps"] / 60
            yaw += omega
        if i in (3, 6, 12):
            other = next(
                (b for b in r["truth"]["actors"] if b["actorId"] == a["actorId"]), None
            )
            if not other:
                return result(0.0, False, nearest)
            x, z = other["center"]
            vals.append((dz + math.cos(yaw) * z - math.sin(yaw) * x - z0) / (0.2 * i))
    return result(max(0.0, min(vals)), True, nearest)


def collect(corpus, out, seed):
    if seed not in SEEDS:
        raise ValueError("Independent camera seeds only")
    arr = []
    for sec, s in enumerate(
        json.loads((corpus / str(seed) / "sections.json").read_text())["segments"]
    ):
        folder = corpus / s["directory"]
        model = ForwardHistory()
        seq = deque(maxlen=13)
        first = None
        for row, truth in zip(
            rows(folder / "drive.jsonl"),
            rows(folder / "episodes/evaluator-traffic.jsonl"),
            strict=True,
        ):
            f = row["observationFrame"]
            b = row["observation"]["vehicle"]
            v = row["observation"]["vision"]
            if f != truth["frame"] or (first is not None and f != first + 12):
                raise ValueError("Unmatched future")
            first = f
            x = model.update(f / 60, v, b)
            seq.append(dict(x=x, bus=b, samples=row["samples"], truth=truth, frame=f))
            if len(seq) != 13 or seq[0]["x"] is None:
                continue
            y, match = lower_velocity(seq)
            arr.append([sec, seq[0]["frame"], y, match, *seq[0]["x"]])
    out.mkdir(exist_ok=True, parents=True)
    a = np.asarray(arr, dtype="f8")
    np.save(out / f"{seed}.npy", a, allow_pickle=False)
    print(seed, a.shape, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    collect(**vars(p.parse_args()))
