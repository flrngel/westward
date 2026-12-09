"""Evaluate precisely the online lamp crops, including crossing and oncoming traffic."""

from pathlib import Path
import json, os, math, zipfile
import numpy as np, cv2
from drivers.local_vision.brake_observation import features
from decision_dataset import rows
import sys

root, reference, o = map(Path, sys.argv[1:])
o.mkdir(exist_ok=True, parents=True)
cv2.setNumThreads(1)


def run(seed):
    X = []
    Y = []
    M = []
    un = []
    for k, seg in enumerate(
        json.load(open(root / str(seed) / "sections.json"))["segments"]
    ):
        f = reference / f"{seed}-{k}.jsonl"
        if not f.exists():
            f = f.with_suffix(".verified-prefix.jsonl")
        ref = {r["frame"]: r["actors"] for r in rows(f)}
        dir = root / seg["directory"]
        h = {}
        with zipfile.ZipFile(dir / "drive.inputs.zip") as z:
            for r in rows(dir / "drive.jsonl"):
                t = r["observationFrame"]
                if t % 24 or t not in ref:
                    continue
                tr = r["observation"]["surround"]["tracks"]
                candidates = [
                    a
                    for a in tr
                    if a.get("body")
                    and a["ageS"] <= 0.021
                    and a["kind"] in ("car", "truck", "bus")
                    and not a.get("cycleAmbiguous")
                    and abs(a["body"]["center"][0]) < 12
                    and 2 < a["body"]["center"][1] < 51
                ]
                h = {kk: vv for kk, vv in h.items() if t / 60 - vv[-1][0] <= 1.25}
                if not candidates:
                    continue
                sheet = cv2.imdecode(
                    np.frombuffer(z.read(f"{t:07}.jpg"), np.uint8), cv2.IMREAD_COLOR
                )
                views = dict(
                    zip(
                        ("front-main", "front-wide", "front-narrow"),
                        (
                            sheet[:360, :640],
                            sheet[:180, 640:960],
                            sheet[:180, 960:1280],
                        ),
                    )
                )
                for a in candidates:
                    f = features(views, a, h, t / 60)
                    if f is None:
                        continue
                    x, g = a["body"]["center"]
                    near = sorted(
                        [
                            (math.hypot(q[2][0] - x, 0.65 * (q[2][1] - g)), j)
                            for j, q in enumerate(ref[t])
                            if q[1] in ("car", "van", "bus")
                        ]
                    )
                    if (
                        not near
                        or near[0][0] > max(1.5, min(3.8, g * 0.10))
                        or len(near) > 1
                        and near[1][0] - near[0][0] < 1.2
                    ):
                        if t % 96 == 0:
                            un.append(f)
                        continue
                    q = ref[t][near[0][1]]
                    future = next(
                        (v for v in ref.get(t + 72, ()) if v[0] == q[0]), None
                    )
                    X.append(f)
                    Y.append(
                        [
                            q[8] > 0.08,
                            math.cos(math.radians(q[3])),
                            q[6],
                            future[6] if future else -1.0,
                        ]
                    )
                    M.append([k, t, q[0], a["id"]])
    np.savez_compressed(
        o / f"lamps-{seed}.npz",
        x=np.array(X, "f4"),
        y=np.array(Y, "f4"),
        meta=M,
        unmatched=np.asarray(un, "f4"),
    )
    print(seed, len(Y), len(un), flush=True)


if __name__ == "__main__":
    for s in (8421, 17389, 29443):
        run(s)
