"""Collect socket appearance from camera images, using operator data only for labels."""

import json, math, zipfile, hashlib
from pathlib import Path
import numpy as np, cv2
from drivers.local_vision.signal_sockets import candidates
from drivers.local_vision.sensor_harness import camera_views
import sys

d, o = map(Path, sys.argv[1:])
o.mkdir(exist_ok=True, parents=True)


def run(seed):
    data = []
    cases = []
    cv2.setNumThreads(1)
    for i, seg in enumerate(
        json.load(open(d / str(seed) / "sections.json"))["segments"]
    ):
        p = d / seg["directory"]
        with zipfile.ZipFile(p / "drive.inputs.zip") as imgs:
            for line in open(p / "drive.jsonl"):
                r = json.loads(line)
                ref = r.get("operatorReference")
                sig = r["roadScene"]["signal"]
                dis = sig["stopLineM"]
                if (
                    not ref
                    or dis is None
                    or sig.get("lineAt") is None
                    or not (-2 < dis < 93)
                ):
                    continue
                tan = sig["approachDirection"]
                ln = sig["lineAt"]
                match = [
                    q
                    for q in ref["signals"]
                    if q["onRoute"]
                    and math.cos(math.radians(q["facingDeg"])) > 0.72
                    and math.dist(q["stopLine"], ln) < max(6, 0.12 * max(0, dis))
                ]
                if not match:
                    continue
                q = min(match, key=lambda q: math.dist(q["stopLine"], ln))
                t = r["observationFrame"]
                raw = imgs.read(f"{t:07d}.jpg")
                assert hashlib.sha256(raw).hexdigest() == r["inputSHA256"]
                idx = len(cases)
                cases.append((i, t, q["aspect"], sig["aspect"], dis))
                selected = candidates(camera_views(raw), ln, tan)
                for feat, pt, _ in selected:
                    err = math.hypot(pt[0] - q["center"][0], pt[2] - q["center"][1])
                    y = q["aspect"] == "green" and err < max(3.0, 0.19 * pt[2])
                    data.append((feat, y, idx))
    with (o / f"cases-{seed}.json").open("w") as f:
        json.dump(cases, f)
    np.savez_compressed(
        o / f"plates-{seed}.npz",
        x=np.stack([a for a, _, _ in data]),
        y=[b for _, b, _ in data],
        m=[c for _, _, c in data],
    )
    print(seed, len(cases), len(data), sum(b for _, b, _ in data), flush=True)


for seed in (8421, 17389, 29443):
    run(seed)
