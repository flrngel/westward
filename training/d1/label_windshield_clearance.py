"""Measure the conservative error in a camera vehicle's swept near edge over three seconds."""

import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from drivers.local_vision.windshield_clearance import (
    SilhouetteHistory,
    projected_extent,
    sweep_features,
)
from label_windshield_expansion import match, in_source_frame


def run(recorded, refs, out, seed):
    if seed not in (8421, 17389, 29443):
        raise ValueError("Unregistered traffic seed")
    out.mkdir(exist_ok=True, parents=True)
    X, Y, loc, ids = [], [], [], []
    counts = Counter()
    for ix, s in enumerate(
        json.loads((recorded / str(seed) / "sections.json").read_text())["segments"]
    ):
        source = refs / f"{seed}-{ix}.jsonl"
        if not source.exists():
            source = source.with_suffix(".verified-prefix.jsonl")
        ff = {v["frame"]: v for l in source.open() if (v := json.loads(l))}
        hist = SilhouetteHistory()
        for line in (recorded / s["directory"] / "drive.jsonl").open():
            r = json.loads(line)
            f = r["observationFrame"]
            if f not in ff:
                break
            ob = r["observation"]
            feats = hist.update(ob["surround"]["tracks"], ob["vehicle"], f / 60)
            if f % 24 or f + 180 not in ff:
                continue
            base = ff[f]
            sc = r["roadScene"]
            actors = {a["id"]: a for a in sc["actors"]}
            blocked = {
                p["conflict"]["actor"]
                for p in sc["plans"]
                if not p["allowed"]
                and p.get("conflict")
                and p["name"] in ("follow", "proceed")
            }
            for tid, x in feats.items():
                if tid not in actors:
                    continue
                x = sweep_features(x, actors[tid])
                if not x:
                    continue
                counts["observed"] += 1
                a = match(x, base["actors"])
                if not a:
                    continue
                d = []
                for i in range(16):
                    q = ff.get(f + i * 12)
                    if not q:
                        break
                    b = next(
                        (b for b in q["actors"] if b["actorId"] == a["actorId"]), None
                    )
                    if not b:
                        break
                    angle = b["axisDeg"] + math.degrees(
                        base["observerPose"][2] - q["observerPose"][2]
                    )
                    near = in_source_frame(b, q, base) - projected_extent(
                        b["lengthM"], b["widthM"], angle
                    )
                    d.append(near - (x[-1] + x[-2] * i / 5))
                if len(d) != 16:
                    continue
                counts["paired"] += 1
                counts["blocking"] += int(tid in blocked)
                X.append(x)
                Y.append(d)
                loc.append((ix, f, tid, int(tid in blocked)))
                ids.append(a["actorId"])
    np.savez_compressed(
        out / f"{seed}.npz",
        X=np.array(X, "f4"),
        Y=np.array(Y, "f4"),
        loc=np.array(loc),
        ids=np.array(ids),
    )
    print(seed, counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("recorded", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, required=True)
    run(**vars(p.parse_args()))
