"""Identify forward traffic by image bearing and angular width before evaluating its motion."""

import argparse, math, json
from pathlib import Path
from collections import Counter
import numpy as np
from drivers.local_vision.windshield_expansion import ExpansionHistory


def match(x, actors):
    # Match view direction and physical angular extent, independent of the estimated
    # metric range or motion (the quantities being tested). Reject occlusion ambiguity.
    cand = []
    for a in actors:
        if a["kind"] not in ("car", "van", "bus") or abs(a["dy"]) > 3.5:
            continue
        cx, cz = a["center"]
        ang = math.radians(a["axisDeg"])
        sn = abs(math.sin(ang))
        cs = abs(math.cos(ang))
        width = sn * a["lengthM"] + cs * a["widthM"]
        length = cs * a["lengthM"] + sn * a["widthM"]
        if not 4 < cz < 100:
            continue
        near = max(2, cz - 0.5 * length - 1.5)
        bearing = cx / (cz - 1.5)
        err = max(abs(x[j] - bearing) for j in (17, 18)) / max(0.012, width / near)
        size = abs(math.log(max(x[19], x[20]) * near / width))
        if err < 0.51 and size < 0.69:
            cand.append((err + size * 0.48, a))
    cand.sort(key=lambda a: a[0])
    if not cand or (len(cand) > 1 and cand[1][0] - cand[0][0] < 0.21):
        return None
    return cand[0][1]


def in_source_frame(a, q, src):
    x, z, h = q["observerPose"]
    x0, z0, h0 = src["observerPose"]
    dx, dz = a["center"]
    return (
        (x - x0) * math.sin(h0)
        + (z - z0) * math.cos(h0)
        - dx * math.sin(h0 - h)
        + dz * math.cos(h0 - h)
    )


def collect(recorded, refs, out, seed):
    if seed not in (8421, 17389, 29443):
        raise ValueError("Use independent native sources")
    out.mkdir(exist_ok=True, parents=True)
    data = []
    target = []
    loc = []
    stats = Counter()
    ids = []
    sections = json.loads((recorded / str(seed) / "sections.json").read_text())[
        "segments"
    ]
    for ix, s in enumerate(sections):
        path = refs / f"{seed}-{ix}.jsonl"
        if not path.exists():
            path = path.with_suffix(".verified-prefix.jsonl")
        ff = {r["frame"]: r for l in path.open() if (r := json.loads(l))}
        hist = ExpansionHistory()
        for line in (recorded / s["directory"] / "drive.jsonl").open():
            r = json.loads(line)
            f = r["observationFrame"]
            if f not in ff:
                break
            o = r["observation"]
            bus = o["vehicle"]
            xx = hist.update(o["surround"]["tracks"], bus, f / 60)
            if f % 24 or f + 180 not in ff:
                continue
            base = ff[f]
            for tid, x in xx.items():
                stats["eligible"] += 1
                a = match(x, base["actors"])
                if not a:
                    continue
                fut = []
                for j in (1, 2, 3):
                    ref = ff[f + 60 * j]
                    later = next(
                        (b for b in ref["actors"] if b["actorId"] == a["actorId"]), None
                    )
                    if later is None:
                        break
                    fut.append((in_source_frame(later, ref, base) - a["center"][1]) / j)
                if len(fut) != 3:
                    continue
                if any(abs(v) > 37 for v in fut):
                    raise ValueError("Unphysical matched vehicle displacement")
                # One observed identity per section. ID and physical pose remain label metadata only.
                stats["matched"] += 1
                sc = r["roadScene"]
                blocking = any(
                    p.get("conflict")
                    and p["conflict"]["actor"] == tid
                    and not p["allowed"]
                    and p["name"] in ("proceed", "follow")
                    for p in sc["plans"]
                )
                data.append(x)
                target.append([*fut, a["center"][0], a["center"][1], a["axisDeg"]])
                ids.append(a["actorId"])
                loc.append((ix, f, tid, int(blocking)))
    np.savez_compressed(
        out / f"{seed}.npz",
        X=np.asarray(data, "f4"),
        Y=np.asarray(target, "f4"),
        loc=np.asarray(loc),
        ids=np.asarray(ids),
    )
    print(seed, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("recorded", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, required=True)
    collect(**vars(p.parse_args()))
