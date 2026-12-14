"""Label the same sensed lead description on native student and complete independent teacher trajectories."""

import argparse, json, math
from pathlib import Path
from collections import deque
import numpy as np
from decision_dataset import rows
from measure_following_motion import lower_velocity
from drivers.local_vision.visible_lead_forecast import features
from demonstration_seeds import SEEDS


def from_native(corpus, seed, joint=False):
    out = []
    for sec, z in enumerate(
        json.loads((corpus / str(seed) / "sections.json").read_text())["segments"]
    ):
        d = corpus / z["directory"]
        ring = deque(maxlen=13)
        for r, t in zip(
            rows(d / "drive.jsonl"),
            rows(d / "episodes/evaluator-traffic.jsonl"),
            strict=True,
        ):
            f = r["observationFrame"]
            if f != t["frame"] or ring and f - ring[-1]["frame"] != 12:
                raise ValueError("Mismatched native traffic")
            x = features(r["modelInput"])
            ring.append(
                dict(
                    frame=f,
                    samples=r["samples"],
                    truth=t,
                    x=x,
                    bus=r["modelInput"]["vehicle"],
                )
            )
            if len(ring) == 13 and ring[0]["x"] is not None:
                outcomes = lower_velocity(ring, joint)
                out.append([0, seed, sec, ring[0]["frame"], *outcomes, *ring[0]["x"]])
    return out


def relative(a, pose):
    dx = a[2] - pose[0]
    dz = a[3] - pose[1]
    h = pose[2]
    sn, cs = math.sin(h), math.cos(h)
    return [dz * sn - dx * cs, dx * sn + dz * cs]


def from_teacher(corpus, truth, seed, joint=False):
    header = json.loads((truth / f"poses-{seed}.json").read_text())
    card = json.loads((corpus / f"camera-{seed}/summary.json").read_text())
    if not (
        header["complete"]
        and card["teacherOnly"]
        and card["goalSeedExcluded"]
        and card["sourceTapeSHA256"] == header["sourceSHA256"]
    ):
        raise ValueError("Unverified camera exposure")
    poses = {a["frame"]: a for a in rows(truth / f"poses-{seed}.jsonl")}
    out = []
    for r in rows(corpus / f"camera-{seed}/envelope.jsonl"):
        f = r["frame"]
        x = features(r["state"])
        if x is None or any(f + i not in poses for i in (0, 36, 72, 144)):
            continue
        p = poses[f]
        pose = p["observer"]
        g = x[2]
        aa = []
        for b in p["actors"]:
            rx, rz = relative(b, pose)
            angle = b[4] - pose[2]
            sn, cs = abs(math.sin(angle)), abs(math.cos(angle))
            halfw, halfl = 0.5 * (b[5] * cs + b[6] * sn), 0.5 * (b[6] * cs + b[5] * sn)
            if rz + halfl > 0 and abs(rx) <= 1.18 + halfw:
                aa.append((rz - halfl - 2.33, b, rz, angle))
        y, match = 0.0, False
        gap = 0.0
        if aa:
            gap, b, z0, angle = min(aa, key=lambda a: a[0])
            if (
                (joint or abs(gap - g) <= max(3, 0.16 * g))
                and math.cos(angle) > 0.94
                and b[1] in ("car", "truck", "bus", "van")
            ):
                vv = []
                for n in (36, 72, 144):
                    other = next(
                        (a for a in poses[f + n]["actors"] if a[0] == b[0]), None
                    )
                    if other:
                        vv.append((relative(other, pose)[1] - z0) / (n / 60))
                if len(vv) == 3:
                    y, match = max(0, min(vv)), True
        out.append(
            [1, seed, f // 5400, f, y, match, *([max(0.0, gap)] if joint else []), *x]
        )
    return out


def run(native, teacher, poses, out, joint=False):
    out.mkdir(exist_ok=True, parents=True)
    for s in sorted(SEEDS):
        a = from_teacher(teacher, poses, s, joint)
        if s in (8421, 17389, 29443):
            a += from_native(native, s, joint)
        if not a:
            raise ValueError("No observed moving leads")
        d = np.array(a, dtype="f8")
        np.save(out / f"{s}.npy", d, allow_pickle=False)
        print(s, len(d), int(sum(d[:, 5])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("native", "teacher", "poses", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--joint",
        action="store_true",
        help="Label true bumper clearance separately from sustained speed",
    )
    run(**vars(p.parse_args()))
