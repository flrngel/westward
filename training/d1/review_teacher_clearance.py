"""Check frozen camera clearance predictions on independently driven, hash-matched full commutes."""

import argparse, json, math
from collections import Counter
from pathlib import Path
import numpy as np
from drivers.local_vision.oncoming import estimate
from drivers.local_vision.windshield_clearance import projected_extent
from fit_windshield_clearance import supported
from label_windshield_expansion import match


def body(actor, origin):
    i, kind, x, z, yaw, width, length = actor
    dx, dz = x - origin[0], z - origin[1]
    h = origin[2]
    return dict(
        actorId=i,
        kind=kind,
        center=[
            dz * math.sin(h) - dx * math.cos(h),
            dx * math.sin(h) + dz * math.cos(h),
        ],
        axisDeg=math.degrees(h - yaw),
        widthM=width,
        lengthM=length,
        dy=0,
    )


def run(corpus, original, truth, model, out):
    m = json.loads(model.read_text())
    result = {}
    for s in (11003, 152003, 152009):
        path = f"camera-{s}"
        rr = json.loads((corpus / path / "summary.json").read_text())
        ref = json.loads((original / path / "summary.json").read_text())
        phys = json.loads((truth / f"poses-{s}.json").read_text())
        if not (
            phys["complete"]
            and rr["sourceTapeSHA256"]
            == ref["sourceTapeSHA256"]
            == phys["sourceSHA256"]
            and rr["cameraEvidenceSHA256"] == ref["cameraEvidenceSHA256"]
            and rr["coverage"] == ref["coverage"]
            and rr["teacherOnly"]
        ):
            raise ValueError("Wrong source for the detached camera test")
        by = {
            r["frame"]: r["cameraSHA256"]
            for l in (original / path / "envelope.jsonl").open()
            if (r := json.loads(l))
        }
        poses = {
            r["frame"]: r
            for l in (truth / f"poses-{s}.jsonl").open()
            if (r := json.loads(l))
        }
        stats = Counter()
        examples = []
        for line in (corpus / path / "envelope.jsonl").open():
            r = json.loads(line)
            f = r["frame"]
            if by[f] != r["cameraSHA256"]:
                raise ValueError("Raw teacher camera changed")
            stats["exposures"] += 1
            for key, feat in r["sweptNearEdges"].items():
                x = np.array(feat, "f4")
                if not supported(x[None, :])[0]:
                    continue
                stats["eligible"] += 1
                inc = min(4.0, estimate(m["forest"], x.tolist()) - m["margin"])
                if inc < 0.5:
                    continue
                stats["proposals"] += 1
                if f not in poses or f + 180 not in poses:
                    stats["withoutPhysicalWindow"] += 1
                    continue
                origin = poses[f]["observer"]
                observed = [
                    body(b, origin)
                    for b in poses[f]["actors"]
                    if b[1] in ("car", "van", "bus")
                ]
                a = match(x, observed)
                if not a:
                    stats["unmatched"] += 1
                    continue
                reserve = []
                for i in range(5, 16):
                    future = poses[f + i * 12]
                    b = next(
                        (b for b in future["actors"] if b[0] == a["actorId"]), None
                    )
                    if b is None:
                        break
                    world = body(b, origin)
                    near = world["center"][1] - projected_extent(
                        b[6], b[5], world["axisDeg"]
                    )
                    reserve.append(
                        float(
                            near
                            - (
                                x[-1]
                                + x[-2] * i / 5
                                + inc * min(1, (i / 5 - 0.8) / 0.8)
                            )
                        )
                    )
                if len(reserve) != 11:
                    stats["unmatched"] += 1
                    continue
                denied = any(
                    p.get("conflict", {}).get("actor") == int(key)
                    for p in r["blockedMotion"]
                )
                stats["measured"] += 1
                stats["denials"] += int(denied)
                stats["overshoots"] += int(min(reserve) < -0.4)
                examples.append(
                    dict(
                        frame=f,
                        id=a["actorId"],
                        denied=denied,
                        correctionM=inc,
                        minReserveM=min(reserve),
                    )
                )
        result[s] = dict(stats=dict(stats), examples=examples)
    out.write_text(json.dumps(result, indent=2))
    print({k: v["stats"] for k, v in result.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "original", "truth", "model", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
