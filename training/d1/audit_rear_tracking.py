"""Match photographic rear tracks to later physical positions for offline training diagnostics."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from demonstration_seeds import SEEDS


def pose(b, origin):
    x, z, h = origin
    dx, dz = b[2] - x, b[3] - z
    d = b[4] - h
    s, c = math.sin(h), math.cos(h)
    return (
        dz * s - dx * c,
        dx * s + dz * c,
        0.5 * (b[5] * abs(math.cos(d)) + b[6] * abs(math.sin(d))),
        0.5 * (b[6] * abs(math.cos(d)) + b[5] * abs(math.sin(d))),
        d,
    )


def rear(a):
    ev = a.get("evidence") or {}
    p = a.get("bodyCenterM")
    if (
        a["kind"] not in ("car", "truck", "bus")
        or not p
        or a["relation"] not in ("behind", "rear left", "rear right")
        or "rear" not in a["views"]
        or ev.get("motionMps") is None
        or ev.get("observationAgeS", 10) > 0.21
        or not -38 < p[1] < -5
        or abs(p[0]) > 4
        or abs(ev["motionMps"][0]) > 2.8
    ):
        return
    return (*p, *ev["motionMps"])


def audit(corpus, truth, out):
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for seed in sorted(SEEDS):
        records = {
            a["frame"]: a
            for line in (truth / f"poses-{seed}.jsonl").open()
            if (a := json.loads(line))
        }
        stats = Counter()
        with (out / f"{seed}.jsonl").open("w") as log:
            for line in (corpus / f"camera-{seed}" / "envelope.jsonl").open():
                r = json.loads(line)
                f = r["frame"]
                if f not in records:
                    continue
                st = r["state"]
                ref = records[f]
                origin = ref["observer"]
                for a in st["nearbyRoadUsers"]:
                    obs = rear(a)
                    if not obs:
                        continue
                    x, z, vx, vz = obs
                    options = []
                    blocked = any(
                        q["name"]
                        in (
                            "proceed",
                            "approach_stop",
                            "approach_junction",
                            "approach_crosswalk",
                        )
                        and (q.get("conflict") or {}).get("actor") == a["trackId"]
                        for q in r["refused"]
                    )
                    stats["photographs"] += 1
                    stats["blocked"] += int(blocked)
                    for b in ref["actors"]:
                        if b[1] not in ("car", "van", "bus", "truck"):
                            continue
                        bx, bz, hw, hl, ang = pose(b, origin)
                        if (
                            bz >= -2
                            or abs(math.sin(ang)) > 0.42
                            or math.cos(ang) < 0.84
                        ):
                            continue
                        dx, dz = abs(x - bx), abs(z - bz)
                        score = (dx / max(0.6, 0.05 * abs(z))) ** 2 + (
                            dz / max(2, 0.14 * abs(z))
                        ) ** 2
                        options.append((score, b, bx, bz, hw, hl))
                    options.sort(key=lambda q: q[0])
                    if (
                        not options
                        or options[0][0] > 2.25
                        or (len(options) > 1 and options[1][0] < options[0][0] + 2.25)
                    ):
                        continue
                    _, b, bx, bz, hw, hl = options[0]
                    later = []
                    for dt in (0.6, 1, 2, 3):
                        q = records.get(f + round(dt * 60))
                        if not q:
                            break
                        target = next((o for o in q["actors"] if o[0] == b[0]), None)
                        if not target:
                            break
                        later.append(pose(target, origin)[:4])
                    if len(later) != 4:
                        continue
                    closing = vz - st["vehicle"]["wheelSpeedMps"]
                    err = z + 3 * vz - later[-1][1]
                    stats["matched"] += 1
                    stats["matchedBlocked"] += int(blocked)
                    stats["optimisticRearApproach"] += int(blocked and err > 2)
                    stats["underpredictedRearApproach"] += int(blocked and err < -2)
                    print(
                        json.dumps(
                            dict(
                                seed=seed,
                                frame=f,
                                track=a["trackId"],
                                observed=obs,
                                views=a["views"],
                                evidence=a["evidence"],
                                wheel=st["vehicle"],
                                signal=st["road"]["signalForOurApproach"],
                                futureEgo=r["source"]["arc"],
                                current=[bx, bz, hw, hl],
                                future=later,
                                blocked=blocked,
                                closing=closing,
                                error3=err,
                            )
                        ),
                        file=log,
                    )
        report[seed] = dict(stats)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "truth", "out"):
        a.add_argument(k, type=Path)
    audit(**vars(a.parse_args()))
