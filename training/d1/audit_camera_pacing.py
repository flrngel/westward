"""Separate potential D1 choice error from motion absent from every offered path."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
from demonstration_seeds import SEEDS
from control_preferences import force
from drivers.local_vision.recovery_control import maneuver_command


def audit(root, seed, photos, out):
    if seed not in SEEDS:
        raise ValueError("Scored traffic excluded")
    group = defaultdict(Counter)
    ts = np.arange(1, 16) / 5
    last = -12
    d = root / str(seed)
    with (
        gzip.open(d / "camera-choices.jsonl.gz", "rt") as observed,
        gzip.open(d / "teacher-motion.jsonl.gz", "rt") as future,
    ):
        for _ in range(photos):
            q, y = json.loads(observed.readline()), json.loads(future.readline())
            if (
                q["seed"] != seed
                or q["frame"] <= last
                or y["frame"] != q["frame"]
                or q["pixels"] != y["pixels"]
            ):
                raise ValueError("Framing error")
            last = q["frame"]
            if not y["arc"]:
                continue
            v = q["observation"]["vehicle"]
            o = q["observation"]
            sc = q["scene"]
            s = q["state"]
            a = np.array(y["arc"])
            if v["gear"] != "D" or y["command"].get("gear", "D") != "D":
                continue
            menus = [
                (p["name"], p)
                for p in sc["plans"]
                if p["allowed"] and p["name"] in s["feasiblePaths"]
            ]
            if {n for n, p in menus} != set(s["feasiblePaths"]):
                raise ValueError("Missing feasible path")
            speeds, forces = [], []
            for n, p in menus:
                pos = np.array([[0.0, 0.0, 0.0], *p["timed"]])
                z = np.interp(ts, pos[:, 0], pos[:, 2])
                c = maneuver_command(
                    n,
                    p,
                    v,
                    o["vision"],
                    o["routeEstimate"],
                    sc,
                    o["surround"]["cornerHazard"],
                )
                speeds.append(z[-1])
                forces.append(force(c, v["wheelSpeedMps"]))
            missing = a[-1, 1] - max(speeds)
            fd = force(y["command"], v["wheelSpeedMps"]) - max(forces)
            tags = [
                "all",
                "menu " + ",".join(n for n, p in menus),
                "rule " + str(sc["rule"]),
                "signal " + sc["signal"]["aspect"],
                "trigger " + str(s["temporal"]["trigger"]),
                "speed " + str(int(v["wheelSpeedMps"] // 3) * 3),
            ]
            if q["changing"] or y["command"].get("indicator", "off") != "off":
                tags.append("lane transition")
            for tag in tags:
                c = group[tag]
                c["photos"] += 1
                c["teacherTraveledM"] += float(a[-1, 1])
                c["missingM"] += float(max(0.0, missing))
                c["noSufficientPath"] += int(missing > max(2.0, a[-1, 1] * 0.15))
                c["noSufficientPedal"] += int(
                    fd > 0.85 and a[2, 2] > v["wheelSpeedMps"] + 0.2
                )
                c["availableProgressVsSlowestM"] += float(
                    max(0.0, min(max(speeds), a[-1, 1]) - min(speeds))
                )
    report = {k: {x: round(v, 2) for x, v in cnt.items()} for k, cnt in group.items()}
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(
        json.dumps(
            dict(seed=seed, photos=photos, partial=True, groups=report), indent=2
        )
    )
    for tag, z in sorted(group.items(), key=lambda item: -item[1]["missingM"])[:12]:
        print(
            tag,
            z["photos"],
            round(z["missingM"]),
            z["noSufficientPath"],
            z["noSufficientPedal"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--photos", type=int, required=True)
    audit(**vars(p.parse_args()))
