"""Run paired physics interventions over straight, two-choice bridge approaches."""

import json
import subprocess
from pathlib import Path

from drivers.local_vision.candidate_control import candidate_command


def branches(source_rows):
    rows, cases = [], []
    last = -12
    counts = {}
    limit = 1800
    for i, row in enumerate(source_rows):
        if i >= limit:
            break
        op, scene = row["operator"], row["roadScene"]
        rows.append(
            {
                "command": row["command"],
                "odometer": op["odometerM"],
                "speedMps": op["speedMph"] / 2.23693629,
            }
        )
        teacher = row["answers"].get("maneuver", {}).get("choice")
        plans = [p for p in scene["plans"] if p["allowed"]]
        if (
            i - last < 13
            or i + 15 > limit
            or len(plans) != 2
            or teacher != scene["selected"]
            or any(
                p["name"]
                not in {
                    "yield",
                    "creep",
                    "proceed",
                    "slow_for_traffic",
                    "approach_stop",
                }
                for p in plans
            )
            or any(abs(x) > 0.5 for p in plans for _, x, z in p["timed"])
        ):
            continue
        if counts.get(teacher, 0) >= 10:
            continue
        obs = row["observation"]
        choices = {
            p["name"]: candidate_command(p, scene, obs["vehicle"], obs["vision"])
            for p in plans
        }
        if choices[teacher] != row["command"]:
            raise ValueError(
                f"Controller differs from original at frame {row['observationFrame']}"
            )
        if len({tuple(sorted(c.items())) for c in choices.values()}) < 2:
            continue
        road = row["modelInput"]["road"]
        regulated = (
            road["visibleCrosswalk"]
            or road["clearingIntersection"]
            or road["continueOnAmber"]
            or (road["stopLineAheadM"] is not None and road["stopLineAheadM"] < 35)
        )
        cases.append(
            dict(
                index=i, teacher=teacher, candidates=choices, regulated=bool(regulated)
            )
        )
        counts[teacher] = counts.get(teacher, 0) + 1
        last = i
    worker = Path(__file__).with_name("branch.mjs")
    result = subprocess.run(
        ["node", "--max-old-space-size=1000", worker],
        input=json.dumps(dict(rows=rows, cases=cases)),
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr)
    return json.loads(result.stdout)
