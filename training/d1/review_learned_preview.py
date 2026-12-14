"""Recheck learned ego trajectories against the original driver-visible scene at every native frame."""

import argparse, json
from pathlib import Path
import numpy as np
from drivers.local_vision.learned_preview import checked, PreviewForest, FILE
from drivers.local_vision.road_scene import CODES
from drivers.local_vision.recovery_control import maneuver_command
from control_preferences import force


def review(archive, checkpoint, out, seed):
    if seed not in (8421, 17389, 29443):
        raise ValueError("Independent camera drives only")
    out.mkdir(parents=True, exist_ok=True)
    model = PreviewForest(checkpoint / FILE)
    table = np.zeros(256, "u1")
    for i, c in enumerate(CODES):
        table[ord(c)] = i
    stats = dict(
        ticks=0, offered=0, separated=0, gainAboveOriginal3sM=0.0, firstCommandsDiffer=0
    )
    with (out / f"{seed}.jsonl").open("w") as log:
        for sec, g in enumerate(
            json.loads((archive / str(seed) / "sections.json").read_text())["segments"]
        ):
            last = -300
            for l in (archive / g["directory"] / "drive.jsonl").open():
                r = json.loads(l)
                f = r["observationFrame"]
                sc = r["roadScene"]
                s = r["modelInput"]
                ob = r["observation"]
                if (
                    r["operator"]["collisions"]
                    or r["operator"]["contacts"]["contacts"]
                    or r["operator"]["disabled"]
                    or r["operator"]["motion"] != "road"
                ):
                    break
                if f % 24:
                    continue
                grid = table[
                    np.frombuffer("".join(sc["surfaceRows"]).encode(), dtype="u1")
                ].reshape(len(sc["surfaceRows"]), -1)
                p = checked(
                    model,
                    s,
                    sc,
                    ob,
                    grid,
                    r["plannerState"].get("changeFrom") is not None
                    or bool(r["plannerState"].get("tightFlank")),
                )
                stats["ticks"] += 1
                if p is None:
                    continue
                stats["offered"] += 1
                stats["separated"] += int(f - last >= 180)
                if f - last >= 180:
                    last = f
                gain = p["timed"][-1][2] - max(
                    z["timed"][-1][2] for z in sc["plans"] if z["allowed"]
                )
                stats["gainAboveOriginal3sM"] += gain
                command = maneuver_command(
                    p["name"],
                    p,
                    ob["vehicle"],
                    ob["vision"],
                    ob["routeEstimate"],
                    sc,
                    ob["surround"]["cornerHazard"],
                )
                stats["firstCommandsDiffer"] += int(
                    abs(
                        force(command, s["vehicle"]["wheelSpeedMps"])
                        - force(r["command"], s["vehicle"]["wheelSpeedMps"])
                    )
                    > 0.1
                )
                print(
                    json.dumps(
                        dict(
                            seed=seed,
                            section=sec,
                            frame=f,
                            camera=r["inputSHA256"],
                            gainM=gain,
                            new=p,
                            cmd=command,
                            original=r["command"],
                        )
                    ),
                    file=log,
                )
    (out / f"{seed}-receipt.json").write_text(json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("archive", "checkpoint", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--seed", type=int, required=True)
    review(**vars(p.parse_args()))
