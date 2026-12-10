"""Find independent stopped episodes where the recorded camera planner offered a short reverse."""

import argparse
import json
from pathlib import Path
from collections import Counter


def run(corpus, out):
    sites = []
    for s in (8421, 17389, 29443):
        for ix, section in enumerate(
            json.load((corpus / str(s) / "sections.json").open())["segments"]
        ):
            root = corpus / section["directory"]
            groups = []
            last = -999999
            cnt = Counter()
            for line in (root / "drive.jsonl").open():
                a = json.loads(line)
                op = a["operator"]
                fr = a["observationFrame"]
                n = a["modelInput"]
                m = n["feasiblePaths"]
                p = next(
                    (p for p in a["roadScene"]["plans"] if p["name"] == "back_off"),
                    None,
                )
                if (
                    op["contacts"]["contacts"]
                    or op["collisions"]
                    or op["disabled"]
                    or op["motion"] != "road"
                ):
                    break
                if not p:
                    continue
                cnt[p["reason"] or "allowed"] += 1
                if "back_off" not in m:
                    continue
                if fr - last > 120:
                    groups.append(
                        dict(
                            seed=s,
                            section=ix,
                            source=section["directory"],
                            frame=fr,
                            station=a["observation"]["routeEstimate"]["stationM"],
                            inputSHA256=a["inputSHA256"],
                            menu=list(m),
                            frames=[],
                            endFrame=fr,
                        )
                    )
                j = groups[-1]
                j["endFrame"] = fr
                if a["decisionInterval"]["modelCalled"]:
                    j["frames"].append([fr, a["decisionInterval"]["maneuver"]])
                last = fr
            if cnt:
                print(s, ix, dict(cnt), flush=True)
            sites += groups
    out.write_text(json.dumps(sites) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus", "out"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
