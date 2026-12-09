"""Evaluate the deployed short-lane rule against physically attempted pairs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from decision_dataset import rows
from drivers.local_vision.passing_room import can_finish_pass


def review(corpus, physical, navigation, dest):
    report = {}
    for seed in (8421, 17389, 29443):
        folders = json.loads((corpus / str(seed) / "sections.json").read_text())[
            "segments"
        ]
        by_section = defaultdict(dict)
        for p in physical.glob(f"{seed}-*.json"):
            j = json.loads(p.read_text())
            by_section[j["job"]["section"]][j["frame"]] = j
        attempts = held = better = clean_pairs = 0
        delta = []
        unsafe = []
        for i, jobs in by_section.items():
            geom = {
                j["frame"]: j
                for j in json.loads((navigation / f"geo-{seed}-{i}.json").read_text())
            }
            for r in rows(corpus / folders[i]["directory"] / "drive.jsonl"):
                if r["observationFrame"] not in jobs:
                    continue
                j = jobs[r["observationFrame"]]
                v = geom[j["frame"]]
                if j["exposureSHA256"] != r["inputSHA256"]:
                    raise ValueError("Unmatched camera exposure")
                s = r["roadScene"]
                o = r["observation"]
                opts = s["map"]["laneOptions"]
                w = next(
                    (a["pitch"] for a in opts if a["range"][0] <= 0 <= a["range"][1]),
                    3.2,
                )
                keep, shift = j["keep"], j["shift"]
                if "invalid" in keep or "invalid" in shift:
                    continue

                def clean(m):
                    return m["frames"] == 780 and not any(
                        m[k]
                        for k in ("collisions", "contacts", "red", "off", "disabled")
                    )

                if not clean(keep):
                    continue
                attempts += 1
                allowed = can_finish_pass(
                    v["remaining"],
                    v["signal"],
                    o["routeEstimate"]["curveSpeedMph"] * 0.44704,
                    o["vehicle"]["wheelSpeedMps"],
                    w,
                    o["vision"],
                    s["actors"],
                )
                if allowed:
                    continue
                held += 1
                if not clean(shift):
                    unsafe.append(j["frame"])
                    continue
                clean_pairs += 1
                gain = shift["progress"] - keep["progress"]
                delta.append(round(gain, 3))
                better += gain > 6
        report[seed] = dict(
            bothArmsAttemptedWithCleanStay=attempts,
            withheld=held,
            withheldCleanPairs=clean_pairs,
            withheldCleanPassingGainsOverSixMeters=better,
            withheldUncleanPasses=len(unsafe),
            deltaMeters=delta,
        )
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "physical", "navigation", "dest"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    review(a.corpus, a.physical, a.navigation, a.dest)
