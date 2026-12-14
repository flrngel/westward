"""Compare all prespecified driving sections, including ties and regressions."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from paired_policy_change import digest


def run(reports, sites, seed, reference, candidate, seconds, search_seconds):
    if (
        seed == 61583
        or len(set(sites)) != len(sites)
        or len(reports) != len(sites)
        or min(search_seconds, seconds) <= 0
    ):
        raise ValueError("Use a complete fixed list of independent driving sections")
    fingerprints = {
        k: digest(p) for k, p in (("reference", reference), ("candidate", candidate))
    }
    sections = []
    for directory, site in zip(reports, sites, strict=True):
        path = directory / "comparison.json"
        q = json.loads(path.read_text())
        search = q["searched"]
        if (
            q["seed"] != seed
            or len(search) != 1
            or search[0]["startM"] != site
            or q["seconds"] != seconds
            or q["searchSecondsPerSite"] != search_seconds
            or any(q[k] != v for k, v in fingerprints.items())
        ):
            raise ValueError(
                "Different native policy, traffic, duration or driving section"
            )
        z = {
            "originM": site,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "selections": search[0]["calls"],
        }
        if not q.get("arms"):
            if not (
                search[0]["ticks"] == 5 * search_seconds
                or any(search[0].get("incidents", []))
            ):
                raise ValueError("Incomplete search for a native disagreement")
            z.update(
                measured=False,
                clean=not any(search[0].get("incidents", [])),
                deltaM=0.0,
            )
        else:
            result = {}
            first_commands = {}
            for key in fingerprints:
                arm = q["arms"][key]
                count = model = 0
                frame = q["sourceFrame"]
                incidents = [0] * 6
                with (directory / (key + ".jsonl")).open() as f:
                    for line in f:
                        row = json.loads(line)
                        s = row["state"]
                        count += 1
                        model += row["modelCalled"]
                        if count == 1:
                            first_commands[key] = row["command"]
                        if count == 1 and (
                            row["camera"] != q["firstExposure"]
                            or row["maneuver"] != arm["firstManeuver"]
                        ):
                            raise ValueError("Different source exposure or choice")
                        if s["frame"] != frame + 12 and not s["incidents"][3]:
                            raise ValueError("Missing control interval")
                        frame = s["frame"]
                        incidents = list(map(max, incidents, s["incidents"]))
                if (
                    count < 1
                    or model != arm["calls"]
                    or frame - q["sourceFrame"] != arm["frames"]
                    or incidents != arm["incidents"]
                    or (not any(incidents) and count != 5 * seconds)
                    or not math.isfinite(arm["progressM"])
                ):
                    raise ValueError("Invalid physical measurement")
                result[key] = arm
            a, b = result.values()
            z.update(
                measured=True,
                clean=not any(a["incidents"] + b["incidents"]),
                deltaM=b["progressM"] - a["progressM"],
                physicalChange=first_commands["candidate"]
                != first_commands["reference"],
                arms=result,
            )
        sections.append(z)
    gains = [v["deltaM"] for v in sections]
    return {
        **fingerprints,
        "seed": seed,
        "secondsPerArm": seconds,
        "sections": sections,
        "netM": sum(gains),
        # A short drive can establish safety and a changed control without
        # predicting commute time. Reserve any speed claim for the full route.
        "eligibleForFullDrive": all(v["clean"] for v in sections)
        and sum(v.get("physicalChange", False) for v in sections) >= 2
        and min(gains) >= -20
        and sum(gains) >= -4.66,
        "passed": all(v["clean"] for v in sections)
        and sum(v["measured"] for v in sections) >= 2
        and sum(gains) > 16
        and min(gains) >= -20,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reports", nargs="+", type=Path, required=True)
    p.add_argument("--sites", nargs="+", type=float, required=True)
    for k in ("seed", "seconds", "search-seconds"):
        p.add_argument("--" + k, type=int, required=True)
    for k in ("reference", "candidate"):
        p.add_argument("--" + k, type=Path, required=True)
    a = vars(p.parse_args())
    out = a.pop("out")
    out.write_text(json.dumps(run(**a), indent=2) + "\n")
