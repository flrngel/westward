"""Select true native D1 states and their next three seconds of applied controls."""

import argparse
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from build import view
from drivers.local_vision.action_values import NAMES


def run(corpus, out, exclude=None):
    out.mkdir(parents=True, exist_ok=True)
    skipped = (
        set()
        if exclude is None
        else {
            (j["seed"], j["section"], j["frame"])
            for j in json.loads(exclude.read_text())
        }
    )
    all_jobs = []
    for seed, count in ((8421, 128), (17389, 64), (29443, 64)):
        sections = json.loads((corpus / str(seed) / "sections.json").read_text())[
            "segments"
        ]
        buckets = defaultdict(list)
        for ix, segment in enumerate(sections):
            src = corpus / segment["directory"]
            pending = []
            last = -99999
            for line in (src / "drive.jsonl").open():
                r = json.loads(line)
                s = r["modelInput"]
                bus = s["vehicle"]
                sc = r["roadScene"]
                planner = r["plannerState"]
                di = r["decisionInterval"]
                op = r["operator"]
                a = r["command"]
                fr = r["observationFrame"]
                contact = op.get("contacts") or {}
                contact = (
                    contact.get("contacts", 0) if isinstance(contact, dict) else contact
                )
                if (
                    op["collisions"]
                    or contact
                    or op.get("disabled")
                    or op.get("motion") != "road"
                ):
                    break
                if a.get("indicator", "off") != "off" or a.get("gear", "D") != "D":
                    pending = []
                    continue
                for j in pending.copy():
                    j["tape"].append(a)
                    j["end"] = op["odometerM"]
                    if len(j["tape"]) == 15:
                        buckets[tuple(j["mode"])].append(j)
                        pending.remove(j)
                if (
                    (seed, ix, fr) in skipped
                    or fr - last < 240
                    or not di["modelCalled"]
                    or planner["laneSide"]
                    or planner["changeFrom"] is not None
                    or abs(bus["yawRateDegS"]) > 8
                    or bus["gear"] != "D"
                ):
                    continue
                menu = s["feasiblePaths"]
                if (
                    len(menu) < 2
                    or not set(menu) <= set(NAMES)
                    or s["road"].get("merging")
                    or abs(sc["laneOffsetFromItineraryM"]) > 0.65
                ):
                    continue
                kind = (
                    "signal"
                    if s["road"]["plannedStopLineAheadM"] is not None
                    else "lead"
                    if s["temporal"]["frontGapM"] is not None
                    else "open"
                )
                j = dict(
                    type="d1_student_teacher",
                    section=ix,
                    seed=seed,
                    frame=fr,
                    station=r["observation"]["routeEstimate"]["stationM"],
                    exposureSHA256=r["inputSHA256"],
                    pixels=r["modelViewSHA256"],
                    mode=[
                        kind,
                        "stopped" if bus["wheelSpeedMps"] < 1 else "moving",
                        di["maneuver"],
                    ],
                    tape=[a],
                    end=op["odometerM"],
                    source=segment["directory"],
                    continuationSeconds=42,
                )
                pending.append(j)
                last = fr
        rng = random.Random(seed + 188)
        chosen = []
        used = Counter()
        for v in buckets.values():
            rng.shuffle(v)
        while buckets and len(chosen) < count:
            for k, b in list(buckets.items()):
                while b and used[b[-1]["section"]] >= max(12, count // 3):
                    b.pop()
                if b:
                    j = b.pop()
                    chosen.append(j)
                    used[j["section"]] += 1
                if not b:
                    del buckets[k]
                if len(chosen) >= count:
                    break
        for ix, section in enumerate(sections):
            needed = {j["frame"]: j for j in chosen if j["section"] == ix}
            if not needed:
                continue
            src = corpus / section["directory"]
            dst = out / "media" / f"{seed}-{ix}"
            dst.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(src / "drive.inputs.zip") as images:
                for line in (src / "drive.jsonl").open():
                    row = json.loads(line)
                    fr = row["observationFrame"]
                    if fr not in needed:
                        continue
                    j = needed.pop(fr)
                    if (
                        row["inputSHA256"] != j["exposureSHA256"]
                        or row["modelViewSHA256"] != j["pixels"]
                    ):
                        raise ValueError("Different original exposure")
                    im = dst / f"{fr}.png"
                    im.write_bytes(view(row, images.read(f"{fr:07}.jpg")))
                    packet = dict(
                        seed=seed,
                        section=ix,
                        frame=fr,
                        menu=list(row["modelInput"]["feasiblePaths"]),
                        state=row["modelInput"],
                        query=row["modelQuery"],
                        pixels=j["pixels"],
                        image=str(im.relative_to(out / "media")),
                    )
                    (dst / f"{fr}.json").write_text(
                        json.dumps(
                            dict(
                                input=packet,
                                decisionInterval=row["decisionInterval"],
                                observation=row["observation"],
                                roadScene=row["roadScene"],
                            )
                        )
                    )
                    if not needed:
                        break
            if needed:
                raise ValueError("Missing student pixels")
        print(seed, len(chosen), flush=True)
        all_jobs.extend(chosen)
    (out / "jobs.json").write_text(json.dumps(all_jobs) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--exclude", type=Path)
    run(**vars(p.parse_args()))
