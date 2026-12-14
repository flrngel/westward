"""Register matched tutor branches at native D1 decisions offered an intermediate trajectory."""

import argparse, copy, json, random
from collections import defaultdict
from zipfile import ZipFile
from pathlib import Path
from build import view
from drivers.local_vision.learned_preview import describe
from drivers.local_vision.recovery_control import maneuver_command


def build(archive, previews, out):
    out.mkdir(exist_ok=True, parents=True)
    jobs = []
    for seed, limit in ((8421, 128), (17389, 64), (29443, 64)):
        proposals = defaultdict(dict)
        for l in (previews / f"{seed}.jsonl").open():
            a = json.loads(l)
            if a["new"].get("intermediatePace"):
                proposals[a["section"]][a["frame"]] = a
        sections = json.loads((archive / str(seed) / "sections.json").read_text())[
            "segments"
        ]
        buckets = defaultdict(list)
        raw = {}
        for ix, group in proposals.items():
            tape = archive / sections[ix]["directory"] / "drive.jsonl"
            since = -1000
            for l in tape.open():
                r = json.loads(l)
                f = r["observationFrame"]
                if f > max(group):
                    break
                if f not in group or f - since < 108:
                    continue
                if not r["decisionInterval"]["modelCalled"] or not r["modelQuery"].get(
                    "maneuver"
                ):
                    continue
                if (
                    r["plannerState"].get("tightFlank")
                    or r["plannerState"].get("changeFrom") is not None
                    or abs(r["roadScene"]["laneOffsetFromItineraryM"]) > 1
                ):
                    continue
                if (
                    r["inputSHA256"] != group[f]["camera"]
                    or r["command"] != group[f]["original"]
                ):
                    raise ValueError("Different decision")
                since = f
                v = r["modelInput"]["vehicle"]["wheelSpeedMps"]
                key = (
                    ix,
                    r["decisionInterval"]["maneuver"],
                    "queue" if v < 3 else "rolling" if v < 8 else "cruise",
                )
                buckets[key].append(f)
                raw[ix, f] = group[f]
        picked = defaultdict(set)
        rng = random.Random(271 + seed)
        for group in buckets.values():
            rng.shuffle(group)
        count = 0
        while buckets and count < limit:
            for key in list(buckets):
                if count == limit:
                    break
                f = buckets[key].pop()
                picked[key[0]].add(f)
                count += 1
                if not buckets[key]:
                    del buckets[key]
        for ix, ff in picked.items():
            src = archive / sections[ix]["directory"]
            dst = out / "media" / f"{seed}-{ix}"
            dst.mkdir(parents=True, exist_ok=True)
            pending = []
            with ZipFile(src / "drive.inputs.zip") as z:
                for l in (src / "drive.jsonl").open():
                    r = json.loads(l)
                    f = r["observationFrame"]
                    if f > max(ff) + 180:
                        break
                    if f in ff:
                        a = raw[ix, f]
                        rsc = r["roadScene"]
                        s = copy.deepcopy(r["modelInput"])
                        query = copy.deepcopy(r["modelQuery"])
                        describe(s, query, a["new"])
                        pkt = dict(
                            seed=seed,
                            section=ix,
                            frame=f,
                            state=s,
                            query=query,
                            menu=list(s["feasiblePaths"]),
                            pixels=r["modelViewSHA256"],
                            image=str((dst / f"{f}.png").relative_to(out / "media")),
                        )
                        (dst / f"{f}.png").write_bytes(view(r, z.read(f"{f:07}.jpg")))
                        (dst / f"{f}.json").write_text(json.dumps(pkt))
                        obs = r["observation"]
                        candidates = {}
                        for p in [*rsc["plans"], a["new"]]:
                            if not p["allowed"] or p["name"] not in pkt["menu"]:
                                continue
                            candidates[p["name"]] = dict(
                                timed=p["timed"],
                                command=maneuver_command(
                                    p["name"],
                                    p,
                                    obs["vehicle"],
                                    obs["vision"],
                                    obs["routeEstimate"],
                                    rsc,
                                    obs["surround"]["cornerHazard"],
                                ),
                            )
                        (dst / f"{f}-paths.json").write_text(json.dumps(candidates))
                        pending.append(
                            dict(
                                type="d1_student_teacher",
                                seed=seed,
                                section=ix,
                                frame=f,
                                station=obs["routeEstimate"]["stationM"],
                                exposureSHA256=r["inputSHA256"],
                                pixels=r["modelViewSHA256"],
                                source=r["decisionInterval"]["maneuver"],
                                tape=[],
                                continuationSeconds=42,
                            )
                        )
                    for j in pending.copy():
                        j["tape"].append(r["command"])
                        j["end"] = r["operator"]["odometerM"]
                        if len(j["tape"]) == 15:
                            jobs.append(j)
                            pending.remove(j)
        print(seed, count, flush=True)
    (out / "jobs.json").write_text(json.dumps(jobs))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "previews", "out"):
        a.add_argument(k, type=Path)
    build(**vars(a.parse_args()))
