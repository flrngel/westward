import argparse, json, zipfile, random
from collections import Counter
from pathlib import Path
from build import view
from drivers.local_vision.action_values import (
    traffic_pacing,
    NAMES,
    observed_green_queue,
)
from drivers.local_vision.recovery_control import maneuver_command

p = argparse.ArgumentParser(
    description="Select independent native wait exposures and recover their original D1 input."
)
p.add_argument("d", type=Path, help="Segmented native drive archive")
p.add_argument("root", type=Path, help="Output directory")
p.add_argument(
    "--green-queue",
    action="store_true",
    help="Collect rolling queues under a directly observed green indication",
)
args = p.parse_args()
root, d = args.root, args.d
root.mkdir(exist_ok=True, parents=True)
jobs = []
for seed, budget in [(8421, 120), (17389, 55), (29443, 55)]:
    eligible = []
    for ix, g in enumerate(
        json.loads((d / str(seed) / "sections.json").read_text())["segments"]
    ):
        src = d / g["directory"]
        last = -10000
        stat = None
        pending = []
        for l in (src / "drive.jsonl").open():
            r = json.loads(l)
            op = r["operator"]
            fr = r["observationFrame"]
            i = r["modelInput"]
            v = i["vehicle"]["wheelSpeedMps"]
            ch = r["decisionInterval"]["maneuver"]
            sc = r["roadScene"]
            o = r["observation"]
            s = i["road"]
            m = i["feasiblePaths"]
            if (
                op["collisions"]
                or op["contacts"]["contacts"]
                or op["disabled"]
                or op["motion"] != "road"
            ):
                break
            for j in pending.copy():
                j["tape"].append(r["command"])
                j["odo"].append(op["odometerM"])
                if len(j["tape"]) == 8:
                    eligible.append(j)
                    pending.remove(j)
            if abs(v) < 1.25:
                stat = fr if stat is None else stat
            else:
                stat = None
            if (
                fr - last < (180 if args.green_queue else 540)
                or (args.green_queue and not observed_green_queue(i))
                or not r["decisionInterval"]["modelCalled"]
                or v < -0.01
                or v > (5.0 if args.green_queue else 3.0)
                or i["vehicle"]["gear"] != "D"
                or s["signalForOurApproach"] in ("red", "amber")
                or s["plannedStopLineAheadM"] is not None
                or not traffic_pacing(i)
                or s.get("merging")
                or abs(sc["laneOffsetFromItineraryM"]) > 1.2
            ):
                continue
            if (
                not args.green_queue
                and ch not in ("yield", "creep")
                and (stat is None or fr - stat < 180)
            ):
                continue
            offers = [
                p
                for p in sc["plans"]
                if p["allowed"]
                and p["name"] in m
                and p["name"] in NAMES
                and p["name"]
                not in (
                    "yield",
                    "approach_stop",
                    "approach_junction",
                    "approach_crosswalk",
                )
                and p["timed"][-1][2] > 0.7
            ]
            if not offers:
                continue
            offers.sort(key=lambda p: p["timed"][-1][2])
            alternatives = [offers[0]]
            if offers[-1]["timed"][-1][2] > offers[0]["timed"][-1][2] + 2:
                alternatives.append(offers[-1])
            if any(abs(x["path"][0][0]) > 1 for x in alternatives):
                continue
            y = next(p for p in sc["plans"] if p["name"] == "yield")

            def command(p):
                return maneuver_command(
                    p["name"],
                    p,
                    o["vehicle"],
                    o["vision"],
                    o["routeEstimate"],
                    sc,
                    o["surround"]["cornerHazard"],
                )

            acts = {p["name"]: command(p) for p in [y, *alternatives]}
            if max(a["throttle"] for a in acts.values()) < 0.12:
                continue
            j = {
                "type": "native_wait",
                "seed": seed,
                "section": ix,
                "frame": fr,
                "station": o["routeEstimate"]["stationM"],
                "chosen": ch,
                "source": g["directory"],
                "exposureSHA256": r["inputSHA256"],
                "pixels": r["modelViewSHA256"],
                "tape": [r["command"]],
                "odo": [op["odometerM"]],
                "actions": acts,
                "wanted": {p["name"]: p["targetMps"] for p in [y, *alternatives]},
                "stoppedFor": 0 if stat is None else (fr - stat) / 60,
                "signal": s["signalForOurApproach"],
            }
            pending.append(j)
            last = fr
    rng = random.Random(seed + 199)
    rng.shuffle(eligible)
    groups = {}
    for j in eligible:
        groups.setdefault((j["section"], j["chosen"], j["stoppedFor"] >= 2), []).append(
            j
        )
    take = []
    while len(take) < budget and groups:
        for k in list(groups):
            take.append(groups[k].pop())
            if not groups[k]:
                del groups[k]
            if len(take) == budget:
                break
    print(
        seed,
        len(eligible),
        len(take),
        dict(Counter(j["chosen"] for j in take)),
        flush=True,
    )
    for ix, g in enumerate(
        json.loads((d / str(seed) / "sections.json").read_text())["segments"]
    ):
        lookup = {j["frame"]: j for j in take if j["section"] == ix}
        if not lookup:
            continue
        src = d / g["directory"]
        dest = root / "media" / f"{seed}-{ix}"
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(src / "drive.inputs.zip") as z:
            for l in (src / "drive.jsonl").open():
                row = json.loads(l)
                f = row["observationFrame"]
                if f not in lookup:
                    continue
                j = lookup.pop(f)
                im = dest / f"{f}.png"
                im.write_bytes(view(row, z.read(f"{f:07}.jpg")))
                i = row["modelInput"]
                rec = dict(
                    seed=seed,
                    section=ix,
                    frame=f,
                    menu=list(i["feasiblePaths"]),
                    state=i,
                    query=row["modelQuery"],
                    pixels=j["pixels"],
                    image=str(im.relative_to(root / "media")),
                )
                (dest / f"{f}.json").write_text(json.dumps(rec))
                if not lookup:
                    break
    jobs += take
(root / "jobs.json").write_text(json.dumps(jobs))
