from pathlib import Path
import os, math, json, zipfile, collections
from drivers.local_vision.brake_observation import BrakeObservations, describe_lamps
from drivers.local_vision.sensor_harness import camera_views
from decision_dataset import rows
import sys

d, o = map(Path, sys.argv[1:])
jobs = json.load(open(o / "jobs.json"))


def collect():
    for seed in (8421, 17389, 29443):
        writer = (o / f"inputs-{seed}.jsonl").open("w")
        ct = collections.Counter()
        for k, seg in enumerate(
            json.load(open(d / str(seed) / "sections.json"))["segments"]
        ):
            j = {q["frame"]: q for q in jobs if q["seed"] == seed and q["section"] == k}
            if not j:
                continue
            dir = d / seg["directory"]
            ev = {
                e["startFrame"]: e
                for e in rows(dir / "episodes/events.jsonl")
                if e["startFrame"] in j
            }
            # Every sampled update in the causal window is included, even for unmatched detections.
            need = set()
            for f in ev:
                need.update(range(max(0, f - 240), f + 1, 12))
            tracker = BrakeObservations()
            with zipfile.ZipFile(dir / "drive.inputs.zip") as zz:
                last = -1
                for r in rows(dir / "drive.jsonl"):
                    f = r["observationFrame"]
                    if f not in need:
                        continue
                    if last >= 0 and last + 12 != f:
                        tracker = BrakeObservations()
                    last = f
                    ims = camera_views(zz.read(f"{f:07}.jpg")) if f % 24 == 0 else {}
                    track = r["observation"]["surround"]["tracks"]
                    tracker.update(ims, track, f / 60)
                    if f not in ev:
                        continue
                    e = ev[f]
                    job = j[f]
                    assert (
                        job["exposureSHA256"] == r["inputSHA256"]
                        and e["modelViewSHA256"] == job["modelViewSHA256"]
                    )
                    state = e["state"]
                    query = e["query"]
                    lookup = {q["id"]: q for q in track if "rearLampObservation" in q}
                    for a in state["nearbyRoadUsers"]:
                        if a.get("trackId") in lookup:
                            a["rearLampObservation"] = lookup[a["trackId"]][
                                "rearLampObservation"
                            ]
                    describe_lamps(state, query)
                    has = any(
                        "rearLampObservation" in a for a in state["nearbyRoadUsers"]
                    )
                    ct[has] += 1
                    # Never pass recorder identity, actual rollouts, street station, or seed to the native prompt.
                    # The original onboard nav packet remains exactly as presented by this simulator version.
                    writer.write(
                        json.dumps(
                            dict(
                                seed=seed,
                                section=k,
                                frame=f,
                                image=str(
                                    (dir / "episodes" / e["image"]).relative_to(d)
                                ),
                                pixels=e["modelViewSHA256"],
                                state=state,
                                query=query,
                                menu=e["feasible"],
                                original=e["observedManeuver"],
                            ),
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
        writer.close()
        print(seed, ct, flush=True)


if __name__ == "__main__":
    collect()
