"""Attach the checked motion option to real archived camera decisions and register causal forks."""

import argparse, copy, json
from pathlib import Path
from zipfile import ZipFile
from build import view
from drivers.local_vision.learned_preview import describe


def build(archive, review, out):
    media = out / "media"
    media.mkdir(parents=True, exist_ok=True)
    jobs = []
    for seed in (8421, 17389, 29443):
        rr = [json.loads(l) for l in (review / f"{seed}.jsonl").open()]
        called = set()
        segs = json.loads((archive / str(seed) / "sections.json").read_text())[
            "segments"
        ]
        keys = {(z["section"], z["frame"]) for z in rr}
        for ix, g in enumerate(segs):
            ends = [f for sc, f in keys if sc == ix]
            if not ends:
                continue
            for l in (archive / g["directory"] / "drive.jsonl").open():
                z = json.loads(l)
                fr = z["observationFrame"]
                if fr > max(ends):
                    break
                if (
                    (ix, fr) in keys
                    and "maneuver" in z["modelQuery"]
                    and z["decisionInterval"]["modelCalled"]
                ):
                    called.add((ix, fr))
        groups = {}
        last = {}
        for r in rr:
            sec = r["section"]
            f = r["frame"]
            if (sec, f) not in called or f - last.get(sec, -10000) < 180:
                continue
            last[sec] = f
            groups.setdefault(sec, []).append(r)
        # Prespecified section round robin without using either arm's future.
        order = sorted(
            (i, sec, r) for sec, rows in groups.items() for i, r in enumerate(rows)
        )
        picked = {
            (sec, r["frame"]): r for _, sec, r in order[: (45 if seed == 8421 else 26)]
        }
        secs = json.loads((archive / str(seed) / "sections.json").read_text())[
            "segments"
        ]
        for sec, seg in enumerate(secs):
            wanted = {k[1]: v for k, v in picked.items() if k[0] == sec}
            if not wanted:
                continue
            src = archive / seg["directory"]
            pending = []
            with ZipFile(src / "drive.inputs.zip") as z:
                for l in (src / "drive.jsonl").open():
                    row = json.loads(l)
                    f = row["observationFrame"]
                    if f > max(wanted) + 96:
                        break
                    cand = wanted.get(f)
                    if cand is not None:
                        base = row["decisionInterval"]["maneuver"]
                        state = copy.deepcopy(row["modelInput"])
                        menu = state["feasiblePaths"]
                        if (
                            base not in menu
                            or base
                            in (
                                "change_left",
                                "change_right",
                                "back_off",
                                "abort_change",
                                "clear_rear",
                            )
                            or row["decisionInterval"]["authority"]
                            not in ("model", "guard")
                            or row["operator"]["contacts"]["contacts"]
                        ):
                            continue
                        if (
                            cand["camera"] != row["inputSHA256"]
                            or row["command"] != cand["original"]
                        ):
                            raise ValueError("Different original controls")
                        rgb = z.read(f"{f:07}.jpg")
                        im = view(row, rgb)
                        img = f"{seed}-{sec}-{f}.png"
                        (media / img).write_bytes(im)
                        query = copy.deepcopy(row["modelQuery"])
                        describe(state, query, cand["new"])
                        state["temporal"]["trigger"] = "paths changed"
                        item = dict(
                            seed=seed,
                            section=sec,
                            frame=f,
                            state=state,
                            query=query,
                            menu=list(menu),
                            pixels=row["modelViewSHA256"],
                            image=img,
                        )
                        (media / f"{seed}-{sec}-{f}.json").write_text(json.dumps(item))
                        n = "yield" if base == "yield" else "reference"
                        pending.append(
                            dict(
                                type="learned_lane_preview",
                                seed=seed,
                                section=sec,
                                frame=f,
                                exposureSHA256=cand["camera"],
                                pixels=item["pixels"],
                                station=row["observation"]["routeEstimate"]["stationM"],
                                referenceName=base,
                                actions={n: row["command"], "track_lane": cand["cmd"]},
                                wanted={
                                    n: menu[base]["targetMph"] * 0.44704,
                                    "track_lane": cand["new"]["targetMps"],
                                },
                                tape=[],
                                odo=[],
                            )
                        )
                    for j in pending.copy():
                        j["tape"].append(row["command"])
                        j["odo"].append(row["operator"]["odometerM"])
                        if len(j["odo"]) == 8:
                            jobs.append(j)
                            pending.remove(j)
    (out / "jobs.json").write_text(json.dumps(jobs))
    print(len(jobs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "review", "out"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
