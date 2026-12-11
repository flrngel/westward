"""Measure two-minute lane decisions at camera-checked opportunities on independent commutes."""

import argparse, gzip, hashlib, io, json
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_plan_archive import reuse_complete
from camera_prehistory import CameraHistory
from camera_tape_replay import RENDERED_REPLAY
from collect_commitment_returns import observe
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS
from drivers.local_vision.lane_decisions import actions
from teacher_queue_returns import sha


def candidates(cams, seed):
    d = cams / str(seed)
    photos = set()
    history = CameraHistory()
    bins = {}
    for l in gzip.open(d / "camera-choices.jsonl.gz", "rt"):
        q = json.loads(l)
        fr = q["frame"]
        photos.add(fr)
        s = q["state"]
        past = history.add(fr)
        if (
            past < 5
            or q["changing"]
            or not s["temporal"]["trigger"]
            or s["vehicle"]["gear"] != "D"
            or abs(q["scene"]["laneOffsetFromItineraryM"]) > 0.1
        ):
            continue
        names = list(s["feasiblePaths"])
        through, shifts = actions(names, s)
        if not shifts or not through:
            continue
        k = fr // 600
        if k in bins:
            continue
        opts = {p["name"]: p for p in q["scene"]["plans"] if p["allowed"]}
        if not all(opts[n]["targetLaneSide"] in (-1, 1) for n in shifts):
            continue
        bins[k] = dict(
            seed=seed,
            frame=fr,
            section=fr // 5400,
            station=q["observation"]["routeEstimate"]["stationM"],
            choices={n: opts[n]["targetLaneSide"] for n in shifts},
            state=s,
            query=q["query"],
            menu=names,
            pixels=q["pixels"],
            image=str(Path(str(seed)) / q["image"]),
        )
    rank = lambda kv: hashlib.sha256(f"{seed}/{kv[0]}".encode()).digest()
    return photos, sorted(
        [v for k, v in sorted(bins.items(), key=rank)[:60]], key=lambda q: q["frame"]
    )


def result(row):
    end = row.get("end", {})
    phase = row.get("phase") or {}
    incident = any(
        bool(z.get(a))
        for z in (end, phase)
        for a in ("collisions", "contacts", "red", "off", "disabled")
    )
    return dict(
        valid=bool(row["ok"]) and not incident,
        incident=incident,
        mid=row["mid"],
        end=row["endM"],
    )


def run(cams, tapes, out, seed, url, seconds=None, *, returning=False, temporal=False):
    if seed not in SEEDS or not reuse_complete(
        tapes, cams, seed, seconds, True, clock="continuous-60hz-v1", inspect_lanes=True
    ):
        raise ValueError("Different or incomplete sensor archive")
    folder = out / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    if temporal:
        from temporal_lane_samples import candidates as timed
        photos, jobs = timed(cams, seed, returning)
    elif returning:
        from early_return_cases import return_candidates
        photos, jobs = return_candidates(cams, seed)
    else:
        photos, jobs = candidates(cams, seed)
    src = tapes / f"{seed}-source.jsonl"
    rows = [
        (r["frame"], r["command"], r["bus"], r["odo"])
        for l in src.open()
        if (r := json.loads(l))
    ]
    accepted = []
    exclusions = {}
    comparisons = []
    if jobs:
        with sync_playwright() as pw:
            b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
            try:
                pg = b.new_page(viewport={"width": 1600, "height": 900})
                pg.route(
                    "**/checked-lane-outcomes",
                    lambda r: r.fulfill(
                        content_type="text/html", body="<canvas></canvas>"
                    ),
                )
                pg.goto(url.rstrip("/") + "/checked-lane-outcomes")
                pg.evaluate(
                    """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",
                    seed,
                )
                current = 0
                consumed = -1
                for j in jobs:
                    fr = j["frame"]
                    idx = fr // 12
                    while current < idx:
                        e = min(current + 80, idx)
                        pg.evaluate(
                            RENDERED_REPLAY,
                            [
                                [
                                    rows[k][0],
                                    rows[k][1],
                                    rows[k + 1][3],
                                    rows[k][0] in photos and rows[k][0] != consumed,
                                ]
                                for k in range(current, e)
                            ],
                        )
                        current = e
                    rgb, bus = observe(pg)
                    consumed = fr
                    with (
                        Image.open(cams / j["image"]) as im,
                        Image.open(io.BytesIO(rgb)) as mosaic,
                    ):
                        if (
                            not equal_bus(bus, rows[idx][2])
                            or hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                            != j["pixels"]
                        ):
                            raise ValueError("Source wheel or D1 pixels changed")
                        if (
                            im.crop((0, 48, 624, 312)).convert("RGB").tobytes()
                            != mosaic.convert("RGB")
                            .resize((624, 264), Image.Resampling.BILINEAR)
                            .tobytes()
                        ):
                            exclusions[fr] = "Camera replay did not match original RGB"
                            continue
                    arms = {}
                    raw = {}
                    for n, side in j["choices"].items():
                        q = pg.evaluate(
                            "j=>rec.measureLaneReturn(j)" if returning else "j=>rec.measureGapPreparation(j)",
                            dict(
                                seed=seed,
                                frame=fr,
                                side=side,
                                station=j["station"],
                                study="checkedLane",
                            ),
                        )
                        raw[n] = q
                        if q.get("excluded"):
                            exclusions[fr] = q["excluded"]
                            break
                        if not q["repeated"] or q["frame"] != fr or q["side"] != side:
                            raise ValueError("Unverified physical arms")
                        keep = result(q["arms"]["stay"])
                        shift = result(q["arms"]["shift"])
                        d = None
                        if keep["valid"] and shift["valid"]:
                            d1 = shift["mid"] - keep["mid"]
                            d2 = shift["end"] - keep["end"]
                            # Opposite-signed short and long returns are not a reliable passing advantage.
                            d = (
                                min(d1, d2)
                                if min(d1, d2) > 0
                                else max(d1, d2)
                                if max(d1, d2) < 0
                                else 0.0
                            )
                        arms[n] = dict(keep=keep, shift=shift, delta=d)
                    comparisons.append(dict(frame=fr, returns=raw))
                    if len(arms) == len(j["choices"]) and fr not in exclusions:
                        accepted.append(
                            dict(
                                input={
                                    k: j[k]
                                    for k in (
                                        "seed",
                                        "frame",
                                        "section",
                                        "state",
                                        "query",
                                        "menu",
                                        "pixels",
                                        "image",
                                    )
                                },
                                target=dict(arms=arms),
                            )
                        )
            finally:
                b.close()
    path = folder / "cases.jsonl"
    path.write_text("".join(json.dumps(x, allow_nan=False) + "\n" for x in accepted))
    (folder / "returns.json").write_text(json.dumps(comparisons, allow_nan=False))
    rep = dict(
        seed=seed,
        partial=seconds is not None,
        returning=returning,
        temporal=temporal,
        source=sha(src),
        cases=sha(path),
        selected=len(jobs),
        matched=len(accepted),
        excluded=exclusions,
        positive=sum(
            p["delta"] is not None and p["delta"] > 6
            for r in accepted
            for p in r["target"]["arms"].values()
        ),
        negative=sum(
            p["delta"] is not None and p["delta"] < -6
            for r in accepted
            for p in r["target"]["arms"].values()
        ),
    )
    (folder / "receipt.json").write_text(json.dumps(rep, indent=2))
    print(
        seed,
        rep["selected"],
        rep["matched"],
        rep["positive"],
        rep["negative"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("cams", "tapes", "out"):
        p.add_argument(n, type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--seconds", type=int)
    p.add_argument("--returning", action="store_true")
    p.add_argument("--temporal", action="store_true")
    run(**vars(p.parse_args()))
