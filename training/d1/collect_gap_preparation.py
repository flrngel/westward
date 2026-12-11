"""Test slow-lane preparation on real camera-selected independent traffic, with exact renderer replay."""

import argparse, gzip, hashlib, io, json
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_plan_archive import reuse_complete
from camera_prehistory import CameraHistory
from collect_commitment_returns import observe
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS
from long_queue_targets import RENDERED_REPLAY
from teacher_queue_returns import sha


def select(q):
    s = q["state"]
    sc = q["scene"]
    v = s["vehicle"]["wheelSpeedMps"]
    gap = s["temporal"]["frontGapM"]
    if (
        q["changing"]
        or not 1 < v < 14
        or not gap
        or gap >= 35
        or sc["laneOffsetFromItineraryM"] != 0
        or s["road"]["signalForOurApproach"] in ("red", "amber")
        or s["road"]["plannedStopLineAheadM"] is not None
        or s["road"]["visibleCrosswalk"]
        or (s["navigation"]["nextTurn"] or {}).get("distanceM", 999) < 65
    ):
        return []
    motor = lambda a: (
        a["kind"] in ("car", "truck", "bus")
        and not a.get("cycleAmbiguous")
        and a["ageS"] <= 0.21
    )
    if not any(
        motor(a) and a["relation"] == "ahead in lane" and abs(a["at"][0]) < 1.65
        for a in sc["actors"]
    ):
        return []
    lane = next(
        (x for x in sc["map"]["laneOptions"] if x["range"][0] <= 0 < x["range"][1]), {}
    )
    out = []
    for side in lane.get("shifts", []):
        potential = []
        for a in sc["actors"]:
            ex = a.get("trackEvidence") or {}
            vel = ex.get("motionMps")
            if (
                motor(a)
                and 1.9 < side * a["at"][0] < 5.4
                and -18 < a["at"][1] < 12
                and ex.get("observedForS", 0) >= 0.4
                and vel
                and vel[1] > 0.65
                and abs(vel[0]) < 3
            ):
                potential.append([a["at"], vel])
        if potential:
            out.append((side, potential))
    return out


def run(cams, tapes, out, seed, url):
    if seed not in SEEDS or not reuse_complete(tapes, cams, seed, None, True):
        raise ValueError("Independent full trip required")
    history = CameraHistory()
    photos = set()
    bins = {}
    for l in gzip.open(cams / str(seed) / "camera-choices.jsonl.gz", "rt"):
        q = json.loads(l)
        f = q["frame"]
        photos.add(f)
        if history.add(f) < 5:
            continue
        for side, tracks in select(q):
            k = f // 720
            rank = hashlib.sha256(f"{seed}/{f}/{side}".encode()).hexdigest()
            job = dict(
                seed=seed,
                frame=f,
                side=side,
                tracks=tracks,
                pixels=q["pixels"],
                image=q["image"],
                station=q["observation"]["routeEstimate"]["stationM"],
            )
            if k not in bins or rank < bins[k][0]:
                bins[k] = (rank, job)
    jobs = sorted((v for _, v in sorted(bins.values())[:12]), key=lambda x: x["frame"])
    out.mkdir(exist_ok=True, parents=True)
    folder = out / str(seed)
    folder.mkdir(exist_ok=True)
    (folder / "jobs.json").write_text(json.dumps(jobs, indent=2))
    src = tapes / f"{seed}-source.jsonl"
    rows = [
        (r["frame"], r["command"], r["bus"], r["odo"])
        for l in src.open()
        if (r := json.loads(l))
    ]
    results = []
    if jobs:
        with sync_playwright() as pw:
            b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
            try:
                pg = b.new_page(viewport={"width": 1600, "height": 900})
                pg.route(
                    "**/gap-label",
                    lambda r: r.fulfill(
                        content_type="text/html", body="<canvas></canvas>"
                    ),
                )
                pg.goto(url.rstrip("/") + "/gap-label")
                pg.evaluate(
                    """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",
                    seed,
                )
                current = 0
                consumed = -1
                for ix, job in enumerate(jobs):
                    fr = job["frame"]
                    idx = fr // 12
                    while current < idx:
                        end = min(current + 90, idx)
                        pg.evaluate(
                            RENDERED_REPLAY,
                            [
                                [
                                    rows[k][0],
                                    rows[k][1],
                                    rows[k + 1][3],
                                    rows[k][0] in photos and rows[k][0] != consumed,
                                ]
                                for k in range(current, end)
                            ],
                        )
                        current = end
                    rgb, bus = observe(pg)
                    consumed = fr
                    with (
                        Image.open(cams / str(seed) / job["image"]) as im,
                        Image.open(io.BytesIO(rgb)) as mosaic,
                    ):
                        if (
                            not equal_bus(rows[idx][2], bus)
                            or hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                            != job["pixels"]
                            or im.crop((0, 48, 624, 312)).convert("RGB").tobytes()
                            != mosaic.convert("RGB")
                            .resize((624, 264), Image.Resampling.BILINEAR)
                            .tobytes()
                        ):
                            raise ValueError("Gap fork differs from the actual camera")
                    u = pg.evaluate(
                        "j=>rec.measureGapPreparation(j)", dict(job, repeat=ix == 0)
                    )
                    results.append(u)
                    (folder / f"{fr}.json").write_text(json.dumps(u, allow_nan=False))
            finally:
                b.close()
    rep = dict(
        seed=seed,
        source=sha(src),
        selected=len(jobs),
        measured=sum("arms" in r for r in results),
        won=sum(bool(r.get("wins")) for r in results),
        excluded=[r.get("excluded") for r in results if "excluded" in r],
    )
    (folder / "report.json").write_text(json.dumps(rep, indent=2))
    print(rep, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("cams", "tapes", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", required=True)
    run(**vars(ap.parse_args()))
