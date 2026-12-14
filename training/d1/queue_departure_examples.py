"""Pair close windshield tracks with an independently replayed leader before and after departure."""

import argparse, base64, gzip, hashlib, io, json, math
from pathlib import Path
import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_plan_archive import reuse_complete
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS
from teacher_queue_returns import sha
from drivers.local_vision.queue_departure import QueueCamera

STEP = """items=>items.map(([fr,c,odo,photo,validate,pose])=>{
 const camera=photo?rec.observe():null,bus=camera?camera.samples:rec.takeTrainingInstruments();
 const label=pose?rec.trainingTrafficPose():null;
 const {info:i}=rec.trialStep(c);
 if(!bus.length||label&&label.frame!==fr||i.frame!==fr+12||Math.abs(i.odometerM-odo)>1e-6||
    i.collisions||i.contacts.contacts||i.contacts.peopleHit||i.motion!=='road'||i.disabled||
    i.signalCrossings.some(q=>q.aspect==='red'))throw Error('Independent tape changed');
 return [label,validate?camera.jpeg:null,validate?bus:null];
})"""


def motion(poses, fr):
    pose = poses[fr]
    ex, ez, angle = pose["observer"]
    sn, cs = math.sin(angle), math.cos(angle)

    def coord(a):
        dx, dz = a[2] - ex, a[3] - ez
        return sn * dz - cs * dx, sn * dx + cs * dz

    lead = []
    for a in pose["actors"]:
        x, z = coord(a)
        yaw = a[4] - angle
        c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
        w, l = (c * a[5] + s * a[6]) * 0.5, (c * a[6] + s * a[5]) * 0.5
        if z + l > 0 and abs(x) < 1.18 + w:
            lead.append((z - l - 2.33, a, z))
    if not lead:
        return 0.0, 0.0, False
    gap, a, z = min(lead, key=lambda d: d[0])
    if (
        a[1] not in ("car", "truck", "bus", "van")
        or math.cos(a[4] - angle) < 0.94
        or not 0.1 < gap < 9
    ):
        return 0.0, gap, False
    vals = []
    for off in (-24, 24, 60, 96):
        b = next((b for b in poses[fr + off]["actors"] if b[0] == a[0]), None)
        if not b:
            return 0.0, gap, False
        vals.append((coord(b)[1] - z) / (off / 60))
    return min(vals), gap, True


def collect(root, src, out, seed, url):
    if seed not in SEEDS or not reuse_complete(src, root, seed, None, True):
        raise ValueError("Require a registered fully replayed independent trip")
    tape = src / f"{seed}-source.jsonl"
    with tape.open() as f:
        rows = [
            (r["frame"], r["command"], r["odo"], r["bus"])
            for l in f
            if (r := json.loads(l))
        ]
    cam = QueueCamera()
    samples = {}
    photos = set()
    with gzip.open(root / str(seed) / "camera-choices.jsonl.gz", "rt") as f:
        for line in f:
            q = json.loads(line)
            fr = q["frame"]
            k = fr // 12
            o = q["observation"]
            photos.add(fr)
            if fr != rows[k][0] or q["seed"] != seed:
                raise ValueError("Visual frames differ")
            x = cam.observe(fr / 60, o["vehicle"], o["vision"])
            if x is None or k < 2 or k + 9 >= len(rows):
                continue
            s = q["state"]
            stop = any(p.get("reason") == "standing queue" for p in q["scene"]["plans"])
            eligible = bool(
                stop
                and list(s["feasiblePaths"]) == ["yield"]
                and not s["road"]["constraint"]
                and not s["road"]["occludedSides"]
                and s["road"]["signalForOurApproach"] not in ("red", "amber")
                and not s["road"]["visibleCrosswalk"]
                and not o["surround"]["cornerHazard"]
            )
            samples[fr] = (x, eligible, q["pixels"], q["image"])
    wanted = {f + off for f in samples for off in (-24, 0, 24, 60, 96)}
    poses = {}
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = browser.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/queue-sensors",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/queue-sensors")
            pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0});}""",
                seed,
            )
            for start in range(0, len(rows) - 1, 48):
                items = [
                    [fr, c, rows[k + 1][2], fr in photos, fr in samples, fr in wanted]
                    for k in range(start, min(len(rows) - 1, start + 48))
                    for fr, c, _, _ in [rows[k]]
                ]
                for (fr, *_), (pose, buf, bus) in zip(
                    items, pg.evaluate(STEP, items), strict=True
                ):
                    if pose:
                        poses[fr] = pose
                    if buf:
                        x, eligible, h, name = samples[fr]
                        with (
                            Image.open(root / str(seed) / name) as im,
                            Image.open(io.BytesIO(base64.b64decode(buf))) as mosaic,
                        ):
                            if (
                                not equal_bus(rows[fr // 12][3], bus)
                                or hashlib.sha256(
                                    im.convert("RGB").tobytes()
                                ).hexdigest()
                                != h
                                or im.crop((0, 48, 624, 312)).convert("RGB").tobytes()
                                != mosaic.convert("RGB")
                                .resize((624, 264), Image.Resampling.BILINEAR)
                                .tobytes()
                            ):
                                raise ValueError(
                                    f"Changed photo or wheel history at {fr}"
                                )
        finally:
            browser.close()
    if set(poses) != wanted:
        raise ValueError("Missing measured traffic")
    X = []
    Y = []
    for fr, (x, eligible, h, name) in samples.items():
        speed, gap, matched = motion(poses, fr)
        X.append(x)
        Y.append([fr, speed, gap, matched, eligible])
    z = np.array(Y, dtype="f8")
    dest = out / f"{seed}.npz"
    np.savez_compressed(dest, x=X, y=z, source=sha(tape))
    print(
        seed,
        len(z),
        int(z[:, 4].sum()),
        int(((z[:, 1] > 0.35) & (z[:, 4] > 0)).sum()),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "src", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", required=True)
    collect(**vars(ap.parse_args()))
