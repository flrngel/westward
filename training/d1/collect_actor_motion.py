"""Collect detached actor motion at verified camera exposures on an independent teacher drive."""

import base64
import argparse, hashlib, itertools, json
from pathlib import Path
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS
from demonstrated_lanes import coverage
from playwright.sync_api import sync_playwright

BLOCK = """async items=>{
 const out=[];
 for(const [frame,command,photo,hash,pose,save] of items){
   const packet=photo?rec.observe():null;
   const bus=packet?packet.samples:rec.takeTrainingInstruments();
   const expected=pose?rec.trainingTrafficPose():null;
   let sha=null;
   if(hash){
     const bytes=Uint8Array.from(atob(packet.jpeg),c=>c.charCodeAt(0));
     sha=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
   }
   const {info:i}=rec.trialStep(command);
   out.push({bus,sha,expected,jpeg:save?packet.jpeg:null,frame:i.frame,odo:i.odometerM,bad:i.disabled||i.collisions||i.contacts.contacts||i.motion!=='road'||i.signalCrossings.some(a=>a.aspect==='red')});
 }
 return out;
}"""


def run(page, corpus, seed, out, limit_seconds, save_frames=()):
    if seed not in SEEDS:
        raise ValueError("Unregistered traffic")
    c = corpus / f"camera-{seed}"
    m = json.loads((c / "summary.json").read_text())
    receipt = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
    tape = corpus / f"{seed}-source.jsonl"
    with tape.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if (
        not m["teacherOnly"]
        or not m["measuredMotionEnvelope"]
        or not receipt["reachedGoal"]
        or receipt["incident"]
        or sha != m["sourceTapeSHA256"]
        or sha != receipt["sourceTapeSHA256"]
    ):
        raise ValueError("Different or incomplete teacher source")
    ticks = m["stats"]["ticks"]
    mask, schedule = coverage(tape, ticks, True)
    if m["coverage"]["tickMaskSHA256"] != schedule["tickMaskSHA256"]:
        raise ValueError("Different camera schedule")
    e = {
        q["frame"]: q["cameraSHA256"]
        for l in (c / "envelope.jsonl").open()
        if (q := json.loads(l))
    }
    if len(e) != m["stats"]["motion envelopes"]:
        raise ValueError("Missing camera exposure")
    n = min(ticks, limit_seconds * 5) if limit_seconds else ticks
    e = {f: h for f, h in e.items() if f + 180 < 12 * n}
    if not set(save_frames) <= set(e):
        raise ValueError("Requested source image has no verified camera exposure")
    wanted = {k for f in e for k in range(f, f + 181, 12)}
    out.mkdir(exist_ok=True, parents=True)
    page.evaluate("seed=>rec.resetTrial({seed,station:0})", seed)
    count = frames = 0
    last = 0.0
    path = out / f"poses-{seed}.jsonl"
    with tape.open() as src, path.with_suffix(".partial").open("w") as target:
        for ls in itertools.batched(itertools.islice(src, n), 48):
            items = [json.loads(l) for l in ls]
            v = [
                [
                    i["frame"],
                    i["command"],
                    bool(mask[i["frame"] // 12]),
                    i["frame"] in e,
                    i["frame"] in wanted,
                    i["frame"] in save_frames,
                ]
                for i in items
            ]
            for i, r in zip(items, page.evaluate(BLOCK, v), strict=True):
                f = i["frame"]
                if (
                    f != frames * 12
                    or r["frame"] != f + 12
                    or abs(i["odo"] - last) > 1e-5
                    or r["bad"]
                    or not equal_bus(i["bus"], r["bus"])
                ):
                    raise ValueError(
                        f"Different physical teacher exposure at frame {f}"
                    )
                if f in e:
                    if r["sha"] != e[f]:
                        raise ValueError(f"Different camera exposure at {f}")
                    if f in save_frames:
                        image = base64.b64decode(r["jpeg"])
                        assert hashlib.sha256(image).hexdigest() == e[f]
                        (out / f"{seed}-{f}.jpg").write_bytes(image)
                    count += 1
                if f in wanted:
                    if r["expected"]["frame"] != f:
                        raise ValueError("Wrong actor time")
                    target.write(json.dumps(r["expected"]) + "\n")
                last = r["odo"]
                frames += 1
    if len(e) != count or frames != n:
        raise ValueError("Incomplete selected physical observations")
    path.with_suffix(".partial").replace(path)
    card = {
        "seed": seed,
        "frames": frames * 12,
        "photosVerified": count,
        "poseFrames": len(wanted),
        "sourceSHA256": sha,
        "complete": n == ticks,
    }
    (out / f"poses-{seed}.json").write_text(json.dumps(card) + "\n")
    print(card, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--limit-seconds", type=int)
    p.add_argument("--save-frames", type=int, nargs="+", default=[])
    a = p.parse_args()
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            page = b.new_page(viewport={"width": 1600, "height": 900})
            page.route(
                "**/detached-motion",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            page.goto(a.url.rstrip("/") + "/detached-motion")
            page.evaluate(
                "async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}",
                a.seed,
            )
            run(page, a.corpus, a.seed, a.out, a.limit_seconds, a.save_frames)
        finally:
            b.close()
