"""Collect 90-second paired outcomes at slow, visually confirmed queues on independent teacher commutes."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright
from demonstrated_lanes import coverage
from demonstration_seeds import SEEDS
from drivers.local_vision.action_values import NAMES, observed_green_queue

STEP = """async arr=>{
 const reports=[];
 for(const v of arr){
  const obs=v.photo?rec.observe():null;
  const bus=obs?obs.samples:rec.takeTrainingInstruments();
  if(bus.length!==v.bus.length||bus.some((b,i)=>Object.keys(b).length!==Object.keys(v.bus[i]).length||
     Object.entries(b).some(([k,x])=>typeof x==='number'?Math.abs(x-v.bus[i][k])>2e-7:x!==v.bus[i][k])))
    throw Error('Changed wheel bus at '+v.frame);
  if(v.job){
    const bytes=Uint8Array.from(atob(obs.jpeg),c=>c.charCodeAt(0));
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
    if(hash!==v.job.exposureSHA256)throw Error('Different camera pixels at '+v.frame);
    reports.push({job:v.job,exposureSHA256:hash,modelViewSHA256:v.job.pixels,runs:await rec.measureTeacherWait(v.job)});
  }
  const {info}=rec.trialStep(v.command);
  if(info.frame!==v.frame+12||Math.abs(info.odometerM-v.after)>1e-6||info.collisions||info.contacts.contacts||info.contacts.peopleHit||
     info.disabled||info.motion!=='road'||info.signalCrossings.some(e=>e.aspect==='red'))throw Error('Changed original drive at '+v.frame);
 }
 return reports;
}"""


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def add_decision(r, seed, src, mask, jobs, corpus, media):
    fr = r["frame"]
    k = fr // 12
    s = r["state"]
    dec = r.get("decision")
    if (
        not dec
        or not observed_green_queue(s)
        or not mask[k]
        or fr % 12
        or (jobs and fr - max(jobs) < 120)
    ):
        return
    options = {p["name"]: p for p in r["options"] if p["name"] in NAMES}
    if "yield" not in options:
        return
    baseline = options["yield"]["control"]
    valid = [
        p
        for name, p in options.items()
        if name != "yield"
        and p["timed"][-1][2] > 0.7
        and max(abs(p["control"][a] - baseline[a]) for a in ("brake", "throttle"))
        > 0.06
    ]
    if not valid:
        return
    valid.sort(key=lambda p: p["timed"][-1][2])
    keep = [options["yield"], valid[0]]
    if valid[-1]["timed"][-1][2] - valid[0]["timed"][-1][2] > 2:
        keep.append(valid[-1])
    if len(src) <= k + 8:
        return
    path = corpus / dec["image"]
    with Image.open(path) as im:
        if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest() != dec["pixels"]:
            raise ValueError("Different D1 image")
    sec = k // 450
    target = media / f"{seed}-{sec}"
    target.mkdir(exist_ok=True, parents=True)
    image = target / f"{fr}.png"
    if image.exists() or image.is_symlink():
        image.unlink()
    image.symlink_to(path.resolve())
    data = {
        "seed": seed,
        "section": sec,
        "frame": fr,
        "state": s,
        "query": dec["query"],
        "pixels": dec["pixels"],
        "menu": list(s["feasiblePaths"]),
        "image": str(image.relative_to(media)),
    }
    (target / f"{fr}.json").write_text(json.dumps(data))
    jobs[fr] = {
        "type": "teacher_wait",
        "seed": seed,
        "frame": fr,
        "section": sec,
        "station": src[k]["odo"],
        "chosen": r["selected"],
        "exposureSHA256": r["cameraSHA256"],
        "pixels": dec["pixels"],
        "tape": [q["command"] for q in src[k : k + 8]],
        "odo": [q["odo"] for q in src[k + 1 : k + 9]],
        "actions": {p["name"]: p["control"] for p in keep},
        "wanted": {p["name"]: p["targetMps"] for p in keep},
    }


def collect(corpus, out, url, seed):
    if seed not in SEEDS or seed == 61583:
        raise ValueError("Use a registered independent seed")
    folder = corpus / f"camera-{seed}"
    tape = corpus / f"{seed}-source.jsonl"
    h = json.loads((folder / "summary.json").read_text())
    end = json.loads((corpus / f"{seed}-browser-receipt.json").read_text())
    if not (
        h["teacherOnly"]
        and h["goalSeedExcluded"]
        and end["reachedGoal"]
        and not end["incident"]
        and h["sourceTapeSHA256"] == end["sourceTapeSHA256"] == sha(tape)
        and h["sampling"] == "stratified-onboard-events-v1"
    ):
        raise ValueError("Require a full verified demonstration")
    n = h["stats"]["ticks"]
    mask, plan = coverage(tape, n, focused=True)
    if plan["tickMaskSHA256"] != h["coverage"]["tickMaskSHA256"]:
        raise ValueError("Different camera schedule")
    with tape.open() as f:
        src = [json.loads(l) for l in f]
    jobs = {}
    media = out / "media"
    checks = out / "physical"
    checks.mkdir(exist_ok=True, parents=True)
    for l in (folder / "envelope.jsonl").open():
        add_decision(json.loads(l), seed, src, mask, jobs, corpus, media)
    if not jobs:
        raise ValueError("No eligible camera decisions")
    (out / f"jobs-{seed}.json").write_text(json.dumps(list(jobs.values())))
    measured = 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = browser.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/teacher-queues",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/teacher-queues")
            pg.evaluate(
                """async s=>{const {run}=await import('/scripts/nike-commute/film.js');
             window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:s});
             rec.resetTrial({seed:s,station:0})}""",
                seed,
            )
            last = max(jobs) // 12 + 1
            for j in range(0, last, 110):
                arr = [
                    {
                        "frame": k * 12,
                        "command": src[k]["command"],
                        "photo": bool(mask[k]),
                        "job": jobs.get(k * 12),
                        "after": src[k + 1]["odo"],
                        "bus": src[k]["bus"],
                    }
                    for k in range(j, min(j + 110, last))
                ]
                for row in pg.evaluate(STEP, arr):
                    z = row["job"]
                    (checks / f"{seed}-{z['section']}-{z['frame']}.json").write_text(
                        json.dumps(row)
                    )
                    measured += 1
        finally:
            browser.close()
    if measured != len(jobs):
        raise ValueError("Missing physical return")
    (out / f"verified-{seed}.json").write_text(
        json.dumps(
            {
                "jobs": measured,
                "ticks": last,
                "source": h["sourceTapeSHA256"],
                "cameraSchedule": plan["tickMaskSHA256"],
            }
        )
    )
    print(seed, measured, last, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("corpus", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    collect(**vars(p.parse_args()))
