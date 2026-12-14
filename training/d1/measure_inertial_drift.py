"""Compare wheel/IMU localization against detached poses on exact, unscored instructor replays."""

import argparse, json, math
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from demonstration_seeds import SEEDS
from teacher_queue_returns import sha

BLOCK = """items=>items.map(([fr,cmd,odo])=>{
 const pose=fr%60===0?rec.trainingTrafficPose():null;
 const bus=rec.takeTrainingInstruments();
 if(!bus.length || pose&&pose.frame!==fr)throw Error('Changed observation clock');
 const {info:i}=rec.trialStep(cmd);
 if(i.frame!==fr+12||Math.abs(i.odometerM-odo)>1e-6||i.collisions||i.contacts.contacts||
 i.motion!=='road'||i.disabled||i.signalCrossings.some(q=>q.aspect==='red'))throw Error('Original physical tape changed');
 return pose?[fr,pose.observer]:null;
})"""


def collect(src, out, seed, url):
    if seed not in SEEDS:
        raise ValueError("Scored traffic is excluded")
    tape = src / f"{seed}-source.jsonl"
    card = json.loads((src / f"{seed}-browser-receipt.json").read_text())
    if (
        not card["reachedGoal"]
        or card["incident"]
        or card["sourceTapeSHA256"] != sha(tape)
    ):
        raise ValueError("Unverified trip")
    rows = [json.loads(l) for l in tape.open()]
    j = [[q["frame"], q["command"], n["odo"]] for q, n in zip(rows, rows[1:])]
    result = []
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/inertial-audit",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(url.rstrip("/") + "/inertial-audit")
            nav = pg.evaluate(
                """async seed=>{const {run}=await import('/scripts/nike-commute/film.js');
            window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});
            return rec.resetTrial({seed,station:0});}""",
                seed,
            )
            for i in range(0, len(j), 150):
                result.extend(
                    x for x in pg.evaluate(BLOCK, j[i : i + 150]) if x is not None
                )
        finally:
            b.close()
    if [z[0] for z in result] != list(range(0, j[-1][0] + 1, 60)):
        raise ValueError("Missing measured poses")
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{seed}.npz"
    fr = np.array([f for f, _ in result])
    raw = np.array([v for _, v in result])
    x, z, hd = raw[0]
    dx = raw[:, 0] - x
    dz = raw[:, 1] - z
    truth = np.stack(
        [
            -math.cos(hd) * dx + math.sin(hd) * dz,
            math.sin(hd) * dx + math.cos(hd) * dz,
            np.unwrap(hd - raw[:, 2]),
        ],
        axis=1,
    )
    np.savez_compressed(p, frames=fr, truth=truth, source=card["sourceTapeSHA256"])
    (out / f"{seed}-itinerary.json").write_text(json.dumps(nav))
    print(seed, len(fr), sha(p), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--url", required=True)
    collect(**vars(ap.parse_args()))
