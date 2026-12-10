"""Reapply a teacher's controls in the camera browser and form labels from its measured movement."""

import argparse
import hashlib
import json
import math
from collections import deque
from pathlib import Path

from demonstration_seeds import SEEDS
from playwright.sync_api import sync_playwright

BLOCK = """cc=>{
    const rows=[];
    for(const [frame,c] of cc){
        const bus=(frame/12)%450<125?rec.observe().samples:rec.takeTrainingInstruments();
        const w=frame%300===0 ? rec.trialState():null;
        const {info:i}=rec.trialStep(c);
        rows.push({frame,bus,source:w?.traffic.actors??null,remaining:w?.remainingM??null,command:c,
                   after:[i.frame,i.odometerM,i.remainingM,Number(i.atGoal),i.collisions,
                     i.contacts.contacts,i.contacts.peopleHit,Number(i.disabled),
                     Number(i.motion!=='road'),i.signalCrossings.filter(v=>v.aspect==='red').length]});
        if(i.atGoal||rows.at(-1).after.slice(4).some(Boolean))break;
    }return rows;
}"""


def integrate(state, bus):
    x, z, h, side = state
    for b in bus:
        yaw = math.radians(b["yawRateDegS"])
        v = b["wheelSpeedMps"]
        side += (b["lateralAccelMps2"] - v * yaw) / 60
        if abs(v) < 0.03:
            side = 0.0
        mid = h + yaw / 120
        x += (math.sin(mid) * v + math.cos(mid) * side) / 60
        z += (math.cos(mid) * v - math.sin(mid) * side) / 60
        h += yaw / 60
    return x, z, h, side


def local_motion(entry, x, z, h):
    q, (xx, zz, *_) = entry
    dx, dz = xx - x, zz - z
    return [
        dx * math.cos(h) - dz * math.sin(h),
        dx * math.sin(h) + dz * math.cos(h),
        q["bus"][-1]["wheelSpeedMps"],
    ]


def capture(pg, tape, output, seed, seconds):
    if seed not in SEEDS or seconds < 1:
        raise ValueError("Choose a demonstration seed")
    cc = [json.loads(l) for l in tape.read_text().splitlines() if l.strip()]
    it = pg.evaluate("s=>rec.resetTrial({seed:s,station:0})", seed)
    pos = (0, 0, 0, 0)
    last = None
    ring = deque()
    n = 0
    terminal = None
    target = output / f"{seed}-source.jsonl"
    output.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    with partial.open("w") as sink:
        # Always witness the terminal state, even when only a prefix is requested
        # for supervision. The final three seconds cannot supply future labels.
        for i in range(0, len(cc), 90):
            for row in pg.evaluate(BLOCK, cc[i : i + 90]):
                frame, bus = row["frame"], row["bus"]
                if (
                    frame != n * 12
                    or len(bus) != (1 if n == 0 else 12)
                    or (last and last[0] != frame)
                ):
                    raise ValueError(
                        "Incomplete chronological camera-browser instruments"
                    )
                if n:
                    pos = integrate(pos, bus)
                after = row.pop("after")
                row["remaining"] = (
                    row["remaining"]
                    if row["remaining"] is not None
                    else last[2]
                    if last
                    else it["points"][-1][0]
                )
                row["odo"] = last[1] if last else 0.0
                ring.append((row, pos))
                if len(ring) == 16:
                    a, (x, z, h, _) = ring[0]

                    a["evaluator"] = {
                        key: local_motion(ring[j], x, z, h)
                        for key, j in (("future1", 5), ("future3", 15))
                    }
                    sink.write(json.dumps(a) + "\n")
                    ring.popleft()
                n += 1
                last = after
                if after[3] or any(after[4:]):
                    terminal = after
                    break
                if after[0] != frame + 12:
                    raise ValueError("Wheel interval interrupted")
            if terminal:
                break
    # Exclude six additional seconds before a physical incident. A different
    # browser outcome cannot endorse the detached teacher's final maneuver.
    valid = max(0, n - 15 - (30 if terminal and any(terminal[4:]) else 0))
    usable = min(seconds, valid // 5)
    with partial.open() as src, target.open("w") as dest:
        for idx, line in enumerate(src):
            if idx >= usable * 5:
                break
            dest.write(line)
    partial.unlink()
    with target.open("rb") as f:
        target_digest = hashlib.file_digest(f, "sha256").hexdigest()
    receipt = {
        "seed": seed,
        "inputTapeSHA256": hashlib.sha256(tape.read_bytes()).hexdigest(),
        "sourceTapeSHA256": target_digest,
        "source": "camera browser",
        "seconds": usable,
        "actualEnd": last,
        "reachedGoal": bool(last and last[3]),
        "incident": bool(last and any(last[4:])),
        "labels": "future one and three seconds of actual wheel and IMU movement",
        "excludedIncidentTailS": 6 if terminal and any(terminal[4:]) else 0,
    }
    (output / f"{seed}-browser-receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tape", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument(
        "--seconds", type=int, default=1800, help="Maximum seconds of labels to export"
    )
    a = p.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = browser.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/browser-bus",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            pg.goto(a.url.rstrip("/") + "/browser-bus")
            pg.evaluate(
                """async s=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:s})}""",
                a.seed,
            )
            capture(pg, a.tape, a.output, a.seed, a.seconds)
        finally:
            browser.close()
