"""Measure delayed passage times after reproducing both recorded ten-second camera choices."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from collect_commitment_returns import observe
from PIL import Image
from playwright.sync_api import sync_playwright

# The original two collections have disjoint traffic assignments.
ASSIGNMENTS = {
    "onboard camera exploration": (
        (17011, 19913, 23203, 26003),
        (28607, 31469),
        (34403, 37813),
    ),
    "native D1": ((93113, 95003, 97007, 99013), (101009, 103001), (105019, 107021)),
}
REPLAY = """rows=>{
 for(const q of rows){
  const c=q.command,expected=q.state||q;
  if(q.observationFrame!==undefined)rec.observe();
  const {info:i}=rec.trialStep(c);rec.takeTrainingInstruments();
  const hits=[i.collisions,i.contacts.contacts,i.contacts.peopleHit,Number(i.disabled),Number(i.motion!=='road'),i.signalCrossings.filter(a=>a.aspect==='red').length];
  if(i.frame!==expected.frame||Math.abs(i.odometerM-expected.odometerM)>0.00001||Math.abs(i.remainingM-expected.remainingM)>0.00001||hits.some((n,k)=>n!==expected.incidents[k]))return {frame:i.frame,expected:expected.frame,hits,reason:'Recorded instrument, traffic or navigation outcome changed'};
 }return null;
}"""


def clean(q):
    return bool(
        not q.get("invalid")
        and not any(
            q.get(k) for k in ("off", "collisions", "contacts", "red", "disabled")
        )
        and (q.get("frames") == 10800 or q.get("atGoal"))
    )


def times(q):
    if not clean(q):
        raise ValueError("Uncertified continuation")
    return {q["firstMark"] + 25 * i: float(v) for i, v in enumerate(q["milestones"])}


def comparison(arms):
    if "yield" not in arms or len(arms) != 2:
        return None
    other = next(n for n in arms if n != "yield")
    if not all(clean(a) for a in arms.values()):
        return None
    wait, go = arms["yield"], arms[other]
    a, b = times(wait), times(go)
    begin = max(wait["firstMark"], go["firstMark"])
    # Only locations beyond *both* true ten-second endpoints count. The
    # restricted 180-second clock applies equally if one car never arrives.
    keys = sorted(z for z in a.keys() | b.keys() if z >= begin)
    later = keys[len(keys) // 2 :]
    sec = (
        statistics.median(a.get(k, 180.0) - b.get(k, 180.0) for k in later)
        if len(keys) >= 2
        else 0.0
    )
    return {
        "forward": other,
        "commonDistanceOrCensoredMarks": len(later),
        "timeSavedS": sec,
        "finalDistanceChangeM": go["endStationM"] - wait["endStationM"],
        "bothAtGoal": bool(go.get("atGoal") and wait.get("atGoal")),
    }


def episode(pg, episode_dir, dest, limit):
    meta = json.loads((episode_dir / "episode.json").read_text())
    seed = meta["seed"]
    section = meta["section"]
    cohort = meta["origin"]
    if (
        seed == 61583
        or seed not in {s for group in ASSIGNMENTS[cohort] for s in group}
        or meta["horizonTicks"] != 50
    ):
        raise ValueError("Unregistered decision source")
    tape = json.loads((episode_dir / "controls.json").read_text())
    cursor = 0
    pg.evaluate("v=>rec.resetTrial(v)", {"seed": seed, "station": meta["site"]})
    for tick in meta["cases"][:limit]:
        case = episode_dir / f"{tick:03}"
        q = json.loads((case / "choice.json").read_text())
        traces = json.loads((case / "trials.json").read_text())
        target = dest / episode_dir.name / case.name / "tail.json"
        error = pg.evaluate(REPLAY, tape[cursor:tick])
        if error:
            raise ValueError(f"Prefix did not reproduce {episode_dir.name} {error}")
        cursor = tick
        if target.is_file():
            continue
        if (
            q["frame"] != tick * 12
            or q["seed"] != seed
            or q["section"] != section
            or set(q["menu"]) != set(traces)
        ):
            raise ValueError("Mismatched original decision")
        target.parent.mkdir(parents=True, exist_ok=True)
        res = {
            "seed": seed,
            "section": section,
            "frame": q["frame"],
            "sourcePolicy": cohort,
            "cameraSHA256": q["cameraSHA256"],
            "pixels": q["pixels"],
            "matched": False,
        }
        if any(a["ticks"] != 50 or any(a["incidents"]) for a in traces.values()):
            res["reason"] = "An original short action was incomplete or unsafe"
        else:
            rgb, _ = observe(pg)
            if hashlib.sha256(rgb).hexdigest() != q["cameraSHA256"]:
                res["reason"] = "Source camera differs"
                res["actualCameraSHA256"] = hashlib.sha256(rgb).hexdigest()
            else:
                with Image.open(case / "choice.png") as im:
                    if hashlib.sha256(im.tobytes()).hexdigest() != q["pixels"]:
                        raise ValueError("Corrupt source model montage")
                snap = pg.evaluate("rec.saveTrainingView()")
                arms = {}
                before = pg.evaluate("rec.trialState()")
                try:
                    for name in list(traces) + list(reversed(traces)):
                        pg.evaluate("i=>rec.restoreTrainingView(i)", snap)
                        if pg.evaluate("rec.trialState()") != before:
                            raise ValueError("Physical fork was not restored")
                        err = pg.evaluate(REPLAY, traces[name]["trace"])
                        if err:
                            res["reason"] = err
                            break
                        arm = pg.evaluate("rec.continueTrainingLane()")
                        if name in arms and arms[name] != arm:
                            raise ValueError("Order changed the delayed outcome")
                        arms[name] = arm
                    else:
                        res.update(
                            matched=True,
                            arms=arms,
                            outcome=comparison(arms),
                            clockSecondsAfterDecision=190,
                        )
                finally:
                    pg.evaluate(
                        "i=>{rec.restoreTrainingView(i);rec.releaseTrainingView(i)}",
                        snap,
                    )
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(res) + "\n")
        tmp.replace(target)
        print(
            seed,
            section,
            tick,
            res["matched"],
            res.get("reason"),
            res.get("outcome"),
            flush=True,
        )

    if error := pg.evaluate(REPLAY, tape[cursor:]):
        raise ValueError(f"Remaining physical prefix changed: {error}")


def run(url, source, dest, max_cases_per_episode, cold_start_before):
    if not 1 <= max_cases_per_episode <= 5:
        raise ValueError("Invalid independent case limit")
    folders = sorted(
        source.glob("*/episode.json"),
        key=lambda f: tuple(map(int, f.parent.name.split("-"))),
    )
    with sync_playwright() as pw:
        b = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = b.new_page(viewport={"width": 1600, "height": 900})
            pg.route(
                "**/future-passage",
                lambda r: r.fulfill(content_type="text/html", body="<canvas></canvas>"),
            )
            target_url = url.rstrip("/") + "/future-passage"
            pg.goto(target_url)
            pg.evaluate(
                """async()=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:17011})}"""
            )
            for f in folders:
                if f.parent.name in cold_start_before:
                    pg.goto(target_url)
                    pg.evaluate(
                        """async()=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:17011})}"""
                    )
                episode(pg, f.parent, dest, max_cases_per_episode)
        finally:
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--url", required=True)
    p.add_argument("--max-cases-per-episode", type=int, default=2)
    p.add_argument(
        "--cold-start-before",
        nargs="*",
        default=[],
        help="Episode identifiers that began a new source browser process",
    )
    run(**vars(p.parse_args()))
