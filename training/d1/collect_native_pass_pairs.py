"""Measure two-minute pass choices under native D1 continuation on independent training traffic."""
import argparse, gc, hashlib, json
from pathlib import Path
from playwright.sync_api import sync_playwright
from camera_tape_replay import RENDERED_REPLAY
from demonstration_seeds import splits
from drivers.local_vision.direct_policy import SensorPolicy
from paired_long_odometry import NoPassingChoice, arm, digest, pass_site, prefix
from teacher_queue_returns import sha


def scout_prefix(source, seed, sensor):
    import gzip
    folder = source / str(seed)
    card = json.loads((folder/"receipt.json").read_text())
    tape = folder/"scout.jsonl.gz"
    if (card["seed"] != seed or card["station"] != 0 or card["density"] != "moderate"
            or card["tape"] != sha(tape) or card["sensor"] != sha(sensor)):
        raise ValueError("Different placement or sensor calibration")
    with gzip.open(tape,"rt") as f:
        r = [json.loads(l) for l in f]
    if not r or len(r) != card["observations"] or any(v["frame"] != j*12 for j,v in enumerate(r)):
        raise ValueError("Incomplete scout observations")
    site = card["site"]
    if site is not None and (card["incident"] or site != [r[-1]["frame"], "change_left"] or site[0] < 600):
        raise ValueError("Unregistered left opportunity")
    return site, [(v["frame"],v["bus"],v["command"],v["odo"]) for v in r], {v["frame"]:v["camera"] for v in r}, card["tape"]


def collect(source, cams, parent, out, url, scout=None):
    from collect_early_lane_sites import SETTINGS
    from drivers.local_vision.inertial_calibration import WEIGHTS
    import cv2
    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    native = None
    revision = digest(parent)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", args=["--use-angle=metal"])
        try:
            pg = browser.new_page(viewport={"width": 1600, "height": 900})
            pg.route("**/native-pass-training", lambda req: req.fulfill(content_type="text/html", body="<canvas></canvas>"))
            pg.goto(url.rstrip("/") + "/native-pass-training")
            eligible = 0
            for seed in (SETTINGS["train"] if scout else splits(True)["train"]):
                folder = out / str(seed)
                folder.mkdir(exist_ok=True)
                if scout:
                    site, rows, raw, checksum = scout_prefix(scout, seed, parent/WEIGHTS)
                    eligible += int(site is not None)
                else:
                    site = pass_site(cams, seed, require_proceed=True)
                    raw = None
                receipt = folder / "receipt.json"
                if receipt.exists():
                    if json.loads(receipt.read_text())["revision"] != revision:
                        raise ValueError("Inconsistent resumed driver")
                    continue
                report = dict(seed=seed, site=site, revision=revision, valid=False)
                if scout:
                    report["scout"] = checksum
                    if eligible > 3 and site is not None:
                        report["exclusion"] = "After the first three eligible training scenes"
                if site is not None and "exclusion" not in report:
                    frame, side = site
                    if scout:
                        marks = {}
                        report["prefix"] = checksum
                    else:
                        rows, marks, report["prefix"] = prefix(source, cams, seed, frame)
                    nav = pg.evaluate("""async seed=>{if(!window.rec){
                        const {run}=await import('/scripts/nike-commute/film.js');
                        window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});}
                        return rec.resetTrial({seed,station:0})}""", seed)
                    if native is None:
                        native = SensorPolicy(nav, checkpoint=parent, decision_input_schema="road").model
                    cutoff = 0 if scout else len(rows)-51
                    for i in range(0, cutoff, 120):
                        pg.evaluate(RENDERED_REPLAY, [[rows[k][0], rows[k][2], rows[k+1][3], rows[k][0] in marks]
                                                      for k in range(i, min(cutoff, i+120))])
                    snap = None if scout else pg.evaluate("rec.saveTrainingView()")
                    starts, outcomes = [], {}
                    forced = None
                    try:
                        for role in ("reference", "alternative"):
                            if scout:
                                pg.close()
                                pg = browser.new_page(viewport={"width":1600,"height":900})
                                pg.route("**/scout-left",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"))
                                pg.goto(url.rstrip("/")+"/scout-left")
                                nav = pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');
                                    window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});
                                    return rec.resetTrial({seed,station:0})}""",seed)
                            else:
                                pg.evaluate("n=>rec.restoreTrainingView(n)", snap)
                            logfile = folder / (role + ".jsonl")
                            first, trace, result = arm(pg, native, nav, parent, rows, marks, seed, 120,
                                logfile, passing_horizon=True, first_pass=side, initial_alternative=forced,
                                photograph=folder/"image.png" if role=="reference" else None, scout=raw)
                            starts.append(first)
                            with logfile.open() as f:
                                chosen = json.loads(next(f))["action"]
                            if chosen in outcomes or (forced is not None and chosen != forced):
                                raise ValueError("Incorrect native counterfactual")
                            healthy = result["frames"] == 7200 and not any(result["incidents"]) and result["calls"] > 1
                            outcomes[chosen] = dict(valid=healthy, incident=any(result["incidents"]), elapsedS=result["frames"]/60,
                                                    mid=result["midpointM"], end=result["progressM"], calls=result["calls"],
                                                    log=sha(logfile))
                            forced = "proceed" if chosen == side else side
                            gc.collect()
                    except NoPassingChoice as err:
                        report["exclusion"] = str(err)
                    finally:
                        if snap is not None:
                            pg.evaluate("n=>rec.releaseTrainingView(n)", snap)
                    report["outcomes"] = outcomes
                    if len(starts)==2:
                        if starts[0]!=starts[1]:
                            raise ValueError("Different entry photograph, model query, or wheel history")
                        report["camera"] = starts[0]["pixels"]
                        if all(v["valid"] for v in outcomes.values()):
                            ref = starts[0]
                            change, keep = outcomes[side], outcomes["proceed"]
                            item = dict(seed=seed, section=-frame-1, frame=frame, state=ref["modelInput"], query=ref["query"],
                                        pixels=ref["pixelsModel"], menu=list(ref["modelInput"]["feasiblePaths"]), image=f"{seed}/image.png")
                            delta = [change[k]-keep[k] for k in ("mid","end")]
                            case = dict(input=item, target=dict(arms={side:dict(shift=change, keep=keep, earlierSignedM=delta[0], delta=delta[1])}))
                            file = folder/"example.json"
                            file.write_text(json.dumps(case, allow_nan=False))
                            report.update(valid=True, pairedGainM=delta, example=sha(file))
                receipt.write_text(json.dumps(report, indent=2, allow_nan=False))
                print(report, flush=True)
        finally:
            browser.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","cams","parent","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--scout",type=Path);p.add_argument("--url",required=True)
    collect(**vars(p.parse_args()))
