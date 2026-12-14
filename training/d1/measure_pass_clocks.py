"""Measure route-crossing times at preselected distances from existing physical passing cases."""
import argparse,gzip,json
from pathlib import Path
from playwright.sync_api import sync_playwright
from collect_early_lane_sites import SETTINGS
from collect_recorded_maneuvers import equal_bus
from teacher_queue_returns import sha


def measure(sites,out,url,group):
    out.mkdir(parents=True,exist_ok=True)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900})
            pg.route("**/distance-clocks",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"))
            pg.goto(url.rstrip("/")+"/distance-clocks")
            pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');
                window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}""",SETTINGS[group][0])
            for seed in SETTINGS[group]:
                for sec,station in enumerate(SETTINGS["stations"]):
                    folder=sites/str(seed)/str(sec);dest=out/str(seed)/str(sec);dest.mkdir(parents=True,exist_ok=True)
                    cases=folder/"cases.jsonl";tape=folder/"wheel-drive.jsonl.gz"
                    card=json.loads((folder/"receipt.json").read_text());receipt=dest/"receipt.json"
                    if sha(cases)!=card["cases"] or sha(tape)!=card["tape"] or seed==61583:raise ValueError("Unverified source")
                    if receipt.exists():
                        done=json.loads(receipt.read_text())
                        if done["source"]!=sha(cases) or done["clocks"]!=sha(dest/"clocks.jsonl"):raise ValueError("Changed checkpoint")
                        continue
                    targets={}
                    for l in cases.open():
                        q=json.loads(l);i=q["input"]
                        if (i["seed"],i["section"])!=(seed,sec):raise ValueError("Wrong input assignment")
                        if all(v["keep"]["valid"] and v["shift"]["valid"] for v in q["target"]["arms"].values()):targets[i["frame"]]=q
                    pg.evaluate("v=>rec.resetTrial(v)",dict(seed=seed,station=station));count=0
                    with gzip.open(tape,"rt") as source,(dest/"clocks.jsonl").open("w") as stream:
                        for row in map(json.loads,source):
                            fr=row["frame"]
                            if not targets or fr>max(targets):break
                            got=pg.evaluate("rec.takeTrainingInstruments()")
                            if not equal_bus(got,row["bus"]):raise ValueError("Different wheel or steering clock")
                            if fr in targets:
                                orig=json.loads((folder/f"{fr:07d}.returns.json").read_text());arms={}
                                for name,v in orig.items():
                                    fresh=pg.evaluate("j=>rec.measureGapPreparation(j)",dict(seed=seed,frame=fr,station=v["start"],side=v["side"],study="checkedLane",arrivalTimes=True))
                                    clock={}
                                    for opt in ("stay","shift"):
                                        a=fresh["arms"][opt];clock[opt]=dict(markers=a.pop("markers"),firstAt=a.pop("firstAt"))
                                        # Historical sections were all upstream, with a full two-minute
                                        # window. The older formatter did not serialize these two fields.
                                        if "elapsedS" not in v["arms"][opt]:
                                            if a.pop("elapsedS")!=120 or a.pop("arrived"):
                                                raise ValueError("Unexpected early end of a historical branch")
                                    if fresh!=v:raise ValueError(f"Physical outcomes changed at {seed}/{sec}/{fr}")
                                    arms[name]=clock
                                stream.write(json.dumps(dict(frame=fr,arms=arms),allow_nan=False)+"\n");count+=1
                            step=pg.evaluate("""cmd=>{const {info:i}=rec.trialStep(cmd);return [i.frame,i.odometerM,i.collisions,i.contacts.contacts,Number(i.disabled),Number(i.motion!=='road')]}""",row["command"])
                            if step[0]!=fr+12 or any(step[2:]):raise ValueError("Incident before registered site")
                    if count!=len(targets):raise ValueError("Incomplete measurement schedule")
                    receipt.write_text(json.dumps(dict(seed=seed,section=sec,cases=count,source=sha(cases),clocks=sha(dest/"clocks.jsonl")),indent=2))
                    print(seed,sec,count,flush=True)
        finally:b.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("sites","out"):p.add_argument(k,type=Path)
    p.add_argument("--url",required=True);p.add_argument("--group",choices=("train","validation","test"),required=True)
    measure(**vars(p.parse_args()))
