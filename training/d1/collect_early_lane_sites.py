"""Photograph real feasible lane queries and fork identical two-minute futures across new traffic."""
import argparse,gzip,hashlib,json,os,random
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from checked_lane_returns import result
from collect_commitment_returns import drive,observe
from collect_fresh_choices import CollectionPolicy
from drivers.local_vision.inertial_calibration import CalibratedGyro
from drivers.local_vision.lane_decisions import actions
from drivers.local_vision.memory_pressure import footprint,require_headroom
from teacher_queue_returns import sha

SETTINGS=json.loads((Path(__file__).parent/"physical_lanes/early_lane_sites.json").read_text())
SEEDS=tuple(s for k in ("train","validation","test") for s in SETTINGS[k])
if len(SEEDS)!=len(set(SEEDS)) or 61583 in SEEDS:raise ValueError("Overlapping training traffic")


class LaneKeeper:
    """Use an ordinary checked through action to visit the origin lane during data collection."""
    def system_one(self,state,query,media):
        self.image=media[0]
        pp=state["feasiblePaths"]
        options=[n for n in pp if not n.startswith("change_") and n!="abort_change"] or list(pp)
        n=max(options,key=lambda name:pp[name]["inThreeSecondsM"][1])
        return {"answers":{"maneuver":{"choice":n,"probabilities":{k:float(k==n) for k in pp}}}}


def section(pg,out,seed,idx,station,sensor):
    d=out/str(seed)/str(idx);d.mkdir(exist_ok=True,parents=True);receipt=d/"receipt.json"
    if receipt.exists():
        c=json.loads(receipt.read_text())
        if c["cases"]!=sha(d/"cases.jsonl") or c["tape"]!=sha(d/"wheel-drive.jsonl.gz"):raise ValueError("Changed section")
        return
    it=pg.evaluate("q=>rec.resetTrial(q)",dict(seed=seed,station=station));p=CollectionPolicy(it,random.Random(seed))
    p.decision_input_schema="road";p.planner.compare_visible_lanes=True;p.harness.inertial_calibration=CalibratedGyro(sensor)
    p.model=LaneKeeper();seen=set();valid=0;rejected={};finish=None;odo=0.
    def check(k):
        if k%40==0:
            require_headroom()
            if footprint(os.getpid())>3.5*1024**3:raise MemoryError("Camera worker exceeded its budget")
    with (d/"cases.jsonl").open("w") as cases,gzip.open(d/"wheel-drive.jsonl.gz","wt") as tape:
        for k in range(5*SETTINGS["seconds"]):
            check(k);fr=k*12;rgb,bus=observe(pg);p.model.image=None
            changing=p.planner.change_from is not None or bool(p.planner.tight_flank)
            cmd,_,_,q=p.decide(rgb,bus);s=q["modelInput"];names=list(s["feasiblePaths"]);sc=q["roadScene"]
            straight,shifts=actions(names,s);bucket=fr//(60*SETTINGS["intervalS"])
            if (not changing and k>=SETTINGS["minimumHistoryS"]*5 and bucket not in seen and straight and shifts
                and q["decisionInterval"]["modelCalled"] and s["vehicle"]["gear"]=="D" and abs(sc["laneOffsetFromItineraryM"])<=.1):
                seen.add(bucket);im=p.model.image;h=hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                if h!=q["modelViewSHA256"]:raise ValueError("Camera bytes changed before labelling")
                pose=q["observation"]["routeEstimate"]["stationM"]
                opts={v["name"]:v for v in sc["plans"] if v["allowed"]}
                arms={};full={}
                for n in shifts:
                    side=opts[n]["targetLaneSide"]
                    if side not in (-1,1):raise ValueError("Missing target side")
                    r=pg.evaluate("j=>rec.measureGapPreparation(j)",dict(seed=seed,frame=fr,station=pose,side=side,study="checkedLane"))
                    if r.get("excluded"):
                        rejected[str(fr)]=r["excluded"];break
                    if not r["repeated"] or r["frame"]!=fr or r["side"]!=side:raise ValueError("Unrepeated fork")
                    full[n]=r;keep=result(r["arms"]["stay"]);shift=result(r["arms"]["shift"]);delta=None
                    if keep["valid"] and shift["valid"]:
                        a=shift["mid"]-keep["mid"];b=shift["end"]-keep["end"]
                        delta=min(a,b) if min(a,b)>0 else max(a,b) if max(a,b)<0 else 0.
                    arms[n]=dict(keep=keep,shift=shift,delta=delta)
                if len(arms)==len(shifts):
                    photo=d/f"{fr:07d}.png";im.save(photo)
                    inp=dict(seed=seed,section=idx,frame=fr,state=s,query=q["modelQuery"],menu=names,pixels=h,image=str(photo.relative_to(out)))
                    cases.write(json.dumps(dict(input=inp,target=dict(arms=arms)))+"\n")
                    (d/f"{fr:07d}.returns.json").write_text(json.dumps(full,allow_nan=False))
                    valid+=1
            st=drive(pg,cmd)
            tape.write(json.dumps(dict(frame=fr,odo=odo,command=cmd,bus=bus,exposureSHA256=hashlib.sha256(rgb).hexdigest()))+"\n")
            odo=st["odometerM"]
            if any(st["incidents"]) or st["remainingM"]<.3:
                finish=st;break
    c=dict(seed=seed,section=idx,originStation=station,seconds=(k+1)/5,selected=len(seen),matched=valid,excluded=rejected,
        graduatedAt=finish,cases=sha(d/"cases.jsonl"),tape=sha(d/"wheel-drive.jsonl.gz"),sensor=sha(sensor))
    receipt.write_text(json.dumps(c,indent=2));print(seed,idx,station,c["seconds"],len(seen),valid,flush=True)


def run(out,sensor,seed,url,section_id=None):
    if seed not in SEEDS:raise ValueError("Unregistered independent traffic")
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            page=b.new_page(viewport={"width":1600,"height":900})
            page.route("**/early-lane-training",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"))
            page.goto(url.rstrip("/")+"/early-lane-training")
            page.evaluate("""async s=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed:s})}""",seed)
            for i,station in enumerate(SETTINGS["stations"]):
                if section_id is None or i==section_id:section(page,out,seed,i,station,sensor)
        finally:b.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("sensor",type=Path)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--url",required=True);p.add_argument("--section-id",type=int)
    run(**vars(p.parse_args()))
