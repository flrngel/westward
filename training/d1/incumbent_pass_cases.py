"""Collect actual decision images from the previously completed-route D1 driving harness."""
import argparse,base64,gzip,hashlib,json,math
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from drivers.local_vision.direct_policy import SensorPolicy,SensorHarness,TrajectoryPlanner,RoadUserHistory,DecisionInterval
from drivers.local_vision.memory_pressure import require_headroom

# Traffic groups are fixed before viewing either the model answer or future outcomes.
GROUPS={"train":(341041,341111,419699,445001,445033,445063,445097,445129),
        "validation":(447019,447059,447107),"test":(449021,449063,449117)}
assert len({n for g in GROUPS.values() for n in g})==14 and all(61583 not in v for v in GROUPS.values())
THROUGH=("proceed","follow","slow_for_traffic")


class Placement:
    def system_one(self,state,query,media):
        self.image=media[0];plans=state["feasiblePaths"]
        options=[n for n in plans if not n.startswith("change_") and n!="abort_change"] or list(plans)
        selected=max(options,key=lambda n:plans[n]["inThreeSecondsM"][1])
        return {"answers":{"maneuver":{"choice":selected,"probabilities":{n:float(n==selected) for n in plans}}}}


class CameraSampler(SensorPolicy):
    def __init__(self,nav):
        self.harness=SensorHarness(nav);self.queue_hold=False;self.planner=TrajectoryPlanner();self.road_users=RoadUserHistory()
        self.intent=DecisionInterval();self.clear_since=None;self.recent_context=[];self.initial_alternative=None
        self.passing_lane_horizon=True;self.model=Placement()


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def check_arm(a):
    for step in (a.get("end") or {},a.get("phase") or {}):
        if any(step.get(n) for n in ("contacts","collisions","off","red","disabled")):return False
    return a["ok"] and a["elapsedS"]<=120


def collect(out,seed,url):
    if not any(seed in g for g in GROUPS.values()):raise ValueError("Unknown traffic")
    cv2.setNumThreads(1);folder=out/str(seed);folder.mkdir(parents=True,exist_ok=True);tape=folder/"drive.jsonl.gz";file=folder/"cases.jsonl";card=folder/"receipt.json"
    if card.is_file():
        r=json.loads(card.read_text())
        if sha(tape)!=r["tape"] or sha(file)!=r["cases"]:raise ValueError("Different incumbent camera source")
        return
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900});pg.route("**/incumbent-pass",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/incumbent-pass")
            nav=pg.evaluate("""async seed=>{const {run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});return rec.resetTrial({seed,station:0})}""",seed)
            p=CameraSampler(nav);last={};sampled=set();sites=valid=0;incident=False;od=0.
            with gzip.open(tape,"wt") as log,file.open("w") as sink:
                for k in range(350):
                    if k%35==0:require_headroom()
                    at=12*k;ob=pg.evaluate("rec.observe()");jpg=base64.b64decode(ob["jpeg"]);samples=ob["samples"];p.model.image=None
                    cmd,_,_,r=p.decide(jpg,samples);s=r["modelInput"];pp=s["feasiblePaths"]
                    rgb=hashlib.sha256(jpg).hexdigest();log.write(json.dumps(dict(frame=at,camera=rgb,odo=od,instruments=samples,applied=cmd))+"\n")
                    eligible=[n for n in ("change_left","change_right") if n in pp and pp[n].get("passingLane")]
                    for n in eligible:
                        gap=at-last.get(n,-600);last[n]=at
                        if gap>=120:sampled.discard(n)
                        if at<360 or n in sampled or sites>=4 or not r["decisionInterval"]["modelCalled"] or not any(v in pp for v in THROUGH):continue
                        sampled.add(n)
                        side=-1 if n=="change_left" else 1
                        arg=dict(seed=seed,frame=at,station=r["observation"]["routeEstimate"]["stationM"],side=side,study="checkedLane",arrivalTimes=True)
                        f=folder/f"{at:07d}-{n}.json";result=pg.evaluate("j=>rec.measureGapPreparation(j)",arg)
                        sites+=1;f.write_text(json.dumps(result,allow_nan=False))
                        if result.get("excluded"):continue
                        if not result["repeated"] or result["frame"]!=at or result["side"]!=side:raise ValueError("Unverified physical alternatives")
                        pic=p.model.image
                        if pic is None or hashlib.sha256(pic.convert("RGB").tobytes()).hexdigest()!=r["modelViewSHA256"]:raise ValueError("Wrong native input")
                        image=folder/f"{at:07d}.png";pic.save(image)
                        arms=result["arms"];safe=all(check_arm(a) for a in arms.values());valid+=int(safe)
                        sink.write(json.dumps(dict(seed=seed,frame=at,side=n,input=dict(state=s,query=r["modelQuery"],menu=list(pp),pixels=r["modelViewSHA256"],image=str(image.relative_to(out))),physical=sha(f),valid=safe),allow_nan=False)+"\n")
                    state=pg.evaluate("""c=>{const {info:i}=rec.trialStep(c);return [i.frame,i.odometerM,i.collisions,i.contacts.contacts,i.contacts.peopleHit,i.disabled,i.motion!=='road',i.signalCrossings.some(a=>a.aspect==='red')]}""",cmd)
                    if state[0]!=at+12:raise ValueError("Skipped sensors")
                    od=state[1];incident=any(state[2:])
                    if incident:break
            r=dict(seed=seed,steps=k+1,incidentAfterLastObservation=incident,registered=sites,matched=valid,cases=sha(file),tape=sha(tape),driver="996b8c7 with prospective passing context")
            card.write_text(json.dumps(r,indent=2));print(r,flush=True)
        finally:b.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("--seed",type=int,required=True);p.add_argument("--url",required=True);collect(**vars(p.parse_args()))
