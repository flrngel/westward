"""Record independent entry and return choices at camera-confirmed, physically repeatable opportunities."""
import argparse,gzip,hashlib,json,os,random
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from checked_lane_returns import result
from collect_commitment_returns import drive,observe
from collect_fresh_choices import CollectionPolicy
from collect_recorded_maneuvers import PreviousControl,synchronize
from drivers.local_vision.inertial_calibration import CalibratedGyro
from drivers.local_vision.lane_decisions import actions
from drivers.local_vision.memory_pressure import footprint,require_headroom
from teacher_queue_returns import sha

CFG=json.loads((Path(__file__).parent/"physical_lanes/opportunity_sites.json").read_text())
SEEDS=tuple(n for split in ("train","validation","test") for n in CFG[split])
if 61583 in SEEDS or len(SEEDS)!=len(set(SEEDS)):raise ValueError("Invalid traffic population")
SKIP="""commands=>{const all=[];for(const [f,cmd] of commands){const samples=rec.takeTrainingInstruments();
const {info}=rec.trialStep(cmd);
if(info.frame!==f+12||info.contacts.contacts||info.collisions||info.disabled||info.motion!=='road'||info.signalCrossings.some(a=>a.aspect==='red'))throw Error('Different physical approach at '+f);
all.push(samples);}return all;}"""


def values(raw):
    arms={k:dict(result(r),arrived=bool(r.get('arrived')),elapsedS=r.get('elapsedS'),unsafeRear=bool(r.get('unsafeRear'))) for k,r in raw["arms"].items()}
    keep,shift=arms["stay"],arms["shift"];delta=None;departure=None
    if keep["valid"] and shift["valid"]:
        # Continue to prefer an earlier physical arrival after both odometers stop.
        # The terminal adjustment exists only in the training utility.
        def value(branch,t):
            p=branch["mid" if t==60 else "end"]
            bonus=6*max(0,t-branch["elapsedS"]) if branch["arrived"] else 0.
            return p+bonus
        d=[value(shift,t)-value(keep,t) for t in (60,120)]
        delta=min(d) if min(d)>0 else max(d) if max(d)<0 else 0.
        if keep["arrived"] and shift["arrived"]:departure=keep["elapsedS"]-shift["elapsedS"]
    return dict(keep=keep,shift=shift,delta=delta,arrivalSecondsSaved=departure)


SHORT=json.loads((Path(__file__).parent/"physical_lanes/passing_horizon_sites.json").read_text())
SHORT_SEEDS={s for k in ("train","validation","test") for s in SHORT[k]}

def one(pg,out,seed,idx,mode,sensor):
    config=SHORT if seed in SHORT_SEEDS else CFG
    station,side=config["sites"][idx];sec=2*idx+int(mode=="return")
    path=out/str(seed)/str(sec);path.mkdir(exist_ok=True,parents=True);rf=path/"receipt.json";cf=path/"cases.jsonl"
    if rf.exists():
        r=json.loads(rf.read_text())
        if r["cases"]!=sha(cf) or r["sensor"]!=sha(sensor):raise ValueError("Altered experiment")
        return
    job=dict(seed=seed,index=idx,mode=mode,station=station)
    nav=pg.evaluate("j=>rec.resetTrial(j)",job);scout=pg.evaluate("j=>rec.scoutOpportunities(j)",job)
    win=scout["windows"];ctl=scout["controls"]
    if any(f!=12*k for k,(f,c) in enumerate(ctl)):raise ValueError("Discontinuous physical source")
    (path/"source-controls.json").write_text(json.dumps(ctl,separators=(",",":")))
    p=CollectionPolicy(nav,random.Random(seed));p.model=PreviousControl();p.decision_input_schema="road";p.describe_passing_lanes=seed in SHORT_SEEDS
    p.harness.inertial_calibration=CalibratedGyro(sensor);p.planner.compare_visible_lanes=True;p.planner.compare_route_return=True
    masks={i:(j, w["at"]) for j,w in enumerate(win) for i in range(w["at"]-18,min(len(ctl),w["at"]+26))}
    k=0;matched=exposures=0;exclusions={};done=set();memory=(None,0);counts={}
    with cf.open("w") as sink:
        while masks and k<=max(masks):
            if k%30==0:
                require_headroom()
                if footprint(os.getpid())>3.6*1024**3:raise MemoryError("Camera worker exceeded its limit")
            if k not in masks or masks[k][0] in done:
                stop=k+1
                while stop<=max(masks) and (stop not in masks or masks[stop][0] in done) and stop-k<60:stop+=1
                chunk=ctl[k:stop];bus=pg.evaluate(SKIP,chunk)
                for (_,c),b in zip(chunk,bus,strict=True):
                    p.harness.ingest_instruments(b);p.harness.applied_rack_request=450*c["steer"]
                    p.harness.route.observe(b[-1]["wheelSpeedMps"]);p.model.indicator=c.get("indicator","off")
                p.intent.active={};p.recent_context=[];memory=(None,0);k=stop;continue
            index,root=masks[k];fr,c=ctl[k];rgb,bus=observe(pg);p.model.image=None;changing=p.planner.change_from is not None or bool(p.planner.tight_flank)
            _,_,_,q=p.decide(rgb,bus);exposures+=1;st=q["modelInput"];sc=q["roadScene"];names=list(st["feasiblePaths"])
            plans={x["name"]:x for x in sc["plans"] if x["allowed"]}
            thru,sh=actions(names,st);side_name="change_right" if side>0 else "change_left"
            if mode=="entry":
                legal=bool(thru) and side_name in sh and abs(sc["laneOffsetFromItineraryM"])<.1
            else:
                side_name="change_left" if side>0 else "change_right"
                legal=(any(n in names for n in ("proceed","follow","slow_for_traffic")) and side_name in names and
                    plans[side_name]["targetLaneSide"]==0 and side*sc["laneOffsetFromItineraryM"]>1.5 and
                    (plans[side_name].get("returnToRouteLane") or st["road"].get("merging",{}).get("gapCheckedClear")))
            if k>=root and q["decisionInterval"]["modelCalled"] and not changing and legal:
                pg.evaluate("f=>rec.verifyOpportunity(f)",fr)
                im=p.model.image;h=hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
                if h!=q["modelViewSHA256"]:raise ValueError("Changed D1 camera")
                s0=q["observation"]["routeEstimate"]["stationM"];arg=dict(seed=seed,frame=fr,station=s0,side=side,study="checkedLane")
                raw=pg.evaluate("j=>rec.measureGapPreparation(j)" if mode=="entry" else "j=>rec.measureLaneReturn(j)",arg)
                if raw.get("excluded"):
                    exclusions[fr]=raw["excluded"]
                else:
                    if not raw["repeated"] or raw["frame"]!=fr or raw["side"]!=side:raise ValueError("Mismatched physical branch")
                    img=path/f"{fr:07d}.png";im.save(img);(path/f"{fr:07d}.outcomes.json").write_text(json.dumps(raw,allow_nan=False))
                    inp=dict(seed=seed,section=sec,frame=fr,state=st,menu=names,query=q["modelQuery"],pixels=h,image=str(img.relative_to(out)))
                    sink.write(json.dumps(dict(input=inp,target=dict(arms={side_name:values(raw)}),audit=dict(kind=mode,windshield=hashlib.sha256(rgb).hexdigest(),wheel=hashlib.sha256(json.dumps(bus,sort_keys=True).encode()).hexdigest())),allow_nan=False)+"\n")
                    done.add(index);matched+=1
            if k>=root:
                for n in names:counts[n]=counts.get(n,0)+1
            memory=synchronize(p,q,c,memory);p.model.indicator=c.get("indicator","off");p.harness.applied_rack_request=450*c["steer"]
            state=drive(pg,c)
            if any(state["incidents"]) or state["frame"]!=fr+12:raise ValueError("Different recorded physical approach")
            k+=1
    r=dict(seed=seed,section=sec,mode=mode,station=station,windows=win,sourceValid=scout["sourceValid"],exposures=exposures,matched=matched,
        excluded=exclusions,menus=counts,source=sha(path/"source-controls.json"),cases=sha(cf),sensor=sha(sensor))
    rf.write_text(json.dumps(r,indent=2));print(seed,idx,mode,len(win),exposures,matched,flush=True)


def run(out,sensor,seed,url,index=None,mode=None):
    if seed not in SEEDS and seed not in SHORT_SEEDS:raise ValueError("Unregistered population")
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900});pg.route("**/opportunity-training",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"))
            pg.goto(url.rstrip("/")+"/opportunity-training");pg.evaluate("async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed})}",seed)
            for idx in range(len((SHORT if seed in SHORT_SEEDS else CFG)["sites"])):
                if index is not None and idx!=index:continue
                for m in ("entry","return"):
                    if mode is None or mode==m:one(pg,out,seed,idx,m,sensor)
        finally:b.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("out","sensor"):p.add_argument(n,type=Path)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--url",required=True);p.add_argument("--index",type=int);p.add_argument("--mode",choices=("entry","return"))
    run(**vars(p.parse_args()))
