"""Collect original D1 camera decisions and independently repeated physical arrival-time targets."""
import argparse,gzip,hashlib,itertools,json,zipfile
from collections import defaultdict
from pathlib import Path
from playwright.sync_api import sync_playwright
from build import view
SEEDS=(11003,152009,439031,481091,367021,135031,17389,503011,503033,503047,363017,507013,509017,509033)
STEP="""async items=>{
 const same=(a,b)=>typeof a==='number'&&typeof b==='number'?Math.abs(a-b)<1e-5:a===b||!!a&&!!b&&typeof a==='object'&&typeof b==='object'&&Object.keys(a).length===Object.keys(b).length&&Object.keys(a).every(k=>same(a[k],b[k]));
 const targets=[];
 for(const r of items){
   const b=rec.takeTrainingInstruments();if(!same(b,r.bus))throw Error('Different native wheel/IMU at '+r.frame);
   if(r.actors&&!same(rec.trialState().traffic.actors,r.actors))throw Error('Different native traffic at '+r.frame);
   if(r.job)targets.push(await rec.measureNativeOptionClock(r.job));
   const {info:i}=rec.trialStep(r.command);
   if(i.frame!==r.end||!same(i.odometerM,r.odo)||!same(i.remainingM,r.rem)||i.collisions!==r.collisions||i.contacts.contacts!==r.contacts)throw Error('Different applied native controls at '+r.frame);
 }return targets;
}"""
def select(source,seed):
    groups=defaultdict(list);last={};eligible=0
    with source.open()as f:
        for line in f:
            r=json.loads(line);d=r["decisionInterval"];s=r["roadScene"];o=r["observation"];na=o["routeEstimate"];fr=r["observationFrame"];menu=r["modelInput"]["feasiblePaths"];sel=d["maneuver"]
            if not d["modelCalled"]or not 0<=o["vehicle"]["wheelSpeedMps"]<10 or "yield"not in menu or s["signal"]["aspect"]in ("red","amber") or any(a in menu for a in ("change_left","change_right","back_off","abort_change")):continue
            pr=r["answers"]["maneuver"]["probabilities"];alts=[a for a in menu if a not in ("yield","creep","ease_left","ease_right","clear_rear")];n=max(alts,key=pr.get)if alts else None
            if not n or sel not in ("yield",n)or min(pr[n],pr["yield"])<.07 or fr-last.get(sel,-100000)<60*8:continue
            last[sel]=fr;eligible+=1;key=(int(na["stationM"]//250),sel=="yield",n)
            groups[key].append((r["inputSHA256"],fr,n,sel=="yield"))
    keep=[z for rows in groups.values() for z in sorted(rows)[:2]]
    limit=32 if seed==11003 else 14
    return eligible,{fr:n for h,fr,n,hold in sum([sorted([z for z in keep if z[3]==v])[:limit] for v in (False,True)],[])}
def run(source,out,url,*,selector=select,terminal_ticks=16,exact=False,compare_creep=False):
    rc=json.loads(source.with_suffix(".result.json").read_text());seed=rc["seed"]
    if seed not in SEEDS or rc["routeIndex"]!=2 or rc["trafficDensity"]!="moderate" or rc["startFrame"] or rc["branchedFrom"]:raise ValueError("Not a registered original native traffic recording")
    out=out/str(seed);out.mkdir(parents=True,exist_ok=True);card=out/"complete.json"
    if card.exists():return
    eligible,chosen=selector(source,seed)
    store=out/"examples.jsonl"
    existing=[json.loads(l) for l in store.open()] if store.exists() else []
    if [v["input"]["frame"] for v in existing]!=sorted(chosen)[:len(existing)]:raise ValueError("Unrecognized interrupted prefix")
    completed={v["input"]["frame"]:v for v in existing}
    written=len(completed)
    with sync_playwright()as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page();pg.set_default_timeout(180000);pg.route("**/native-option-clocks",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/native-option-clocks")
            pg.evaluate("""async ([seed,station])=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station})}""",[seed,rc["routeStartM"]])
            with source.open()as f,zipfile.ZipFile(source.with_suffix(".inputs.zip"))as pics,store.open("a")as sink:
                while batch:=list(itertools.islice(f,32)):
                    items=[];holds=[]
                    for l in batch:
                        r=json.loads(l);fr=r["observationFrame"];op=r["operator"];s=r["roadScene"];na=r["observation"]["routeEstimate"];ref=r.get("operatorReference");job=None
                        if fr in chosen:
                            n=chosen[fr];p=next(q for q in s["plans"]if q["name"]==n and q["allowed"]);im=out/f"{fr:07d}.png";im.write_bytes(view(r,pics.read(f"{fr:07d}.jpg")))
                            job=dict(seed=seed,frame=fr,terminalTicks=terminal_ticks,station=na["stationM"],preview=p["path"],target=p["targetMps"],stop=p.get("stopBeforeM",s["stopPositionM"]))
                            if exact:
                                from drivers.local_vision.direct_policy import track_control
                                sel=r["decisionInterval"]["maneuver"]
                                alternative=compare_creep[fr] if isinstance(compare_creep,dict) else "creep" if compare_creep and sel=="creep" else "yield"
                                q=next(q for q in s["plans"] if q["name"]==alternative and q["allowed"])
                                job["commands"]={"move":track_control(n,p,r["observation"],s),
                                                 "hold":track_control(alternative,q,r["observation"],s)}
                                selected="hold" if sel==alternative else "move"
                                if sel not in (n,alternative) or r["command"]!=job["commands"][selected]:
                                    raise ValueError(f"Unreproduced controller {seed}/{fr}")
                                job.update(selected=selected,afterOdo=op["odometerM"])
                            holds.append(dict(seed=seed,frame=fr,station=na["stationM"],name=n,choice=r["decisionInterval"]["maneuver"],prior=r["answers"]["maneuver"]["probabilities"],pixels=r["modelViewSHA256"],image=im.name,state=r["modelInput"],query=r["modelQuery"],photo=r["inputSHA256"]))
                        items.append(dict(frame=fr,end=op["frame"],bus=r["samples"],command=r["command"],odo=op["odometerM"],rem=op["remainingM"],collisions=op["collisions"],contacts=op["contacts"]["contacts"],actors=ref["actors"]if ref else None,job=job))
                    for entry in items:
                        if entry["frame"] in completed:entry["job"]=None
                    for rr in holds:
                        if rr["frame"] in completed:
                            prev=completed[rr["frame"]]
                            if prev["input"]!=rr or not(prev["target"].get("excluded") or prev["target"].get("repeated")):raise ValueError("Invalid previous sample")
                    holds=[rr for rr in holds if rr["frame"] not in completed]
                    targets=pg.evaluate(STEP,items)
                    for rr,z in zip(holds,targets,strict=True):
                        if not z.get("excluded") and (not z["repeated"]or z["frame"]!=rr["frame"]):raise ValueError("Unmatched physical counterfactual")
                        sink.write(json.dumps(dict(input=rr,target=z),allow_nan=False)+"\n");written+=1
                    if holds:sink.flush();print(seed,written,len(chosen),flush=True)
                    if written==len(chosen) and items[-1]["frame"]>=max(chosen,default=0):break
        finally:b.close()
    if written!=len(chosen):raise ValueError("Missing selected model decisions")
    with source.open("rb")as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    card.write_text(json.dumps(dict(seed=seed,eligible=eligible,selected=written,source=sha,complete=True),indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path);p.add_argument("out",type=Path);p.add_argument("--url",required=True);run(**vars(p.parse_args()))
