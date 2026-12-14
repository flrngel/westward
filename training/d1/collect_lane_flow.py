"""Supervise current camera reconstructions from later physical positions of the identical vehicle."""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from drivers.local_vision.camera_lane_flow import leader_features,KINDS
from demonstration_seeds import SEEDS
from teacher_queue_returns import sha

STEP="""rows=>rows.map(([f,cmd,odo,want,bus,refs])=>{
const actual=rec.takeTrainingInstruments(); if(actual.length!==bus.length||actual.some((s,i)=>Object.keys(s).some(k=>typeof s[k]==='number'?Math.abs(s[k]-bus[i][k])>2e-7:s[k]!==bus[i][k])))throw Error('Wheel mismatch '+f);
const pose=want?rec.trainingTrafficPose():null; if(pose){
  const [x,z,h]=pose.observer,s=Math.sin(h),c=Math.cos(h),got=new Map(pose.actors.map(a=>[a[0],a]));
  for(const [id,rx,rz] of refs){const a=got.get(id);if(!a||!Number.isFinite(a[4])||Math.hypot((a[3]-z)*s-(a[2]-x)*c-rx,(a[2]-x)*s+(a[3]-z)*c-rz)>1e-5)throw Error('Traffic mismatch at '+f);}
}const {info}=rec.trialStep(cmd);if(info.frame!==f+12||Math.abs(info.odometerM-odo)>1.e-6||info.collisions||info.contacts.contacts||info.disabled||info.motion!=='road'||info.signalCrossings.some(a=>a.aspect==='red'))throw Error('Source diverged '+f);
return pose;})"""

def run(cams,verified,tapes,out,seed,url):
    if seed not in SEEDS:raise ValueError("Unregistered seed")
    tape=tapes/f"{seed}-source.jsonl";source=sha(tape);card=json.loads((cams/str(seed)/"complete.json").read_text());gb=verified/str(seed)
    gt=json.loads((gb/"receipt.json").read_text())
    if card["source"]!=source or gt["tape"]!=source or gt["labels"]!=sha(gb/"labels.npz"):raise ValueError("Changed trip or physical registration")
    with np.load(gb/"labels.npz",allow_pickle=False) as z:good={int(z["frames"][j]) for j in z["windows"]}
    obs={};last=-1000
    for l in gzip.open(cams/str(seed)/"camera-choices.jsonl.gz","rt"):
        q=json.loads(l);f=q["frame"];s=q["state"]
        if f not in good or f-last<48:continue
        values=[]
        for strip in (-3.2,0.,3.2):
            v=leader_features(s,strip)
            if v:values.append((strip,*v))
        if values:obs[f]=values;last=f
    at={f+dt for f in obs for dt in (0,240,480,720)}
    raw=[]
    for l in tape.open():
        q=json.loads(l);raw.append((q["frame"],q["command"],q["odo"],q["bus"],[[a["actorId"],*a["center"]] for a in (q["source"] or [])] if q["frame"] in at else []))
    out.mkdir(parents=True,exist_ok=True);poses={}
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page();pg.route("**/lane-flow-labels",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/lane-flow-labels")
            pg.evaluate("async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0})}",seed)
            for k in range(0,len(raw)-1,60):
                batch=[[f,c,raw[i+1][2],f in at,bus,ref] for i in range(k,min(k+60,len(raw)-1)) for f,c,_,bus,ref in (raw[i],)]
                for item in pg.evaluate(STEP,batch):
                    if item:poses[item["frame"]]=item
        finally:b.close()
    X=[];Y=[];base=[];meta=[];possible=matched=0
    for fr,items in obs.items():
        if any(fr+t not in poses for t in (0,240,480,720)):continue
        p=poses[fr];ex,ez,h=p["observer"];sn,cs=math.sin(h),math.cos(h)
        fut=[{a[0]:a for a in poses[fr+t]["actors"]} for t in (240,480,720)]
        for strip,vec,speed,observed in items:
            possible+=1;px,pz=observed["bodyCenterM"];candidates=[]
            for a in p["actors"]:
                if a[1] not in (*KINDS,"vehicle") or math.cos(h-a[4])<.84:continue
                dx,dz=a[2]-ex,a[3]-ez; x,z=sn*dz-cs*dx,sn*dx+cs*dz
                if abs(x-strip)>1.75 or abs(x-px)>1.35 or abs(z-pz)>max(2.,.14*pz):continue
                candidates.append((math.hypot(x-px,.6*(z-pz)),a))
            candidates.sort(key=lambda v:v[0])
            if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<1.3):continue
            _,a=candidates[0];matched+=1
            if any(a[0] not in t for t in fut):continue
            ss,cc=math.sin(a[4]),math.cos(a[4]);y=[((t[a[0]][2]-a[2])*ss+(t[a[0]][3]-a[3])*cc)/d for t,d in zip(fut,(4,8,12))]
            if not all(-.6<=g<=36 for g in y):continue
            X.append(vec);Y.append(y);base.append(speed);meta.append([fr,strip])
    np.savez_compressed(out/f"{seed}.npz",X=np.asarray(X,"f4"),Y=np.asarray(Y,"f4"),velocity=np.array(base),meta=meta)
    rec=dict(seed=seed,tape=source,registeredFrames=len(poses),cameraFrames=len(obs),visible=possible,matched=matched,tracked=len(X),
        matchedRecordedActors=sum(len(row[4]) for row in raw),sha256=sha(out/f"{seed}.npz"));(out/f"{seed}.json").write_text(json.dumps(rec,indent=2));print(seed,possible,matched,len(X),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cams","verified","tapes","out"):p.add_argument(k,type=Path)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--url",required=True);run(**vars(p.parse_args()))
