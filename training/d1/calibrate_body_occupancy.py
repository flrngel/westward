"""Calibrate a camera motion forecast against real future occupancy at braking and acceleration speeds."""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np
from label_body_motion import SEEDS,paths,transform
from drivers.local_vision.body_motion_history import History
T=np.arange(1,16)*.2
PADS=(0.,.2,.4,.65,.9,1.25,1.6,2.,2.5)
def rects(path,box,pad):
    # Broadcast N sampled physical histories, all in the single original observer frame.
    sig=np.stack([np.sin(box[...,2]),np.cos(box[...,2])],axis=-1);side=np.stack([sig[...,1],-sig[...,0]],axis=-1)
    ep=np.stack([np.sin(path[...,2]),np.cos(path[...,2])],axis=-1);es=np.stack([ep[...,1],-ep[...,0]],axis=-1)
    delta=box[...,:2]-path[...,:2];dot=lambda a,b:np.abs(np.sum(a*b,axis=-1));flags=True
    for n in (sig,side,ep,es):
        flags=flags&(dot(delta,n)<=box[...,4]/2*dot(sig,n)+box[...,3]/2*dot(side,n)+2.33*dot(ep,n)+.99*dot(es,n)+pad)
    return flags
def envelope(sc,v,c):
    a=next((p for p in sc["plans"] if p["name"]in ("proceed","approach_stop","approach_crosswalk","approach_junction")),None)
    if not a:return
    x,z=np.asarray(a["path"]).T
    if np.any(np.diff(z)<=0)or z[-1]<15:return
    low=np.minimum(T,max(0,v)/3.4);lo=low*v-.5*3.4*low**2
    cap=max(v,c);acc=np.minimum(T,max(0,cap-v)/2);hi=acc*v+acc**2+(T-acc)*cap
    eligible=(lo<z[-1]-.25);lo=np.clip(lo,0,z[-1]);hi=np.clip(hi,0,z[-1])
    def lane(d):
        px=np.interp(d,z,x);slope=(np.interp(d+.3,z,x)-np.interp(d-.3,z,x))/.6
        return np.stack([px,d,np.arctan(slope)],axis=-1)
    return lane(np.linspace(lo,hi,13)),lane(np.broadcast_to(np.arange(0,min(30,z[-1]),1.5)[:,None],(len(np.arange(0,min(30,z[-1]),1.5)),15))),eligible
def run(root,truth,labels,prev,out):
    card=json.loads(prev.read_text());candidate=card["candidate"];mode,amount=candidate["mode"].split(".",1);mode=int(mode);amount=float(amount);params=candidate["thresholds"]
    data=[]
    for seed in SEEDS:
        selected={}
        with gzip.open(labels/f"{seed}.jsonl.gz","rt")as f:
            for l in f:
                q=json.loads(l);s=q["features"];a,b,c,d=params
                if s["res"]<=a and s["bearing"]<=b and s["disagree"]>=c and s["crossOriginal"]>=d:selected[(q["frame"],q["actor"])]=q
        wanted={fr+12*j for fr,_ in selected for j in range(16)};poses={}
        with gzip.open(truth/f"{seed}.jsonl.gz","rt")as f:
            for l in f:
                z=json.loads(l);fr=z["frame"]
                if fr in wanted:poses[fr]=z["observer"],{a[0]:a for a in z["actors"]}
        by={}
        for fr,ident in selected:by.setdefault(fr,[]).append(ident)
        h=History()
        with gzip.open(root/str(seed)/"camera-choices.jsonl.gz","rt")as f:
            for l in f:
                r=json.loads(l);fr=r["frame"];sc=r["scene"];v=r["observation"]["vehicle"];hyp=h.update(fr/60,v,sc["actors"])
                if fr not in by:continue
                y=paths(sc,v["wheelSpeedMps"]);ev=envelope(sc,v["wheelSpeedMps"],r["observation"]["routeEstimate"]["curveSpeedMph"]*.44704)
                if y is None or ev is None:continue
                move,lane,ok=ev
                for ident in by[fr]:
                    q=selected[(fr,ident)];world,actors=poses[fr];real=transform(actors[ident],world)
                    near=sorted((np.linalg.norm(real[:2]-a["footprint"]["center"]),a["id"]) for a in sc["actors"] if a["id"]in hyp)
                    if not near or near[0][0]>1.9:raise ValueError("Lost the original measured body")
                    aid=near[0][1];a=next(a for a in sc["actors"]if a["id"]==aid);b=a["footprint"];vec,feat=hyp[aid]
                    if feat!=q["features"]:raise ValueError("Different historical camera evidence")
                    realboxes=np.array([transform(poses[fr+j*12][1][ident],world) for j in range(1,16)])
                    def risks(box,pad):
                        sampled=rects(np.asarray(y),box,pad).any(axis=1)
                        return np.r_[sampled,(rects(move,box,pad)&ok).any(),rects(lane,box,pad).any()]
                    actual=risks(realboxes,0.);x=b["center"]
                    def box(vel):return np.column_stack([x+T[:,None]*vel,np.full(15,math.radians(b["axisDeg"])),np.full(15,b["widthM"]),np.full(15,b["lengthM"])])
                    old=risks(box(vec[0]),.09*T);z=box(vec[0]+amount*(vec[mode]-vec[0]));preds=np.array([risks(z,.09*T+pad) for pad in PADS])
                    if actual[:3].tolist()!=q["risk"]or old[:3].tolist()!=q["predictions"]["0.0.0"]:raise ValueError("Changed original physical comparison")
                    data.append((seed,actual,old,preds,q["explicit"]))
    def measure(seeds,j):
        ds=[x for x in data if x[0]in seeds];a=np.array([x[1]for x in ds]);b=np.array([x[2]for x in ds]);n=np.array([x[3][j]for x in ds]);g=np.array([x[4]for x in ds])
        return dict(n=len(ds),physicalPositives=a.sum(axis=0).tolist(),lost=(a&b&~n).sum(axis=0).tolist(),newPositive=(a&~b&n).sum(axis=0).tolist(),removedFalse=(~a&b&~n).sum(axis=0).tolist(),addedFalse=(~a&~b&n).sum(axis=0).tolist(),helpedExplicit=int((~a[:,0]&b[:,0]&~n[:,0]&g).sum()))
    def pick(seeds):
        for j,p in enumerate(PADS):
            z=measure(seeds,j)
            if not any(z["lost"])and z["helpedExplicit"]and sum(z["removedFalse"][:3])>sum(z["addedFalse"][:3]):return j
    idx=pick(SEEDS[:4]);folds={}
    for s in SEEDS[:4]:
        j=pick([t for t in SEEDS[:4]if t!=s]);folds[s]=None if j is None else measure([s],j)
    stats={} if idx is None else {k:measure(s,idx)for k,s in (("train",SEEDS[:4]),("validation",SEEDS[4:5]),("test",SEEDS[5:]))}
    passed=bool(stats and all(z and not any(z["lost"])for z in folds.values()) and all(not any(z["lost"])and z["physicalPositives"][3]>0 for z in stats.values()) and all(sum(stats[k]["removedFalse"][:3])>=sum(stats[k]["addedFalse"][:3])for k in ("validation","test"))and sum(stats[k]["helpedExplicit"]for k in ("validation","test"))>0)
    out.mkdir(parents=True,exist_ok=True);rep=dict(passed=passed,trainingPad=None if idx is None else PADS[idx],metrics=stats,folds=folds,trainingMargins=[measure(SEEDS[:4],j)for j in range(len(PADS))]);(out/"report.json").write_text(json.dumps(rep,indent=2));print(passed,None if idx is None else PADS[idx],stats,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","truth","labels","prev","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
