"""Evaluate the observability of a single camera vehicle axis before changing any safety envelope."""
import argparse, json, math
from collections import Counter, defaultdict
from pathlib import Path
import cv2,numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from collect_unresolved_crops import SEEDS


def feature(im,row):
    u,v,x,y=row["box"];gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype("f4")/255
    dx=cv2.Sobel(gray,-1,1,0);dy=cv2.Sobel(gray,-1,0,1)
    ang=(np.arctan2(dy,dx)%np.pi*8/np.pi).astype(int)%8;mag=np.hypot(dx,dy)
    hist=[]
    for i in range(0,40,10):
        for j in range(0,48,12):
            a=np.bincount(ang[i:i+10,j:j+12].ravel(),weights=mag[i:i+10,j:j+12].ravel(),minlength=8)
            hist.extend(a/max(1.,np.linalg.norm(a)))
    ray=math.radians(row["ray"]);thumb=cv2.resize(gray,(8,6),interpolation=cv2.INTER_AREA)
    return [*hist,*thumb.ravel(),u/320,v/180,x/320,y/180,(x-u)/max(1,y-v),math.sin(ray),math.cos(ray),
            row["right"]/18,row["forward"]/18]


def error(a,b):return np.abs((a-b+90)%180-90)


def grade(m,p):
    cohorts={"all":list(range(len(m))),"nearUnresolved":[i for i,r in enumerate(m) if r["single"] and r["measured"] is None and r["near"]<12],
             "frontWideUnresolved":[i for i,r in enumerate(m) if r["single"] and r["measured"] is None and r["near"]<12 and r["camera"]=="front-wide"]}
    rep={}
    for name,ix in cohorts.items():
        groups=defaultdict(list)
        for i in ix:groups[(m[i]["section"],m[i]["id"])].append(i)
        metrics={}
        for k in ("model","parallel","existing"):
            per=[];allv=[]
            for idx in groups.values():
                e=[error(m[i]["yaw"],p[i] if k=="model" else ((m[i]["geometric"] or 0.) if k=="existing" else 0.)) for i in idx]
                per.append(float(np.mean(e)));allv.extend(e)
            if allv:metrics[k]=dict(groupMean=float(np.mean(per)),p90=float(np.percentile(allv,90)),over30=int(sum(x>30 for x in allv)))
        rep[name]=dict(crops=len(ix),groups=len(groups),metrics=metrics)
    return rep


def run(data,out):
    cv2.setNumThreads(1);raw={};features={}
    for seed in SEEDS:
        with np.load(data/f"{seed}.npz",allow_pickle=False) as z:
            m=raw[seed]=json.loads(str(z["meta"]));features[seed]=np.asarray([feature(im,v) for im,v in zip(z["crops"],m,strict=True)],dtype="f4")
    tr=raw[SEEDS[0]];t=np.radians([2*(r["yaw"]-r["ray"]) for r in tr]);y=np.stack([np.cos(t),np.sin(t)],axis=1)
    groups=[(r["section"],r["id"]) for r in tr];cnt=Counter(groups)
    weights=np.array([1/math.sqrt(cnt[g]) for g in groups])
    model=ExtraTreesRegressor(n_estimators=64,max_depth=14,min_samples_leaf=4,max_features=.45,n_jobs=1,random_state=364)
    model.fit(features[SEEDS[0]],y,sample_weight=weights)
    report=dict(trainSeed=SEEDS[0],trainCrops=len(tr),trainActors=len(cnt),passed=False)
    def assess(seed):
        a=model.predict(features[seed]);yaw=np.degrees(np.arctan2(a[:,1],a[:,0]))*.5+np.array([r["ray"] for r in raw[seed]])
        return grade(raw[seed],yaw)
    def useful(grades):
        for key in ("nearUnresolved","frontWideUnresolved"):
            g=grades[key];m=g["metrics"]
            if g["groups"]<8 or m["model"]["p90"]>15 or any(m["model"]["groupMean"]>=m[k]["groupMean"] for k in ("existing","parallel")):
                return False
        return True
    report["validation"]=assess(SEEDS[1]);report["independent"]=assess(SEEDS[2])
    report["passed"]=useful(report["validation"]) and useful(report["independent"])
    out.write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("out",type=Path);run(**vars(p.parse_args()))
