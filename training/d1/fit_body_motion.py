"""Fit a conservative velocity readout on future physical boxes, preserving genuine occupied paths."""
import argparse,gzip,itertools,json
from pathlib import Path
import numpy as np
SEEDS=(8421,11003,152003,152009,17389,29443);BASE="0.0.0"
def pack(data):
    keys=list(data[0]["predictions"]);R=np.asarray([v["risk"]for v in data],bool)
    pred=np.array([[q["predictions"][k]for q in data] for k in keys],bool);err=np.array([[q["errors"][k]for q in data] for k in keys])
    features=list(data[0]["features"]);F=np.array([[q["features"][k]for q in data] for k in features])
    return keys,features,dict(seed=np.array([q["seed"]for q in data]),F=F,R=R,P=pred,E=err,
        conflict=np.array([q["explicit"]for q in data],bool),block=np.array([q["station"]//250 for q in data]))
def masks(keys,feat,w):
    x=w["F"];t=lambda k:x[feat.index(k)];selection=[]
    # Candidate domains depend only on observed physical evidence, never seed, clock, route position or oracle pose.
    for j,k in enumerate(keys):
        if k==BASE:continue
        for scatter,axis,err in itertools.product((.35,.8,1.75),(.5,1.),(.7,2.0,4.0)):
            cond=(t("res")<=scatter)&(t("bearing")<=axis)&(t("disagree")>=err)
            for cross in (0.,1.5):
                selection.append((j,(scatter,axis,err,cross),cond&(t("crossOriginal")>=cross)))
    return selection
def score(w,j,mask):
    actual=w["R"][mask];base=w["P"][0,mask];new=w["P"][j,mask];sel=w["conflict"][mask]
    # Evaluate misses per ego path, rather than hiding a new miss behind a different true positive.
    lost=(actual&base&~new);gain=(actual&~base&new)
    false=(~actual&base&~new);extra=(~actual&~base&new)
    return dict(exposures=int(mask.sum()),comparisons=int(actual.size),trueOccupied=int(actual.sum()),lostReal=int(lost.sum()),addedReal=int(gain.sum()),
        removedFalse=int(false.sum()),addedFalse=int(extra.sum()),explicitFalseThrough=int(np.sum(sel&false[:,0])),newFalseThrough=int(np.sum(sel&extra[:,0])),
        displacementGainM=float((w["E"][0,mask]-w["E"][j,mask]).mean()) if mask.any() else 0.,
        blocks=len(np.unique(w["block"][mask])),seeds=len(np.unique(w["seed"][mask])))
def pick(w,sel,cut):
    best=None
    for j,params,mask in sel:
        g=score(w,j,mask&cut)
        if (g["seeds"]<3 or g["blocks"]<4 or g["trueOccupied"]<3 or g["lostReal"] or g["displacementGainM"]<.1 or g["explicitFalseThrough"]<1 or g["removedFalse"]<=g["addedFalse"]):continue
        # Prioritize exact current guard conflicts, then motion accuracy and physical risk.
        rank=(g["explicitFalseThrough"]-g["newFalseThrough"],g["removedFalse"]-g["addedFalse"]+g["addedReal"],g["displacementGainM"])
        if best is None or rank>best[0]:best=rank,j,params,mask,g
    return best
def run(labels,out):
    out.mkdir(exist_ok=True,parents=True);data=[]
    for s in SEEDS:
        with gzip.open(labels/f"{s}.jsonl.gz","rt")as f:data.extend(json.loads(l) for l in f)
    if not data:raise ValueError("No verified matches")
    keys,feat,w=pack(data);assert keys[0]==BASE
    selection=masks(keys,feat,w);train=np.isin(w["seed"],SEEDS[:4]);folds={}
    for seed in SEEDS[:4]:
        best=pick(w,selection,train&(w["seed"]!=seed))
        folds[seed]=None if best is None else score(w,best[1],best[3]&(w["seed"]==seed))
    b=pick(w,selection,train);metrics={};passed=False;candidate=None
    if b:
        _,j,p,mask,_=b;candidate=dict(mode=keys[j],features=feat,thresholds=p)
        for k,seeds in (("train",SEEDS[:4]),("validation",SEEDS[4:5]),("test",SEEDS[5:])):
            metrics[k]=score(w,j,mask&np.isin(w["seed"],seeds))
        g=[v for v in folds.values()if v is not None];v,t=metrics["validation"],metrics["test"]
        passed=bool(len(g)>=2 and sum(r["explicitFalseThrough"]for r in g)>0 and all(not r["lostReal"]for r in g) and all(not q["lostReal"] and q["trueOccupied"]>0 and q["displacementGainM"]>=.1 and q["removedFalse"]>=q["addedFalse"] for q in (v,t)) and v["explicitFalseThrough"]+t["explicitFalseThrough"]>0)
    report=dict(passed=passed,rows=len(data),candidate=candidate,metrics=metrics,folds=folds)
    (out/"report.json").write_text(json.dumps(report,allow_nan=False,indent=2));print(report,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("labels",type=Path);p.add_argument("out",type=Path);run(**vars(p.parse_args()))
