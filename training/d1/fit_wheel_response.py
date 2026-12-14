"""Fit the speed setpoint that reproduces the first measured wheel response."""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.cruise import following_speed_after_step
from drivers.local_vision.rolling_pace import FILE, SCHEMA, confidence, infer, load, project, supported
from drivers.local_vision.trajectory_planner import pedal_acceleration
from measure_corridor import TEACHERS, SECTIONS, camera_source


def inverse(v, a):
    # The pedal controller doubles its positive gain at a 5 m/s setpoint.
    choices = [v+a/1.2, v+a/2.4, 4.99, 5., v]
    target = min(choices, key=lambda t: (abs(pedal_acceleration(v,t)-a), abs(t-v)))
    return target-v


def labels(root, meta):
    actual = np.zeros(len(meta))
    targets = np.zeros(len(meta))
    student = meta[:,7].astype(bool)
    if not set(meta[:,0]) <= set(TEACHERS) | set(SECTIONS) or (meta[:,0]==61583).any():
        raise ValueError("Unexpected physical source")
    for seed in TEACHERS:
        src,_ = camera_source(root,seed,False)
        with gzip.open(src.parent/"teacher-motion.jsonl.gz") as f:
            tape = {q["frame"]:q for q in map(json.loads,f)}
        for i in np.flatnonzero((meta[:,0]==seed) & ~student):
            _,frame,v,_,_,_,old,_ = meta[i]
            arc = tape[int(frame)]["arc"]
            if abs(np.mean([z[2] for z in arc[1:5]])-v-old)>1e-6:
                raise ValueError("Mismatched teacher history")
            now = (arc[0][2]-v)/.2
            sustained = (arc[2][2]-v)/.6
            actual[i] = now
            targets[i] = inverse(v,np.clip(min(now,sustained),-3.2,3.55))
    return actual,targets


def train(x,meta,targets,train_seeds):
    native = meta[:,7].astype(bool)
    active = np.isin(meta[:,0],train_seeds)
    tr = active & ~native
    est = GradientBoostingRegressor(loss="huber",n_estimators=85,learning_rate=.08,max_depth=3,
                                    min_samples_leaf=15,random_state=42).fit(x[tr],targets[tr])
    risk = GradientBoostingClassifier(n_estimators=80,learning_rate=.085,max_depth=3,min_samples_leaf=12,random_state=24)
    margin = meta[:,5] - meta[:,2] - .2*np.array([pedal_acceleration(v,t) for v,t in meta[:,2:4]])
    risk.fit(x[active],margin[active]>.1)
    return est,risk


def outputs(est,risk,x):
    return np.column_stack([est.predict(x),risk.predict_proba(x)[:,1]])


def measure(meta,x,p,actual,cut,fraction):
    windows=set()
    changes=unsafe=0
    gain=0.
    for row,features,(pred,prob),a in zip(meta,x,p,actual,strict=True):
        seed,frame,v,t,bound,reserve,_,native = row
        if not supported(features,prob,cut):
            continue
        new = round(project(v,t,bound,pred,fraction),2)
        if new <= t+.05 or new>bound:
            continue
        before = pedal_acceleration(v,t)
        after = min(pedal_acceleration(v,new),(bound-v)/.2)
        if after<=before:
            continue
        unsafe += int(v+.2*after>max(reserve,v+.2*before)+.005)
        if not native:
            gain += abs(before-a)-abs(after-a)
        if after-before>.1:
            changes+=1
            windows.add((seed,frame//300))
    return dict(n=len(meta),windows=len(windows),improvement=round(float(gain),5),commands=changes,risk=unsafe)


def forest(model):
    nodes=[];starts=[]
    for base in model.estimators_[:,0]:
        t=base.tree_
        starts.append(len(nodes))
        nodes.extend(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]]))
    return np.stack(nodes),np.array(starts,dtype="i8")


def run(root,archive,parent,out,stationary=False):
    with np.load(archive) as cached:
        x,meta=cached["x"],cached["meta"]
    actual,y=labels(root,meta)
    seeds=TEACHERS[:4]
    native=meta[:,7].astype(bool)
    targets={"inverse":y}
    if stationary:
        targets["wheel"]=np.clip(meta[:,6],-3.,2.5)
        for row,features in zip(meta,x,strict=True):
            row[4]=min(row[4],following_speed_after_step(row[2],features[1]-.5,0.,.2))
    trials=[]
    for label,t in targets.items():
        folds={}
        for k in seeds:
            take=(meta[:,0]==k)
            est,risk=train(x,meta,t,[s for s in seeds if s!=k])
            folds[k]=(meta[take],x[take],outputs(est,risk,x[take]),actual[take])
        for cut in ((.5,.7,.8,.85,.9,.95) if stationary else (.9,.95,.975,.99)):
            for fraction in (1.,.75,.5,.25):
                results={k:measure(*data,cut,fraction) for k,data in folds.items()}
                z=list(results.values())
                ok=(sum(g["windows"] for g in z)>=8 and sum(g["improvement"]>0 for g in z)>=3
                    and not any(g["risk"] or g["improvement"]<0 for g in z))
                trials.append(dict(label=label,cut=cut,fraction=fraction,folds=results,eligible=bool(ok),
                                   score=sum(g["improvement"] for g in z)))
    eligible=[r for r in trials if r["eligible"]]
    report=dict(source=hashlib.sha256(archive.read_bytes()).hexdigest(),trials=trials,passed=False)
    if eligible:
        best=max(eligible,key=lambda r:(r["score"],r["cut"]))
        cut,fraction=best["cut"],best["fraction"]
        est,risk=train(x,meta,targets[best["label"]],seeds)
        p=outputs(est,risk,x)
        masks=dict(train=np.isin(meta[:,0],seeds)&~native,validation=meta[:,0]==TEACHERS[4],
                   test=meta[:,0]==TEACHERS[5],native=native)
        results={g:measure(meta[m],x[m],p[m],actual[m],cut,fraction) for g,m in masks.items()}
        passed=all(not r["risk"] and (g=="native" or (r["windows"]>=2 and r["improvement"]>0))
                   for g,r in results.items())
        report.update(chosen=best,results=results,passed=bool(passed))
        if passed and not stationary:
            ck=out/"checkpoint";ck.mkdir(exist_ok=True)
            shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
            trees,offset=forest(est)
            aux,starts=forest(risk)
            rate=risk.init_.class_prior_[1]
            save_file(dict(forest=trees,offset=offset,parameters=np.array([est.init_.constant_.item(),est.learning_rate,fraction]),
                           confidence=aux,roots=starts,threshold=np.array([np.log(rate/(1-rate)),risk.learning_rate,cut])),
                      str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
            model=load(ck/FILE,ck/WEIGHTS)
            np.testing.assert_allclose([[infer(model,u),confidence(model,u)]for u in x],p,atol=1.e-12,rtol=0)
            report["reloaded"]=len(x)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report["passed"],len(eligible),report.get("results"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","archive","parent","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--stationary",action="store_true",help="Diagnostic only. Check room for a stationary leader plus 0.5 m without exporting a policy.")
    run(**vars(p.parse_args()))
