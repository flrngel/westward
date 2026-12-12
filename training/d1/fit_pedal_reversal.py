"""Distill avoidable throttle-to-brake sequences on real D1 camera drives."""
import argparse,hashlib,json,shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from sklearn.ensemble import GradientBoostingClassifier
from scipy.special import logit

from fit_wheel_response import forest,WEIGHTS,pedal_acceleration
from drivers.local_vision.rolling_release import release,load,infer,FILE,SCHEMA
from drivers.local_vision.rolling_pace import observation
from measure_corridor import camera_source,SECTIONS


def source_rows(root,seed):
    src,_=camera_source(root,seed,True)
    manifest=json.loads(src.with_suffix(".result.json").read_text())
    path=root/("round414" if seed==11003 else "round415")/f"labels/native-{seed}.json"
    with src.open("rb")as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=json.loads(path.read_text())["source"] or seed!=manifest["seed"] or seed==61583:
        raise ValueError("Mismatched independent original tape")
    commands=[]
    samples=[]
    with src.open() as f:
        for i,line in enumerate(f):
            q=json.loads(line)
            if q["observationFrame"]!=12*i:
                raise ValueError("Missing wheel interval")
            c=q["command"]
            commands.append(c["brake"])
            if q["decisionInterval"]["maneuver"]!="proceed" or c["throttle"]<.2:
                continue
            obs=q["observation"];scene=q["roadScene"]
            x=observation(obs,scene)
            if x is None:
                continue
            u,_=x
            v=obs["vehicle"]["wheelSpeedMps"]
            target=scene["plans"][1]["targetMps"]
            if release(u,v,target,-1.,0.,1.)>=target:
                continue
            samples.append((u,[seed,i,obs["routeEstimate"]["stationM"],v,target]))
    for x,meta in samples:
        i=meta[1]
        if i+6<len(commands):
            yield x,meta+[max(commands[i+1:i+7])]


def score(meta,estimate,cut):
    hit=meta[:,-1]>.05
    applied=estimate<=cut
    return dict(n=len(meta),base=float(hit.mean()),flagged=int(applied.sum()),
                correct=int((applied&hit).sum()),precision=float(hit[applied].mean())if applied.any()else 0.)


def fit(x,m,select):
    # Model the probability of staying off the brake. The native readout
    # stores a threshold on this logit so it can use the same release cap.
    return GradientBoostingClassifier(n_estimators=70,learning_rate=.07,max_depth=2,
                                       min_samples_leaf=8,random_state=56).fit(x[select],m[select,5]<=.05)


def run(root,parent,out):
    cache=out/"observations.npz"
    if not cache.is_file():
        pairs=[q for k in (11003,*SECTIONS)for q in source_rows(root,k)]
        np.savez_compressed(cache,x=np.stack([q[0]for q in pairs]),m=np.stack([q[1]for q in pairs]))
    with np.load(cache)as d:
        x,m=d["x"],d["m"]
    if set(m[:,0])!={11003,*SECTIONS}:
        raise ValueError("Unexpected traffic")
    fold=(m[:,2]//1000).astype(int)%4
    train=m[:,0]==11003
    y=np.zeros(len(x))
    for k in range(4):
        held=train&(fold==k)
        near=np.min(np.abs(m[held,1,None]-m[None,:,1]),axis=0)<=10
        est=fit(x,m,train&~near)
        y[held]=est.decision_function(x[held])
    trials=[dict(cut=float(logit(1.-p)),**score(m[train],y[train],logit(1.-p)))for p in (.55,.65,.75,.85)]
    options=[z for z in trials if z["precision"]>=.75 and z["precision"]>z["base"] and z["flagged"]>=20]
    report=dict(trials=trials,passed=False,source=hashlib.sha256(cache.read_bytes()).hexdigest())
    if options:
        best=max(options,key=lambda r:(r["correct"],r["precision"]))
        est=fit(x,m,train)
        pred=est.decision_function(x)
        groups={name:score(m[take],pred[take],best["cut"])for name,take in
                (("departures",np.isin(m[:,0],[439031,367021])),("section",m[:,0]==481091))}
        good=all(r["correct"]>=2 and r["precision"]>r["base"] for r in groups.values())
        report.update(best=best,groups=groups,passed=good)
        if good:
            ck=out/"checkpoint";ck.mkdir(exist_ok=True)
            shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
            tree,offset=forest(est)
            bias=np.log(est.init_.class_prior_[1]/est.init_.class_prior_[0])
            save_file(dict(forest=tree,offset=offset,parameters=np.array([bias,est.learning_rate,0.]),
                           policy=np.array([best["cut"],1.])),str(ck/FILE),
                      metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
            live=load(ck/FILE,ck/WEIGHTS)
            np.testing.assert_allclose([infer(live,v)for v in x],pred,atol=1e-12,rtol=0)
            for u,row,z in zip(x,m,pred,strict=True):
                v,t=row[3:5]
                new=release(u,v,t,z,*live["policy"])
                if not v<=new<=t or pedal_acceleration(v,new)>pedal_acceleration(v,t):
                    raise ValueError("Invalid throttle response")
            report["reloaded"]=len(x)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","parent","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
