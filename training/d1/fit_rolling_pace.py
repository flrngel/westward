"""Clone a one-second through-traffic wheel-speed target with independent physical labels."""
import argparse
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier

from drivers.local_vision.rolling_pace import observation, project, infer, load, confidence, supported, FILE, SCHEMA
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.trajectory_planner import pedal_acceleration
from drivers.local_vision.cruise import following_speed_after_step
from measure_corridor import TEACHERS, SECTIONS, camera_source


def dataset(root, seed, native):
    src,_ = camera_source(root,seed,native)
    folder = root/("round415" if seed in SECTIONS else "round414")/"labels"
    name = ("native-" if native else "instructor-")+str(seed)
    manifest = json.loads((folder/(name+".json")).read_text())
    if native:
        with src.open("rb") as f:
            source = hashlib.file_digest(f,"sha256").hexdigest()
    else:
        receipts = json.loads((src.parent/"complete.json").read_text())
        source = receipts["source"]
        with gzip.open(src,"rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != receipts["cameraArchive"]["sha256"]:
                raise ValueError("Changed camera input")
        with gzip.open(src.parent/"teacher-motion.jsonl.gz") as f:
            tape = {q["frame"]:q for q in map(json.loads,f)}
    if source != manifest["source"] or manifest["seed"] != seed or seed == 61583:
        raise ValueError("Invalid physical labels")
    with gzip.open(folder/(name+".jsonl.gz")) as f:
        truth = {q["frame"]:q for q in map(json.loads,f)}
    with (src.open() if native else gzip.open(src)) as f:
        for row in map(json.loads,f):
            fr = row["observationFrame" if native else "frame"]
            if fr not in truth:
                continue
            s = row["roadScene" if native else "scene"]
            pair = observation(row["observation"],s)
            if pair is None:
                continue
            x,bound = pair
            q = truth[fr]
            v,front = q["speed"],q["meters"]
            measured = max(0.,min((d-front)/dt for d,dt in zip(q["future"],(.2,.4,.6,1.))))
            maxv = following_speed_after_step(v,front,measured,.2)
            target = s["plans"][1]["targetMps"]
            y = 0.
            if not native:
                tr = tape[fr]
                if row["pixels"] != tr["pixels"] or len(tr["arc"]) < 5:
                    raise ValueError("Unpaired instructor")
                y = np.mean([z[2] for z in tr["arc"][1:5]]) - v
            yield x, (seed,fr,v,target,bound,maxv,y)


def evaluate(meta,p,fraction):
    moves = []
    for row,delta in zip(meta,p,strict=True):
        seed,fr,v,t,b,m,y = row
        new = project(v,t,b,delta,fraction)
        a,after,label = [pedal_acceleration(v,z) for z in (t,new,v+y)]
        before = abs(a-label)
        missing = max(0.,v+.2*a-m)
        extra = max(0.,v+.2*after-m)-missing
        moves.append([after-a, before, abs(after-label),extra,new-t,seed,fr])
    a,b,c,e,dt,ss,ff = np.asarray(moves).T
    return dict(n=len(a),commands=int(sum(a>.1)),windows=len(set(zip(ss[a>.1],ff[a>.1]//300))),
                error=float(np.mean(b)),fit=float(np.mean(c)),risk=int(sum(e>.005)),
                worst=float(np.max(e)),delta=float(sum(a)*.2))


def run(root,parent,out):
    arrays = out/"pace.npz"
    if not arrays.exists():
        data = []
        for seed,native in ([(i,False)for i in TEACHERS]+[(i,True)for i in (11003,*SECTIONS)]):
            part = list(dataset(root,seed,native))
            data.extend((x,(*m,int(native))) for x,m in part)
            print(seed,native,len(part),flush=True)
        np.savez_compressed(arrays,x=np.stack([r[0]for r in data]),meta=np.array([r[1]for r in data]))
    pack=np.load(arrays)
    x,meta=pack["x"],pack["meta"]
    # Native controls are never used as imitation targets.
    native = meta[:,7].astype(bool)
    meta=meta[:,:7]
    masks = {"train":np.isin(meta[:,0],TEACHERS[:4]) & ~native,"validation":meta[:,0]==TEACHERS[4],"test":meta[:,0]==TEACHERS[5],"native":native}
    fit=masks["train"]
    est=GradientBoostingRegressor(loss="huber",n_estimators=85,learning_rate=.08,max_depth=3,min_samples_leaf=15,random_state=42).fit(x[fit],np.clip(meta[fit,-1],-3.,2.5))
    yp=est.predict(x)
    auxiliary = fit | (native & (meta[:,0]==11003))
    margin = meta[:,5] - meta[:,2] - .2*np.array([pedal_acceleration(v,t) for v,t in meta[:,2:4]])
    confidence_model = GradientBoostingClassifier(n_estimators=80,learning_rate=.085,max_depth=3,min_samples_leaf=12,random_state=24)
    confidence_model.fit(x[auxiliary],margin[auxiliary]>.1)
    prob=confidence_model.predict_proba(x)[:,1]
    cut=.95
    meta=meta.copy()
    meta[[not supported(u,p,cut) for u,p in zip(x,prob)],4]=0
    results={}
    for fraction in (1.,.75,.5,.25):
        grades={k:evaluate(meta[v],yp[v],fraction) for k,v in masks.items()}
        grades['native'].pop('fit')
        grades['native'].pop('error')
        results[fraction]=grades
    report=dict(sweeps=results,passed=False)
    chosen=next((p for p,z in results.items()if all(z[k]["fit"]<z[k]["error"] and not z[k]["risk"] and z[k]["commands"]>=10 for k in ("train","validation"))),None)
    if chosen is not None:
        z=results[chosen]
        report.update(fraction=chosen,passed=not(z["test"]["risk"] or z["native"]["risk"]) and z["test"]["fit"]<z["test"]["error"] and z["test"]["windows"]>=2)
    if report["passed"]:
        ck=out/"checkpoint";ck.mkdir(exist_ok=True)
        shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
        nodes=[];roots=[]
        for model in est.estimators_[:,0]:
            t=model.tree_;roots.append(len(nodes))
            nodes.extend(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]]))
        params=np.array([est.init_.constant_.item(),est.learning_rate,chosen])
        trees=[];offset=[]
        for model in confidence_model.estimators_[:,0]:
            t=model.tree_;offset.append(len(trees))
            trees.extend(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]]))
        share=confidence_model.init_.class_prior_[1]
        thresholds=np.array([np.log(share/(1-share)),confidence_model.learning_rate,cut])
        save_file(dict(forest=np.stack(nodes),offset=np.asarray(roots,"i8"),parameters=params,
                       confidence=np.stack(trees),roots=np.asarray(offset,"i8"),threshold=thresholds),str(ck/FILE),
                  metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
        reread=load(ck/FILE,ck/WEIGHTS)
        np.testing.assert_allclose([infer(reread,v) for v in x],yp,atol=1e-12,rtol=0)
        np.testing.assert_allclose([confidence(reread,v) for v in x],prob,atol=1e-12,rtol=0)
        report["reloaded"]=len(x)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report["passed"],chosen)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","parent","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
