"""Fit the smallest warranted moving-queue speed, with a strict no-false-release criterion."""
import argparse,gzip,hashlib,json,math,shutil
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from safetensors.numpy import save_file
from drivers.local_vision.queue_velocity import expand,load,probability,FILE,SCHEMA
from drivers.local_vision.maneuver_features import WEIGHTS
from label_body_motion import SEEDS
def target(r):return min(r["trueNextMinimum"],r["trueNow"])>=1.30
def fit(rs,leaf):
    y=np.array([target(r) for r in rs]);gs=[(q["seed"],q["physicalTrack"],v)for q,v in zip(rs,y)];hi=Counter(gs);w=np.array([1/np.sqrt(hi[k])for k in gs]);return GradientBoostingClassifier(n_estimators=45,max_depth=2,min_samples_leaf=leaf,learning_rate=.08,random_state=2).fit(expand([q["x"]for q in rs]),y,sample_weight=w/w.mean())
def measure(rs,p,c):
    y=np.array([target(r)for r in rs]);on=p>=c;return dict(rows=len(rs),actuallyRolling=int(sum(y)),stationary=int(sum(min(q["trueNow"],q["trueNextMinimum"])<.45 for q in rs)),approvals=int(on.sum()),falseStarts=int((on&~y).sum()),queues=len({(q["seed"],q["physicalTrack"])for q,v in zip(rs,on)if v}),sourceVeto=sum(bool(q["veto"]and v)for q,v in zip(rs,on)))
def run(labels,parent,out):
    rs=[];out.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        with gzip.open(labels/f"{seed}.jsonl.gz","rt")as fp:
            for l in fp:
                r=json.loads(l);x=r["x"]
                if x[0]<=1.8 and 2.7<x[2]<5 and x[3]<=1.25 and not x[13]:rs.append(r)
    tr=[q for q in rs if q["seed"]in SEEDS[:4]];choices=[]
    for leaf in (5,9,15):
        rows=[];p=[]
        for s in SEEDS[:4]:
            a=[z for z in tr if z["seed"]==s];m=fit([z for z in tr if z["seed"]!=s],leaf);rows+=a;p+=list(m.predict_proba(expand([q["x"]for q in a]))[:,1])
        cut=max(.51,np.nextafter(max(v for q,v in zip(rows,p) if not target(q)),1.));g=measure(rows,np.array(p),cut)
        if not g["falseStarts"] and g["queues"]>=3 and g["sourceVeto"]>0:choices.append(((g["queues"],g["sourceVeto"],g["approvals"],leaf),leaf,cut,g))
    rep=dict(passed=False,settingsConsidered=len(choices))
    if choices:
        rank,leaf,cut,g=max(choices,key=lambda a:a[0]);m=fit(tr,leaf);stats={}
        for k,seeds in (("train",SEEDS[:4]),("validation",SEEDS[4:5]),("test",SEEDS[5:])):
            a=[r for r in rs if r["seed"]in seeds];stats[k]=measure(a,m.predict_proba(expand([q["x"]for q in a]))[:,1],cut)
        ok=all(z["falseStarts"]==0 and z["actuallyRolling"]>3 and z["stationary"]>3 and z["queues"]>=2 and z["sourceVeto"]>=1 for z in stats.values());rep.update(passed=ok,leaf=leaf,minimumProbability=float(cut),cv=g,stats=stats)
        if ok:
            ck=out/"checkpoint";ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS);values=[];starts=[]
            for tree in m.estimators_[:,0]:
                t=tree.tree_;starts.append(len(values));values.extend(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]]))
            prior=m.init_.class_prior_[1];pack=dict(trees=np.array(values,"f8"),starts=np.array(starts,"i8"),params=np.array([math.log(prior/(1-prior)),m.learning_rate,cut]))
            b=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest();save_file(pack,str(ck/FILE),metadata=dict(schema=SCHEMA,base=b));mm=load(ck/FILE,ck/WEIGHTS)
            np.testing.assert_allclose([probability(mm,q["x"])for q in rs],m.predict_proba(expand([q["x"]for q in rs]))[:,1],atol=1e-12,rtol=0);rep["reloadRows"]=len(rs)
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("labels","parent","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
