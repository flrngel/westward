"""Fit legal pass decisions in the parent model's actual answer space, scored by paired travel time."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.passing_cost import features,THROUGH


def read(src,parent):
    groups={}
    seen=set()
    for split in ("train","validation","test"):
        path=src/(split+".jsonl")
        digest=hashlib.sha256(path.read_bytes()+(parent/WEIGHTS).read_bytes()).hexdigest()
        data=np.load(src/(split+"-"+digest+".npz"))["scores"]
        rows=[]
        for q,slot in zip(map(json.loads,path.open()),data,strict=True):
            ex=q["input"];seed=ex["seed"]
            if seed==61583 or seed in seen:
                raise ValueError("Non-independent traffic")
            s=ex["state"];names=tuple(s["feasiblePaths"]);probs=slot[:len(names)]
            if names[np.argmax(probs)] not in (*THROUGH,q["name"]):
                continue
            rows.append((names,probs,s,q["name"],q["geometry"],slot[12:],q["seconds"],seed))
        seen.update(x[-1] for x in rows)
        groups[split]=rows
    return groups


def vector(row,context):
    names,p,s,n,g,h=row[:6]
    stay=max((k for k in THROUGH if k in names),key=lambda k:p[names.index(k)])
    a,b=names.index(stay),names.index(n)
    y=np.log(max(1e-8,p[b])/max(1e-8,p[a]))
    x=features(s,n,g);geom=s["feasiblePaths"]
    advantage=geom[n]["inThreeSecondsM"][1]-geom[stay]["inThreeSecondsM"][1]
    pace=geom[n]["targetMph"]-geom[stay]["targetMph"]
    activation=(h/max(1e-9,np.linalg.norm(h))-context["mean"])@context["projection"]
    a1=float(geom[n].get("fasterTrafficApproachingFromBehind",False))
    f=np.r_[1.,x[1],x[2]-1.,x[3]-1.,x[4]-.5,x[5]-.5,x[6],x[8],a1,
            np.clip(advantage/8.,-2,2),np.clip(pace/8.,-2,2),np.clip(y,-2,2),
            np.clip(activation,-2,2)]
    return f,a,b,y


def learn(rows,reg,ncols):
    raw=np.array([r[5] for r in rows],dtype=np.float64)
    raw/=np.maximum(1e-9,np.linalg.norm(raw,axis=1,keepdims=True))
    data=raw-raw.mean(axis=0)
    # Factor the smaller Gram matrix once per traffic fold.
    _,e,vectors=np.linalg.svd(data,full_matrices=False)
    basis=vectors[:2].T/np.maximum(.025,e[:2]/np.sqrt(len(rows)))
    ctx=dict(mean=raw.mean(axis=0),projection=basis)
    pairs=[vector(r,ctx) for r in rows]
    priors=np.array([q[-1]for q in pairs])
    design=np.stack([q[0][:ncols]for q in pairs])
    dt=np.clip([r[-2]for r in rows],-40.,40.)
    fraction=np.clip(np.abs(dt)/8.,0.,1.)
    targets=expit(priors)*(1.-fraction)+fraction*expit(dt/5.)
    freq=Counter(r[-1]for r in rows)
    w=np.array([(1.+abs(t)/10.)/freq[r[-1]] for t,r in zip(dt,rows)])
    w/=w.sum()
    def loss(beta):
        z=priors+design@beta
        return float(w@(np.logaddexp(0.,z)-targets*z)+reg*.5*(beta@beta)),design.T@(w*(expit(z)-targets))+reg*beta
    res=minimize(loss,np.zeros(ncols),jac=True,method="L-BFGS-B")
    if not res.success:
        raise ValueError(res.message)
    return dict(**ctx,beta=res.x)


def outcome(row,m):
    names,p,s,n,g,h,seconds,seed=row
    x,i,j,z=vector(row,m);b=m["beta"]
    rate=expit(z+np.clip(x[:len(b)]@b,-1.8,1.8))
    # Concentrate only the original pair's probability; leave safety choices untouched.
    a=np.array(p,copy=True);mass=p[i]+p[j];a[i]=mass*(1.-rate);a[j]=mass*rate
    if np.argmax(a) not in (i,j):a=p
    changed=int(np.argmax(a)==j)-int(np.argmax(p)==j)
    return seed,changed,float(changed*seconds)


def grade(seq):
    values=defaultdict(list);n=changed=0;worst=0.;improved=set()
    for seed,c,t in seq:
        n+=1;changed+=abs(c);values[seed].append(t);worst=max(worst,-t)
        if t>2:improved.add(seed)
    return dict(n=n,changed=changed,seedsWithMaterialGains=len(improved),
                seconds=round(sum(np.mean(a)for a in values.values()),3),largestLoss=round(worst,3))


def run(src,parent,out):
    groups=read(src,parent);tr=groups["train"];seeds=sorted(set(r[-1]for r in tr))
    trials=[]
    for width in (4,12,14):
        for decay in (.03,.12,.5):
            pairs=[]
            for k in seeds:
                m=learn([r for r in tr if r[-1]!=k],decay,width)
                pairs.extend(outcome(r,m)for r in tr if r[-1]==k)
            trials.append(dict(width=width,decay=decay,cv=grade(pairs)))
    ok=[a for a in trials if a["cv"]["seconds"]>0 and a["cv"]["seedsWithMaterialGains"]>=2 and a["cv"]["largestLoss"]<=3.]
    result=dict(groups={k:len(v)for k,v in groups.items()},trials=trials,passed=False)
    if ok:
        best=max(ok,key=lambda a:(a["cv"]["seconds"],a["decay"],-a["width"]))
        m=learn(tr,best["decay"],best["width"])
        scores={k:grade(outcome(r,m)for r in rows)for k,rows in groups.items()}
        good=(all(v["largestLoss"]<=3 and v["seconds"]>=0 for v in scores.values())
              and scores["validation"]["seconds"]+scores["test"]["seconds"]>0)
        result.update(scores=scores,selected=best,passed=good)
        if good:
            np.savez_compressed(out.with_suffix(".npz"),**m)
    out.write_text(json.dumps(result,indent=2))
    print(result["groups"],result.get("scores"),result["passed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("src","parent","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
