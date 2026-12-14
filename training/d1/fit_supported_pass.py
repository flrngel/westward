"""Post-train a camera-conditioned D1 pass preference with leave-traffic-out agreement."""
import argparse,json,shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file
from demonstrated_choices import extract
from drivers.local_vision.entry_progress import pair
from drivers.local_vision.supported_pass import context,weights,predict,validate,SCHEMA
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from fit_entry_progress import evidence
from fit_lane_decisions import assemble
from teacher_queue_returns import sha


def fit(rows,bw,reg):
    rr=[r for r in rows if evidence(r) is not None];inds={s:i for i,s in enumerate(sorted({r[-1][0] for r in rr}))}
    g=np.array([inds[r[-1][0]] for r in rr]);xx=[];hh=[];base=[];y=[];cnt=Counter(r[-1][:2] for r in rr)
    sw=np.array([1./cnt[r[-1][:2]] for r in rr])
    for n,h,s,p,b,loc in rr:
        x,pr=context(n,s,pair(n,s,p),p);xx.append(x);base.append(pr);hh.append(h/max(1e-8,np.linalg.norm(h)))
        a,d=evidence((n,h,s,p,b,loc))
        y.append(.5+.47*np.tanh((.3*a+.7*d)/55))
    for v in set(g):sw[g==v]/=sw[g==v].sum()
    m=dict(passContexts=np.asarray(xx),passEmbeddings=np.array(hh,"f8"),passBandwidth=np.array([bw]),
           passGroups=g,nativeMenuOnly=np.ones(1),horizonInput=np.ones(1))
    k=np.stack([weights(x,h,m) for x,h in zip(xx,hh,strict=True)]);base=np.asarray(base);y=np.asarray(y);allcoef=[]
    for v in sorted(set(g)):
        ids=np.flatnonzero(g!=v);kk=k[np.ix_(ids,ids)];p=base[ids];target=y[ids];w=sw[ids]/sw[ids].sum()
        def loss(c):
            z=p+kk@c
            return float(w@(np.logaddexp(0,z)-target*z)+.5*reg*(c@c)),kk.T@(w*(expit(z)-target))+reg*c
        b=np.zeros(len(g));b[ids]=minimize(loss,np.zeros(len(ids)),jac=True,method="L-BFGS-B").x;allcoef.append(b)
    m["passLogits"]=np.array(allcoef);validate(m);return m


def measure(rows,m):
    vals=defaultdict(list);changed=missing=0
    for r in rows:
        n,h,s,p,_,loc=r;old=n[np.argmax(p)];new=n[np.argmax(predict(n,h,s,p,m))];d=evidence(r);val=[0.,0.]
        if old!=new:
            changed+=1
            if d is None:missing+=1;continue
            val=np.asarray(d)*(1 if new.startswith("change_") else -1)
        vals[loc[:2]].append(val)
    mv=np.array([np.mean(a,axis=0) for a in vals.values()])
    return dict(changes=changed,unsupported=missing,windows=len(mv),positive=int(sum(min(a)>6 for a in mv)),
        harmful=int(sum(min(a)<-6 for a in mv)),gainM=float(np.mean(mv,axis=1).sum()),downsideM=float(np.maximum(0.,-mv.mean(axis=1)).sum()))


def run(data,photos,parent,out):
    out.mkdir(parents=True,exist_ok=True);head=ManeuverAdapter(parent);raw=extract(photos,data)
    sets={g:assemble(q,head) for g,q in raw.items()};train=sets["train"];ss=sorted({r[-1][0] for r in train})
    if 61583 in {r[-1][0] for rows in sets.values() for r in rows}:raise ValueError("Scored traffic in dataset")
    audit=[];opts=[]
    for bw in (2.,5.):
        for reg in (.025,.1):
            scores=[]
            for seed in ss:
                m=fit([r for r in train if r[-1][0]!=seed],bw,reg)
                v=measure([r for r in train if r[-1][0]==seed],m)
                scores.append((v["gainM"]-v["downsideM"])/max(1,v["windows"]))
            score=float(np.mean(scores));audit.append([bw,reg,score])
            if score>0:opts.append((score,reg,bw))
    rep=dict(passed=False,selection=audit)
    if opts:
        score,reg,bw=max(opts);m=fit(train,bw,reg);rep.update(selected=[bw,reg],training=measure(train,m))
        def ok(g):
            z=rep[g]=measure(sets[g],m)
            return z["gainM"]>=12 and z["positive"]>0 and z["harmful"]==0 and z["unsupported"]==0
        if ok("validation") and ok("test"):
            ck=out/"checkpoint";ck.mkdir(exist_ok=True)
            for f in parent.glob("*.safetensors"):shutil.copy2(f,ck/f.name)
            save_file({k:np.ascontiguousarray(v) for k,v in m.items()},str(ck/FILE),metadata=dict(schema=SCHEMA,parent=sha(ck/WEIGHTS)))
            reload=ManeuverAdapter(ck)
            for g,rs in raw.items():
                for (n,h,s,p,*_),t in zip(rs,sets[g],strict=True):
                    np.testing.assert_allclose(reload.predict(n,h,s,p),predict(n,h,s,t[3],m),atol=1e-9,rtol=0)
            rep.update(passed=True,verifiedAfterReload=sum(map(len,raw.values())))
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","photos","parent","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
