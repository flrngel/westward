"""Learn a native pass preference on photographs from the exact completed-route policy."""
import argparse,hashlib,json,shutil
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from safetensors.numpy import save_file
from check_focus import frozen_model
from incumbent_pass_cases import GROUPS,check_arm,sha
from local_fit import infer,capture
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.pass_preference import pair,vector,predict,SCHEMA,FILE,NEW_SCHEMA,NEW_FILE


def reward(q):
    a,b=q["stay"],q["shift"]
    if a["markers"]!=b["markers"] or not all(check_arm(v) for v in (a,b)):return None
    diffs=[(120 if x is None else x)-(120 if y is None else y) for x,y in zip(a["firstAt"],b["firstAt"],strict=True) if x is not None or y is not None]
    if not diffs:return None
    return .7*diffs[-1]+.3*diffs[-2] if len(diffs)>1 else diffs[0]


def fit(rows,reg,veto,early=False):
    norm=np.stack([q[1]/max(1e-9,np.linalg.norm(q[1])) for q in rows]).astype("f8");ctr=norm.mean(axis=0);_,_,v=np.linalg.svd(norm-ctr,full_matrices=False)
    m=dict(center=ctr,direction=v[0],spread=np.array([max(.025,float(np.std((norm-ctr)@v[0])))]),reduceOnly=np.array([int(veto)]))
    if early:m["earlyOnly"]=np.ones(1)
    vals=[vector(*r[:4],m) for r in rows];xx=np.array([x for x,_ in vals]);base=np.array([z for _,z in vals]);dt=np.array([q[4] for q in rows]);y=.5+.47*np.tanh(dt/8)
    cnt=Counter(r[5] for r in rows);w=np.array([(.5+min(2,abs(r[4])/10))/cnt[r[5]] for r in rows]);w/=w.sum()
    def loss(c):
        z=base+xx@c
        return float(w@(np.logaddexp(0,z)-y*z)+.5*reg*(c@c)),xx.T@(w*(expit(z)-y))+reg*c
    m["beta"]=minimize(loss,np.zeros(xx.shape[1]),jac=True,method="L-BFGS-B").x;return m


def grade(rows,m):
    by=defaultdict(list);changes=0;improved=set();loss=0.
    for n,h,s,p,dt,seed,fr,raw in rows:
        old=n[np.argmax(p)];new=n[np.argmax(predict(n,h,s,p,m))]
        gain=dt*(1 if new.startswith("change_") else -1) if old!=new else 0.
        by[seed].append(gain);changes+=old!=new
        if gain>=2:improved.add(seed)
        loss=max(loss,-gain)
    scores=[float(np.mean(v)) for v in by.values()]
    return dict(seeds=len(scores),changes=changes,improvedSeeds=len(improved),returnSeconds=float(np.sum(scores)),worstLossS=loss)


def run(corpus,parent,out,sections=None,early=False):
    out.mkdir(parents=True,exist_ok=True);head=ManeuverAdapter(parent);sets={};model=None;pop={}
    for group,seeds in GROUPS.items():
        rows=[];total=0;prior=Counter()
        locations=[] if early else [(corpus,seed,corpus/str(seed)) for seed in seeds]
        if sections:
            from incumbent_route_cases import ROUTE_GROUPS,STATIONS
            if set(seeds)&set(ROUTE_GROUPS[group]):raise ValueError("Overlapping traffic")
            locations.extend((sections,seed,sections/str(seed)/str(idx*2)) for seed in ROUTE_GROUPS[group] for idx in range(len(STATIONS)))
        for images,seed,folder in locations:
            c=json.loads((folder/"receipt.json").read_text());f=folder/"cases.jsonl"
            if early and c.get("prospective") is not True:raise ValueError("Missing prospectively checked source")
            if c["seed"]!=seed or c["cases"]!=sha(f) or c["tape"]!=sha(folder/"drive.jsonl.gz"):raise ValueError("Changed sensor episode")
            for l in f.open():
                a=json.loads(l);i=a["input"];fr=a["frame"];side=a["side"];z=folder/f"{fr:07d}-{side}.json"
                if a["seed"]!=seed or sha(z)!=a["physical"]:raise ValueError("Unmatched branch label")
                q=json.loads(z.read_text());dt=reward(q["arms"])
                if not a["valid"] or dt is None:continue
                if not q["repeated"] or q["seed"]!=seed or q["frame"]!=fr:raise ValueError("Different physical return")
                if model is None:model=frozen_model()
                with capture(model.engine) as slot:d=infer(model,images,{**i,"frame":fr})
                n=tuple(i["menu"]);raw=np.array([d["probabilities"][k] for k in n]);h=slot["hidden"];s=i["state"];p=head.predict(n,h,s,raw);total+=1
                if pair(n,s,p) and (not early or "observedTraffic" in s["feasiblePaths"][pair(n,s,p)[1]]):
                    rows.append((n,h,s,p,dt,seed,fr,raw));prior[n[np.argmax(p)]]+=1
        sets[group]=rows;pop[group]=dict(measured=total,usable=len(rows),seeds=len({r[5] for r in rows}),originalChoices=prior)
    rep=dict(passed=False,population=pop);rs=sets["train"];ss=sorted({r[5] for r in rs})
    if len(ss)>=3 and all(len(sets[k])>=2 for k in ("validation","test")):
        cv=[];opts=[]
        for reg in (.035,.15,.6):
            for veto in (0,1):
                gs=[]
                for seed in ss:
                    m=fit([r for r in rs if r[5]!=seed],reg,veto,early);g=grade([r for r in rs if r[5]==seed],m)
                    gs.append(g["returnSeconds"]-.5*g["worstLossS"])
                score=float(np.mean(gs));cv.append([reg,veto,score])
                if score>0:opts.append((score,reg,veto))
        rep["heldTrafficSelection"]=cv
        if opts:
            _,reg,veto=max(opts);m=fit(rs,reg,veto,early);rep.update(selected=[reg,veto],train=grade(rs,m),validation=grade(sets["validation"],m),test=grade(sets["test"],m))
            val,test=rep["validation"],rep["test"]
            if min(val["returnSeconds"],test["returnSeconds"])>=0 and max(val["worstLossS"],test["worstLossS"])<=2 and val["improvedSeeds"]+test["improvedSeeds"]>=1:
                ck=out/"checkpoint";ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
                save_file({k:np.ascontiguousarray(v) for k,v in m.items()},str(ck/(NEW_FILE if early else FILE)),metadata=dict(schema=NEW_SCHEMA if early else SCHEMA,base=sha(ck/WEIGHTS)))
                if early:
                    plain=out/"untrained";plain.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,plain/WEIGHTS)
                    refs=dict(m,beta=np.zeros_like(m["beta"]))
                    save_file({k:np.ascontiguousarray(v) for k,v in refs.items()},str(plain/NEW_FILE),metadata=dict(schema=NEW_SCHEMA,base=sha(plain/WEIGHTS)))
                reload=ManeuverAdapter(ck)
                for rr in sets.values():
                    for n,h,s,p,dt,seed,fr,raw in rr:np.testing.assert_allclose(reload.predict(n,h,s,raw),predict(n,h,s,p,m),rtol=0,atol=1e-9)
                rep.update(passed=True,reloadRows=sum(map(len,sets.values())))
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("corpus","parent","out"):p.add_argument(k,type=Path)
    p.add_argument("--sections",type=Path)
    p.add_argument("--early",action="store_true")
    run(**vars(p.parse_args()))
