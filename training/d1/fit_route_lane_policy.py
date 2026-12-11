"""Fit native D1 to the sustained utility and safety of physically paired entry and return choices."""
import argparse,json,shutil
from collections import Counter
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from scipy.optimize import minimize
from scipy.special import expit
from collect_opportunity_windows import CFG
from demonstration_seeds import splits
from demonstrated_choices import extract
from drivers.local_vision.lane_decisions import FILE
from drivers.local_vision.route_lane_policy import SCHEMA,options,vector,predict
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from fit_lane_decisions import assemble
from teacher_queue_returns import sha


def prepare(sites,entries,returns,original,out):
    d=out/"data";media=out/"photos"
    for q in (d,media):q.mkdir(exist_ok=True,parents=True)
    for name,src in (("opportunities",sites),("archives",original)):
        p=media/name
        if not p.exists():p.symlink_to(src.resolve(),target_is_directory=True)
        if p.resolve()!=src.resolve():raise ValueError("Changed training media root")
    stats={}
    for group in ("train","validation","test"):
        rows=[];seen=set()
        def include(path,r,prefix,seed,mode):
            if r["seed"]!=seed or r["cases"]!=sha(path):raise ValueError("Changed branch measurements")
            for line in path.open():
                z=json.loads(line);i=z["input"];p=Path(i["image"]);key=seed,i["section"],i["frame"]
                if i["seed"]!=seed or key in seen or p.is_absolute() or ".." in p.parts:raise ValueError("Duplicate or misplaced training exposure")
                seen.add(key);i["image"]=str(Path(prefix)/p)
                names=i["menu"];straight,cs=options(names,i["state"]);target={k:b for k,b in z["target"]["arms"].items() if cs.get(k)==mode}
                if not straight or not target:continue
                rows.append(dict(input=i,target=dict(arms=target)))
        for s in CFG[group]:
            for sec in range(2*len(CFG["sites"])):
                f=sites/str(s)/str(sec);r=json.loads((f/"receipt.json").read_text())
                if r["section"]!=sec or r["source"]!=sha(f/"source-controls.json") or r["mode"]!=("return" if sec%2 else "entry"):
                    raise ValueError("Incorrect episode source")
                include(f/"cases.jsonl",r,"opportunities",s,r["mode"])
        if group=="train":
            for s in splits(True)["train"]:
                for root,mode in ((entries,"entry"),(returns,"return")):
                    f=root/str(s);r=json.loads((f/"receipt.json").read_text())
                    if r["partial"] or bool(r.get("returning"))!=(mode=="return"):raise ValueError("Wrong instructor cohort")
                    include(f/"cases.jsonl",r,"archives",s,mode)
        cnt=Counter()
        for z in rows:
            for k,b in z["target"]["arms"].items():
                mode=options(z["input"]["menu"],z["input"]["state"])[1][k];a=b["delta"]
                cnt[mode]+=1;cnt["useful"]+=int(a is not None and a>6);cnt["harmful"]+=int(a is not None and a< -6)
        stats[group]=dict(rows=len(rows),**cnt);(d/f"{group}.jsonl").write_text("".join(json.dumps(z)+"\n" for z in rows))
    return d,media,stats


def learn(rows, *, balance_windows=False, horizon_input=False):
    hh=np.stack([h/max(1e-8,np.linalg.norm(h)) for _,h,*_ in rows]).astype("f8")
    center=hh.mean(0);_,_,vv=np.linalg.svd(hh-center,full_matrices=False);basis=vv[:min(4,max(1,len(rows)//12))].T
    m=dict(center=center,basis=basis,spread=np.maximum(1e-4,((hh-center)@basis).std(0)))
    if horizon_input:m["horizonInput"]=np.array([1.])
    X=[];Y=[];ss=[];mult=[];windows=[]
    for n,h,s,p,branches,loc in rows:
        for k,b in branches.items():
            d=b["delta"];X.append(vector(n,h,s,p,k,m));ss.append(loc[0]);windows.append((loc[0],loc[1]))
            if d is None:label=np.nan
            elif abs(d)<=6:label=.5
            else:label=float(d>0)
            Y.append([label,float(not b["shift"]["valid"]),float(not b["keep"]["valid"])])
            mult.append(.25 if label==.5 else min(2.5,.65+abs(d or 0)/28))
    x=np.stack(X);y=np.array(Y);ss=np.array(ss);mult=np.array(mult)
    m["mean"]=x.mean(0);m["scale"]=np.maximum(.25,x.std(0))
    z=np.c_[np.ones(len(x)),np.clip((x-m["mean"])/m["scale"],-4.,4.)]
    seeds=sorted(set(ss));models=[]
    for reg in (.12,.6):
        bag=[]
        for omit in seeds:
            cols=[]
            for j in range(3):
                mask=(ss!=omit)&np.isfinite(y[:,j]);X=z[mask];Y=y[mask,j];sel=ss[mask]
                w=np.ones(len(Y)) if j else mult[mask].copy()
                if balance_windows:
                    # Repeated observations of one traffic opening share one vote.
                    groups=[windows[i] for i in np.flatnonzero(mask)]
                    for key in set(groups):
                        members=np.array([v==key for v in groups]);w[members]/=w[members].sum()
                for a in set(sel):w[sel==a]/=w[sel==a].sum()
                w/=w.sum()
                def loss(th):
                    v=X@th;pen=np.r_[.005, np.full(len(th)-1,reg)]*th
                    return w@(np.logaddexp(0,v)-Y*v)+.5*th@pen,X.T@(w*(expit(v)-Y))+pen
                fit=minimize(loss,np.zeros(z.shape[1]),jac=True,method="L-BFGS-B")
                if not fit.success:raise ValueError(fit.message)
                cols.append(fit.x)
            bag.append(np.stack(cols,axis=1))
        models.append((reg,dict(m,policyWeights=np.array(bag))))
    return models


def score(rows,m):
    c=Counter();sites=set();winningSeeds=set();value=0.;stages=Counter()
    for n,h,s,p,branches,loc in rows:
        old=n[int(np.argmax(p))];new=n[int(np.argmax(predict(n,h,s,p,m)))];c["queries"]+=1
        if new==old:continue
        thru,cs=options(n,s);bkey=new if new in cs else old
        if bkey not in branches or (old not in thru and new not in thru):
            c["unmeasuredChanges"]+=1;continue
        b=branches[bkey];to,other=("shift","keep") if new==bkey else ("keep","shift")
        c["changed"]+=1;stages[cs[bkey]]+=1
        if not b[to]["valid"]:
            c["unverifiedSelected"]+=1;c["incidentSelected"]+=int(bool(b[to]["incident"]));continue
        if not b[other]["valid"]:
            c["rescued"]+=1;continue
        if b["delta"] is None:c["unmeasuredChanges"]+=1;continue
        gain=b["delta"]*(1. if to=="shift" else -1.);value+=gain
        if gain>6:
            sites.add((loc[0],loc[1],loc[2]//600));winningSeeds.add(loc[0]);c["useful"]+=1
        if gain< -6:c["harmful"]+=1
    return dict(**c,stages=dict(stages),gainOverParent=value,winningWindows=len(sites),winningSeeds=len(winningSeeds))


def good(r):
    return r["winningWindows"]>=2 and r["winningSeeds"]>=2 and r["gainOverParent"]>0 and r.get("useful",0)>r.get("harmful",0) and not r.get("unverifiedSelected") and not r.get("unmeasuredChanges")


def run(sites,entries,returns,original,parent,out):
    d,media,stats=prepare(sites,entries,returns,original,out);rep=dict(passed=False,population=stats)
    def write():
        (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False))
        print(json.dumps({k:v for k,v in rep.items() if k!="validation"}),flush=True)
    if min(g["rows"] for g in stats.values())<3 or min(stats["train"].get(k,0) for k in ("useful","harmful"))<2:
        rep["reason"]="Insufficient signed outcomes or independent cases";write();return
    native=extract(media,d);base=ManeuverAdapter(parent);rows={k:assemble(v,base) for k,v in native.items()};best=None;log=[]
    for reg,m in learn(rows["train"]):
        for cut in (.53,.61,.7,.8):
            for risk in (.2,.4,.6):
                m["policyLimits"]=np.array([cut,risk,cut-.08]);r=score(rows["validation"],m)
                log.append(dict(reg=reg,cut=cut,risk=risk,**r));rank=r["gainOverParent"],r["winningWindows"],cut,-risk
                if good(r) and (best is None or rank>best[0]):best=rank,{k:v.copy() for k,v in m.items()},r
    rep["validation"]=log
    if not best:rep["reason"]="No safe measured improvement on both validation seeds";write();return
    _,m,validation=best;ck=out/"checkpoint";ck.mkdir(exist_ok=True)
    for f in parent.glob("*.safetensors"):shutil.copy2(f,ck/f.name)
    save_file({k:np.ascontiguousarray(v,"f8") for k,v in m.items()},str(ck/FILE),metadata={"parent":sha(ck/WEIGHTS),"schema":SCHEMA})
    restored=ManeuverAdapter(ck)
    for k,lst in native.items():
        for (n,h,s,p,*_),row in zip(lst,rows[k],strict=True):
            np.testing.assert_allclose(restored.predict(n,h,s,p),predict(n,h,s,row[3],m),rtol=0,atol=1e-9)
    test=score(rows["test"],m);rep.update(passed=good(test),independent=test,verifiedAfterReload=sum(map(len,native.values())),selectedValidation=validation)
    write()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("sites","entries","returns","original","parent","out"):p.add_argument(n,type=Path)
    run(**vars(p.parse_args()))
