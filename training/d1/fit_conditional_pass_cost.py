"""Learn a sparse numerical D1 residual only where a repeatable physical time loss transfers between traffic seeds."""
import argparse,itertools,json,shutil
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from safetensors.numpy import save_file
from fit_passing_cost import cases,stats,evaluate
from incumbent_pass_cases import sha
from drivers.local_vision.passing_cost import REGION_FILE,REGION_SCHEMA,correction,load_regions
from drivers.local_vision.maneuver_features import WEIGHTS


def train_region(rows,key,minimum,axes,bounded=False):
    sub=[r for r in rows if tuple(r[1][:2])==key]
    if len(set(r[0] for r in sub))<minimum:return None
    x=np.stack([r[1] for r in sub]);time=np.asarray([r[2] for r in sub]);ids=np.array([r[0] for r in sub])
    bounds=np.tile(np.array([[-1e9],[1e9]]),(1,9));bounds[:,0]=key[0];bounds[:,1]=key[1];allbounds=[bounds]
    # Candidate cuts are learned from the training inputs for this fold. No map coordinates, route IDs or seeds are features.
    for dim in axes:
        for at in np.unique(np.quantile(x[:,dim],[.25,.5,.75])):
            for sign in (0,1):
                b=bounds.copy();b[sign,dim]=at;allbounds.append(b)
    best=None
    for i,b in enumerate(allbounds):
        ok=np.all((x>=b[0])&(x<=b[1]),axis=1);seeds=np.unique(ids[ok])
        if len(seeds)<minimum or np.any(time[ok]>3) or np.count_nonzero(time[ok]<-4)<2:continue
        avg=np.array([np.mean(time[ok&(ids==s)]) for s in seeds])
        prob=np.array([np.mean(expit(time[ok&(ids==s)]/6.)) for s in seeds])
        # Regularize the paired-action likelihood with an undecided prior seed.
        p=(prob.sum()+.5)/(len(seeds)+1);delta=float(logit(p))
        if delta>=-.25:continue
        objective=float(np.sum(np.minimum(30.,-avg))-.75*(i!=0));rank=(objective,len(seeds),-i)
        if bounded:
            # A local action cost gives no evidence about a shorter/longer passing lane never observed here.
            # Express the domain in the native one-metre and 0.1-second navigation precision.
            b=b.copy()
            for j,scale,quantum in ((2,85.,1.0),(3,8.,.1)):
                lo,hi=scale*np.expm1([x[ok,j].min(),x[ok,j].max()])
                b[0,j]=max(b[0,j],np.log1p(max(0.,lo-quantum)/scale))
                b[1,j]=min(b[1,j],np.log1p((hi+quantum)/scale))
        if best is None or rank>best[0]:best=(rank,b,delta)
    return None if best is None else best[1:]


def make(items):
    return dict(regions=np.stack([v[0] for v in items]) if items else np.empty((0,2,9)),penalties=np.array([v[1] for v in items]))


def run(archive,bridge,parent,out,bounded=False,route_sections=None):
    out.mkdir(parents=True,exist_ok=True);sets=cases(archive,bridge,route_sections=route_sections);tr=sets["train"];items=[];recs=[]
    for key in itertools.product((0,1),repeat=2):
        sub=[r for r in tr if tuple(r[1][:2])==key];seeds={r[0] for r in sub}
        if len(seeds)<4:continue
        trials=[]
        for minimum in (3,4,5):
            for axes in ((2,3),(2,3,4,5)):
                pred=[]
                for hold in sorted(seeds):
                    b=train_region([r for r in sub if r[0]!=hold],key,minimum,axes,bounded)
                    m=make([b] if b else [])
                    pred.extend((r,correction(r[1],m)) for r in sub if r[0]==hold)
                z=stats(pred);trials.append((z["scoreS"]-2*z["worstHarmS"],minimum,axes,z))
        score,minimum,axes,g=max(trials,key=lambda v:(v[0],v[1],-len(v[2])))
        b=train_region(sub,key,minimum,axes,bounded)
        use=bool(b and score>0 and g["avoidedCost"]>0 and g["worstHarmS"]<=3 and g["untouchedUsefulPasses"]==g["usefulPasses"])
        if use:items.append(b)
        recs.append(dict(side=key[0],nearSignal=key[1],selected=use,minimum=minimum,axes=axes,cv=g))
    m=make(items);splits={k:evaluate(m,rows) for k,rows in sets.items()};v,t=splits["validation"],splits["test"]
    ok=bool(items and min(v["scoreS"],t["scoreS"])>=0 and max(v["worstHarmS"],t["worstHarmS"])<=3 and v["avoidedCost"]+t["avoidedCost"]>=1 and min(v["usefulPasses"],t["usefulPasses"])>=1 and all(z["untouchedUsefulPasses"]==z["usefulPasses"] for z in (v,t)))
    rep=dict(passed=ok,bounded=bounded,groups=recs,splits=splits,trainSeeds=sorted({r[0] for r in tr}),sourceHashes={k:sha(archive/(k+".jsonl")) for k in sets})
    if route_sections is not None:
        rep["sectionReceipts"]={str(p.relative_to(route_sections)):sha(p) for p in sorted(route_sections.glob("*/*/receipt.json"))}
    if ok:
        ck=out/"checkpoint";ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
        save_file(m,str(ck/REGION_FILE),metadata=dict(schema=REGION_SCHEMA,base=sha(ck/WEIGHTS)));reloaded=load_regions(ck/REGION_FILE,ck/WEIGHTS)
        for rows in sets.values():
            for _,x,_,_,_ in rows:
                if correction(x,m)!=correction(x,reloaded):raise ValueError("Changed logit bias on reload")
        rep["reloadRows"]=sum(map(len,sets.values()));rep["fittedRegions"]=[dict(lower=b[0].tolist(),upper=b[1].tolist(),delta=d) for b,d in items]
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","bridge","parent","out"):p.add_argument(k,type=Path)
    p.add_argument("--bounded",action="store_true");p.add_argument("--route-sections",type=Path)
    run(**vars(p.parse_args()))
