"""Use independent measured returns to learn when the original D1 can favor a useful optional pass."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from fit_passing_cost import cases
from drivers.local_vision.queue_preference import features


def fit(data,group,cols,min_seeds):
    data=[r for r in data if tuple(r[1][:2])==group]
    if len({r[0] for r in data})<min_seeds:return None
    x=np.stack([r[1] for r in data]);seed=np.array([r[0] for r in data]);dt=np.array([r[2] for r in data])
    # One measured distinction or two different sources of evidence, always learned on train traffic only.
    masks=[((),np.ones(len(x),bool))]
    for j in cols:
        for t in np.unique(np.quantile(x[:,j],(.25,.5,.75))):
            if x[:,j].max()==x[:,j].min():continue
            masks.extend([(((j,0,float(t)),),x[:,j]>=t),(((j,1,float(t)),),x[:,j]<=t)])
    best=None
    for i,(cl,a) in enumerate(masks):
        for cl2,b in masks[i:]:
            if cl and cl2 and cl[0][0]==cl2[0][0] and cl!=cl2:continue
            clauses=tuple(dict.fromkeys(cl+cl2));ok=a&b;seeds=np.unique(seed[ok]);signals=dt[ok]
            if len(seeds)<min_seeds or sum(signals>=4)<2 or min(signals,default=0)<-3:continue
            if len(np.unique(seed[ok&(dt>=4)]))<2:continue
            avg=np.asarray([np.mean(dt[ok&(seed==s)]) for s in seeds]);p=np.mean([np.mean(expit(dt[ok&(seed==s)]/6.))for s in seeds])
            delta=logit((p*len(seeds)+.5)/(len(seeds)+1))
            if delta<=.25:continue
            score=np.sum(np.minimum(30.,avg))-1.5*len(clauses)
            if best is None or score>best[0]:
                lo=np.full(x.shape[1],-1e9);hi=-lo.copy();lo[:2]=hi[:2]=group
                for j,op,t in clauses:
                    if op==0:lo[j]=t
                    else:hi[j]=t
                # Prevent extrapolation in the core physical support (the run and duration available to rejoin).
                for j,s,q in ((2,85,1.),(3,8,.1)):
                    l,u=s*np.expm1([x[ok,j].min(),x[ok,j].max()]);lo[j]=max(lo[j],np.log1p(max(0,l-q)/s));hi[j]=min(hi[j],np.log1p((u+q)/s))
                best=(score,lo,hi,float(delta),clauses)
    return None if best is None else best[1:]


def readout(r,items):
    x=r[1]
    return max([0.]+[d for lo,hi,d,_ in items if np.all(x>=lo) and np.all(x<=hi)])


def grade(scored):
    by={};worst=0.;good=0;rewards=[]
    for r,delta in scored:
        dt=r[2];values=[dt if delta>m else 0. for m in (.25,.65,1.15)]
        g=float(np.mean(values));by.setdefault(r[0],[]).append(g);worst=max(worst,-min(values));good+=int(delta>.65 and dt>=4);rewards.append(g)
    return dict(rows=len(scored),scoreS=sum(float(np.mean(v)) for v in by.values()),worstHarmS=worst,correctPositive=good,changes=sum(v!=0 for v in rewards))


def run(archive,bridge,out,route_sections=None):
    out.mkdir(parents=True,exist_ok=True);sets=cases(archive,bridge,features,route_sections);tr=sets["train"];items=[];groups=[]
    # Compare lane geometry alone against measured queues and tracking reliability before looking at held-out traffic.
    for group in itertools.product((0,1),repeat=2):
        sub=[r for r in tr if tuple(r[1][:2])==group];seeds={r[0] for r in sub}
        if len(seeds)<4:continue
        trials=[]
        for minimum in (3,4):
            for cols in ((2,3,4,5),(2,3,5,9,10,12,15,16,17,19,22,23,24)):
                checks=[]
                for s in seeds:
                    m=fit([r for r in sub if r[0]!=s],group,cols,minimum)
                    checks.extend((r,readout(r,[m] if m else [])) for r in sub if r[0]==s)
                g=grade(checks);trials.append((g["scoreS"]-2*g["worstHarmS"],minimum,cols,g))
        score,n,cols,g=max(trials,key=lambda v:(v[0],v[1],-len(v[2])));m=fit(sub,group,cols,n)
        use=bool(m and score>0 and g["correctPositive"]>0 and g["worstHarmS"]<=3)
        if use:items.append(m)
        groups.append(dict(group=group,selected=use,cv=g))
    metrics={k:grade([(r,readout(r,items)) for r in rows]) for k,rows in sets.items()}
    v,t=metrics["validation"],metrics["test"];passed=bool(items and min(v['scoreS'],t['scoreS'])>=0 and max(v['worstHarmS'],t['worstHarmS'])<=3 and v['correctPositive']+t['correctPositive']>=1)
    rep=dict(passed=passed,groups=groups,metrics=metrics,regions=[dict(lower=l.tolist(),upper=h.tolist(),delta=d,clauses=c) for l,h,d,c in items])
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print({k:v for k,v in rep.items() if k!="regions"},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archive","bridge","out"):p.add_argument(k,type=Path)
    p.add_argument("--route-sections",type=Path);run(**vars(p.parse_args()))
