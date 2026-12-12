"""Predict excessive next-step brake demand before accepting a full acceleration."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from safetensors.numpy import save_file
from fit_wheel_response import forest,TEACHERS,SECTIONS,WEIGHTS,pedal_acceleration
from drivers.local_vision.rolling_release import release,load,infer,FILE,SCHEMA


def fit(x,m,target,seeds,confident=False):
    if confident:
        # The positive class is "no demonstrated need to release". A low
        # logit can only be learned from actual, observed brake demand.
        mask=np.isin(m[:,0],seeds)
        est=GradientBoostingClassifier(n_estimators=95,learning_rate=.085,max_depth=3,
                                       min_samples_leaf=10,random_state=78)
        return est.fit(x[mask],~(target[mask]<-.05))

    use=np.isin(m[:,0],seeds)&np.isfinite(target)
    est=GradientBoostingRegressor(loss="huber",n_estimators=100,learning_rate=.08,
                                   max_depth=3,min_samples_leaf=12,random_state=78)
    # Positive values mean that the next 0.2 s command fits its brake reserve.
    est.fit(x[use],np.clip(target[use],-2.,2.))
    return est


def grade(m,x,p,cut):
    changed=improved=0
    gain=0.
    windows=set()
    for u,row,estimate in zip(x,m,p,strict=True):
        seed,frame,v,t,_,safe,_,native=row
        after=release(u,v,t,estimate,cut,1.)
        old=pedal_acceleration(v,t)
        new=pedal_acceleration(v,after)
        if new>=old:
            continue
        delta=max(v+.2*old-safe,0.)-max(v+.2*new-safe,0.)
        if delta<0 or new<0:
            raise ValueError("Invalid throttle release")
        gain+=delta
        if old-new>.4:
            windows.add((seed,frame//300))
            changed+=1
            improved+=int(delta>.005)
    return dict(n=len(m),windows=len(windows),changed=changed,improved=improved,
                lessShortfall=round(float(gain),4))


def run(archive,parent,out,confident=False):
    def predict(est,x):
        return est.decision_function(x) if confident else est.predict(x)

    with np.load(archive) as d:
        x,m=d["x"],d["meta"]
        certified=d["confirmed"] if "confirmed" in d else None
        if certified is not None:
            upper=d["upper"]
            if upper.shape!=(len(m),) or (upper<m[:,5]).any() or np.isnan(upper).any():
                raise ValueError("Invalid measured upper bound")
    if not set(m[:,0])<=set(TEACHERS)|set(SECTIONS) or (m[:,0]==61583).any():
        raise ValueError("Unexpected traffic")
    seeds=TEACHERS[:4]
    selected=np.isin(m[:,0],seeds)
    forecast=np.zeros(len(x))
    reserve=m[:,5]-m[:,2]-.2*np.array([pedal_acceleration(v,t)for v,t in m[:,2:4]])
    if confident and certified is None:
        raise ValueError("Expected interval-valued supervision")
    if certified is not None:
        # Fit only confirmed signs and use the closest bound to zero.
        # For scoring, charge every ambiguous release as unconfirmed.
        reserve=np.where(reserve>=0,reserve,reserve+upper-m[:,5])
        reserve[~certified]=np.nan
        m=m.copy()
        m[:,5]=upper
    for seed in seeds:
        est=fit(x,m,reserve,[s for s in seeds if s!=seed],confident)
        take=m[:,0]==seed
        forecast[take]=predict(est,x[take])
    cv=[]
    for cut in ((-3.,-2.,-1.5,-1.,-.5,0.,.5,1.) if confident else (-1.,-.75,-.5,-.25,0.)):
        cv.append(dict(cut=cut,**grade(m[selected],x[selected],forecast[selected],cut)))
    eligible=[q for q in cv if q["windows"]>=8 and q["improved"]>=.8*q["changed"]]
    report=dict(source=hashlib.sha256(archive.read_bytes()).hexdigest(),cv=cv,passed=False)
    if eligible:
        best=max(eligible,key=lambda t:t["lessShortfall"])
        est=fit(x,m,reserve,seeds,confident)
        groups=dict(train=selected,validation=m[:,0]==TEACHERS[4],test=m[:,0]==TEACHERS[5],
                    native=np.isin(m[:,0],list(SECTIONS)))
        result={k:grade(m[s],x[s],predict(est,x[s]),best["cut"])for k,s in groups.items()}
        good=all(v["lessShortfall"]>0 and (v["windows"]>=2 or k=="native") for k,v in result.items())
        if certified is not None:
            good=good and all(v["improved"]>=2 for k,v in result.items() if k in ("validation","test"))
        report.update(best=best,groups=result,passed=good)
        if good:
            ck=out/"checkpoint";ck.mkdir(exist_ok=True)
            shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
            tree,offset=forest(est)
            bias=np.log(est.init_.class_prior_[1]/est.init_.class_prior_[0]) if confident else est.init_.constant_.item()
            params=np.array([bias,est.learning_rate,0.])
            save_file(dict(forest=tree,offset=offset,parameters=params,policy=np.array([best["cut"],1.])),
                      str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
            live=load(ck/FILE,ck/WEIGHTS)
            np.testing.assert_allclose([infer(live,v)for v in x],predict(est,x),atol=1e-12,rtol=0)
            report["reloaded"]=len(x)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report.get("groups"),report["passed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","parent","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--confident",action="store_true")
    run(**vars(p.parse_args()))
