"""Learn when early throttle release preserves a moving gap to a closing queue."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from safetensors.numpy import save_file
from fit_wheel_response import labels,forest,TEACHERS,WEIGHTS,pedal_acceleration


def fit(x,m,a,seeds):
    train=np.isin(m[:,0],seeds)&(m[:,7]==0)
    est=GradientBoostingRegressor(loss="huber",n_estimators=85,learning_rate=.08,
                                  max_depth=3,min_samples_leaf=12,random_state=78)
    return est.fit(x[train],np.clip(a[train],-3.2,3.55))


def eval_group(m,x,a,p,cut,fraction):
    from drivers.local_vision.rolling_release import release
    windows=set()
    changed=error=risk=0
    gain=shortfall=0.
    for row,f,measured,estimate in zip(m,x,a,p,strict=True):
        seed,frame,v,t,_,safe,_,native=row
        after=release(f,v,t,estimate,cut,fraction)
        old=pedal_acceleration(v,t)
        new=pedal_acceleration(v,after)
        if new>=old:
            continue
        loss=abs(old-measured)-abs(new-measured)
        shortfall+=max(v+.2*old-safe,0.)-max(v+.2*new-safe,0.)
        risk+=int(v+.2*new>max(v+.2*old,safe)+.005)
        if not native:
            gain+=loss
        if old-new>.4:
            windows.add((seed,frame//300))
            changed+=1
            error+=int(not native and loss<-.1)
    return dict(n=len(m),windows=len(windows),changed=changed,errors=error,gain=round(float(gain),4),
                risk=risk,lessShortfall=round(float(shortfall),4))


def run(root,archive,parent,out):
    from drivers.local_vision.rolling_release import FILE,SCHEMA,load,infer
    with np.load(archive)as data:
        x,m=data["x"],data["meta"]
    actual,_=labels(root,m)
    seeds=TEACHERS[:4]
    folds={}
    for k in seeds:
        est=fit(x,m,actual,[s for s in seeds if k!=s])
        take=(m[:,0]==k)&(m[:,7]==0)
        folds[k]=(m[take],x[take],actual[take],est.predict(x[take]))
    trials=[]
    for cut in (-1.,-.5,0.,.5,1.):
        for fraction in (1.,.65,.35):
            scores={k:eval_group(*t,cut,fraction)for k,t in folds.items()}
            z=list(scores.values())
            ok=(all(t["gain"]>0 and not t["risk"] for t in z) and sum(t["changed"] for t in z)>0
                and sum(t["errors"] for t in z)<=.10*sum(t["changed"] for t in z))
            trials.append(dict(cut=cut,fraction=fraction,score=sum(t["gain"] for t in z),folds=scores,eligible=ok))
    eligible=[q for q in trials if q["eligible"]]
    report=dict(source=hashlib.sha256(archive.read_bytes()).hexdigest(),trials=trials,passed=False)
    if eligible:
        best=max(eligible,key=lambda t:t["score"])
        est=fit(x,m,actual,seeds)
        groups=dict(train=np.isin(m[:,0],seeds)&(m[:,7]==0),validation=m[:,0]==TEACHERS[4],
                    test=m[:,0]==TEACHERS[5],native=m[:,7]==1)
        result={k:eval_group(m[s],x[s],actual[s],est.predict(x[s]),best["cut"],best["fraction"]) for k,s in groups.items()}
        good=all(not v["risk"] and (k=="native" or (v["gain"]>0 and v["windows"]>=2 and v["errors"]<=.2*v["changed"]))
                 for k,v in result.items())
        report.update(best=best,groups=result,passed=good)
        if good:
            ck=out/"checkpoint";ck.mkdir(exist_ok=True)
            shutil.copy2(parent/WEIGHTS,ck/WEIGHTS)
            tree,offset=forest(est)
            params=np.array([est.init_.constant_.item(),est.learning_rate,0.])
            save_file(dict(forest=tree,offset=offset,parameters=params,policy=np.array([best["cut"],best["fraction"]])),
                      str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
            live=load(ck/FILE,ck/WEIGHTS)
            np.testing.assert_allclose([infer(live,v)for v in x],est.predict(x),atol=1e-12,rtol=0)
            report["reloaded"]=len(x)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(report.get("groups"),report["passed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","archive","parent","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
