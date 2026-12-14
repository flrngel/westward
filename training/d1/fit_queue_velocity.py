"""Cross-fit a lower estimate of actual leader speed across separately measured native-camera queues."""
import argparse,gzip,itertools,json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from drivers.local_vision.queue_velocity import expand
from label_body_motion import SEEDS

def fractions(yy):return np.array([1 if q>=1.3 else 0 for q in yy])
def fit(rows,cfg):
    alpha,leaf=cfg;x=expand([r["x"] for r in rows]);y=np.array([r["trueNextMinimum"]for r in rows]);g=[(r["seed"],r["physicalTrack"],int(k)) for r,k in zip(rows,fractions(y))];counts=Counter(g)
    weights=np.array([1/np.sqrt(counts[k]) for k in g]);reg=GradientBoostingRegressor(loss="quantile",alpha=alpha,n_estimators=70,max_depth=2,learning_rate=.07,min_samples_leaf=leaf,random_state=22)
    return reg.fit(x,y,sample_weight=weights/weights.mean())
def predict(fit,rows):return fit.predict(expand([r["x"]for r in rows]))
def report(rows,z,margin):
    y=np.array([r["trueNextMinimum"]for r in rows]);now=np.array([r["trueNow"]for r in rows]);old=np.array([r["sourceLeadMps"]for r in rows]);veto=np.array([r["veto"] for r in rows]);v=[(r["seed"],r["physicalTrack"])for r in rows]
    # Quantize down to the measured lower bound. There is no prediction of future acceleration.
    v1=np.minimum(2.4,np.floor((z-margin)*10)/10);on=(v1>1.25)&(old<=1.25);bad=on&(np.minimum(y,now)<v1-.15)
    ids=np.nonzero(on)[0];worst=max([0.]+[v1[i]-min(y[i],now[i])for i in ids])
    return dict(rows=len(y),positive=int((y>=1.3).sum()),stationary=int((y<.45).sum()),useful=int((on&~bad).sum()),groups=len({v[i]for i in ids}),nativeVeto=int((on&veto).sum()),over=int(bad.sum()),falseStart=int((on&(y<1.)).sum()),maximumOverMps=float(worst),gain=float(np.sum(np.where(on,np.minimum(y,2.4)-old,0.))))
def run(root,out):
    rows=[]
    for s in SEEDS:
        with gzip.open(root/f"{s}.jsonl.gz","rt")as f:
            for l in f:
                q=json.loads(l)
                if q["x"][0]<=1.8 and 2.7<q["sourceGap"]<5 and q["sourceLeadMps"]<=1.25 and not q["x"][13]:rows.append(q)
    tr=[q for q in rows if q["seed"]in SEEDS[:4]];choices=[]
    for cfg in itertools.product((.2,.4,.55,.7),(5,12)):
        folds=[];zz=[]
        for s in SEEDS[:4]:
            a=[r for r in tr if r["seed"]==s];m=fit([r for r in tr if r["seed"]!=s],cfg);folds+=a;zz+=list(predict(m,a))
        for margin in np.arange(0.,2.51,.05):
            g=report(folds,np.array(zz),float(margin))
            if not g["over"]and not g["falseStart"]and g["groups"]>=2 and g["nativeVeto"]>=1:
                choices.append(((g["groups"],g["nativeVeto"],g["gain"]),cfg,float(margin),g));break
    out.mkdir(parents=True,exist_ok=True);rep=dict(passed=False,trainingRows=len(tr),eligibleFits=len(choices))
    if choices:
        rank,cfg,marg,g=max(choices,key=lambda a:a[0]);m=fit(tr,cfg);stats={}
        for k,ss in (("train",SEEDS[:4]),("validation",SEEDS[4:5]),("test",SEEDS[5:])):
            a=[q for q in rows if q["seed"]in ss];stats[k]=report(a,predict(m,a),marg)
        v,t=stats["validation"],stats["test"];passed=all(not q["over"] and not q["falseStart"] and q["positive"]>=3 and q["stationary"]>=3 and q["groups"]>=1 for q in (v,t)) and v["nativeVeto"]+t["nativeVeto"]>=1
        rep.update(passed=bool(passed),settings=cfg,margin=marg,cv=g,metrics=stats)
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print(rep)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path);run(**vars(p.parse_args()))
