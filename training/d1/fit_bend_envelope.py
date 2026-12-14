"""Fit the scale of navigation curvature against future physical cornering, separately from traffic."""
import argparse,gzip,hashlib,json,math,shutil
from safetensors.numpy import save_file
from drivers.local_vision.bend_geometry import geometric,features,reserve,load,FILE,SCHEMA
from drivers.local_vision.maneuver_features import WEIGHTS
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

SEEDS=(8421,11003,152003,152009,17389,29443)
A=2.1
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def wheels(source):
    # The teacher can supply labels only. The map forecaster cannot access this stream.
    poses=[];odo=0.;prev=None;fr=0
    with source.open() as f:
        for k,l in enumerate(f):
            q=json.loads(l);bus=q["bus"]
            if q["frame"]!=k*12 or len(bus)!=(12 if k else 1):raise ValueError("Incomplete detached physical stream")
            for i,b in enumerate(bus):
                v=b["wheelSpeedMps"];odo+=v/60 if fr else 0;fr+=1
                poses.append([odo,v,abs(math.radians(b["yawRateDegS"]))/max(.4,v),abs(b["lateralAccelMps2"])/max(.16,v*v)])
    return np.array(poses)
def build(nav,root,source):
    path=np.array([a[:4] for a in json.loads(nav.read_text())["points"]]);rows=[]
    for seed in SEEDS:
        p=root/str(seed);q=json.loads((p/"complete.json").read_text());s=source/f"{seed}-source.jsonl"
        if digest(s)!=q["source"]:raise ValueError("Teacher tape differs for "+str(seed))
        w=wheels(s)
        with gzip.open(p/"camera-choices.jsonl.gz","rt") as f:
            for l in f:
                r=json.loads(l);obs=r["observation"];n=obs["routeEstimate"];v=obs["vehicle"];vis=obs["vision"];sc=r["scene"]
                pos=n["stationM"];cap=.44704*min(n["limitMph"],40);old=n["curveSpeedMph"]*.44704;speed=v["wheelSpeedMps"];fr=r["frame"]
                if abs(w[fr,1]-speed)>.011:raise ValueError("Wrong physical decision clock")
                if (cap-old<.45 or n["remainingM"]<85 or r["changing"] or sc["rule"] or sc["crosswalk"] or sc["occludedSides"] or vis["frontGapM"] is not None
                        or n["signalAheadM"] is not None and n["signalAheadM"]<65):continue
                p0=r["state"]["feasiblePaths"].get("proceed")
                if not p0 or abs(p0["targetMph"]*.44704-old)>.25 or speed<3:continue
                limit=min(80.,cap*cap/(2*A)+5.);future=w[fr:fr+1500];ds=future[:,0]-w[fr,0];j=np.searchsorted(ds,limit)
                if j>=len(ds) or (future[:j+1,1]<2).any():continue
                fw=future[:j+1];dist=ds[:j+1];curv=np.maximum(fw[:,2],fw[:,3])
                bound=min(cap,float(np.min(np.sqrt(A/np.maximum(.0001,curv)+2*A*np.maximum(0.,dist-3.)))))
                x=features(path,n,v,vis).tolist()
                # This corroboration is a held diagnostic. It is never a feature.
                rows.append(dict(seed=seed,frame=fr,block=int(pos//250),x=x,cap=cap,old=old,bound=bound,observed=float(np.min(fw[dist<=max(6.,2*speed),1]))))
    return rows
def fit(rs):
    if len(rs)<25:return
    x=np.asarray([r["x"] for r in rs]);y=[(r["bound"]-r["old"])/r["cap"] for r in rs]
    # Quantile regression of the entry-speed reserve. Weight a road block equally regardless of photo count.
    ids=[r["block"] for r in rs];counts={i:ids.count(i) for i in set(ids)};w=np.asarray([1/counts[i] for i in ids])
    m=GradientBoostingRegressor(loss="quantile",alpha=.13,max_depth=2,min_samples_leaf=7,n_estimators=40,learning_rate=.08,random_state=11)
    return m.fit(x,y,sample_weight=w/w.mean())
def proposals(m,rs):
    p=m.predict([r["x"] for r in rs]) if rs and m is not None else np.zeros(len(rs))
    # Do not predict a higher entry speed than the most conservative wider-baseline road estimate.
    return [min((min(r["x"][2:6])-r["x"][0])*r["cap"],v*r["cap"]) for r,v in zip(rs,p)]
def metrics(rs,delta,margin):
    picked=[(r,raw-margin)for r,raw in zip(rs,delta) if raw-margin>=.45]
    risk=[(r,d)for r,d in picked if r["old"]+d>r["bound"]+.001]
    shown=[(r,d)for r,d in picked if r["observed"]>=r["old"]+d]
    return dict(rows=len(rs),changed=len(picked),blocks=len({r["block"]for r,d in picked}),higherThanMeasuredBound=len(risk),actuallyDriven=len(shown),maximumOverMps=max([0.]+[r["old"]+d-r["bound"]for r,d in risk]),meanGainMps=float(np.mean([d for _,d in picked]))if picked else 0.)
def run(nav,root,source,out,parent=None):
    out.mkdir(parents=True,exist_ok=True);r=build(nav,root,source);tr=[s for s in r if s["seed"]in SEEDS[:4]];cv=[];yy=[]
    # All camera exposures in a section belong to one fold, across traffic seeds.
    for b in range(5):
        hold=[q for q in tr if q["block"]%5==b];m=fit([q for q in tr if q["block"]%5!=b]);cv+=hold;yy+=proposals(m,hold)
    margins=np.arange(0.,4.1,.1);safe=[a for a in margins if not metrics(cv,yy,a)["higherThanMeasuredBound"]]
    margin=float(safe[0]) if safe else 4.1;m=fit(tr);stats={"geographicHoldout":metrics(cv,yy,margin)}
    for label,ss in (("train",SEEDS[:4]),("validation",SEEDS[4:5]),("test",SEEDS[5:])):
        rr=[z for z in r if z["seed"]in ss];stats[label]=metrics(rr,proposals(m,rr),margin)
    passed=all(z["higherThanMeasuredBound"]==0 and z["actuallyDriven"]>=2 and z["blocks"]>=2 for z in [stats[k]for k in ("geographicHoldout","validation","test")])
    report=dict(passed=passed,agreedSafetyMarginMps=margin,stats=stats,trainSeeds=SEEDS[:4],validation=SEEDS[4],test=SEEDS[5],sourceSHA256={seed:digest(source/f"{seed}-source.jsonl")for seed in SEEDS})
    if passed and parent:
        ck=out/"checkpoint";ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS);values=[];starts=[]
        for tree in m.estimators_[:,0]:
            t=tree.tree_;starts.append(len(values));values.extend(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]]))
        packed=dict(trees=np.asarray(values,dtype="f8"),starts=np.array(starts,dtype="i8"),params=np.array([m.init_.constant_.item(),m.learning_rate,margin]))
        save_file(packed,str(ck/FILE),metadata=dict(schema=SCHEMA,base=digest(ck/WEIGHTS)))
        verified=load(ck/FILE,ck/WEIGHTS);native=np.array([reserve(verified,np.array(q["x"]),q["cap"]) for q in r])
        np.testing.assert_allclose(native,np.array(proposals(m,r))-margin,rtol=0,atol=1e-10)
        report["nativeReloadRows"]=len(r);report["weights"]=digest(ck/FILE)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False));(out/"geometry.jsonl").write_text("".join(json.dumps(q)+"\n"for q in r));print(stats,passed,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("nav","root","source","out"):p.add_argument(k,type=Path)
    p.add_argument("--parent",type=Path);run(**vars(p.parse_args()))
