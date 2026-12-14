"""Test two measured queue signals and repeated visual evidence against new physical native drives."""
import argparse,gzip,hashlib,json,math,shutil
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
from drivers.local_vision.queue_velocity import expand,Window
from drivers.local_vision.maneuver_features import WEIGHTS
from fit_queue_velocity import fit as fit_reg
from fit_rolling_queue import fit as fit_cls,target
from label_body_motion import SEEDS,transform
from drivers.local_vision.queue_consensus import load,values,FILE,SCHEMA

def native(directory):
    allrows=[]
    for seed in (367021,439031,481091):
        rc=json.loads((directory/f"{seed}.json").read_text());assert rc["complete"] and rc["seed"]==seed
        with gzip.open(directory/f"{seed}.jsonl.gz","rt")as f:rows=[json.loads(l) for l in f]
        if len(rows)!=rc["ticks"]:raise ValueError("Missing native truth")
        h=Window()
        with Path(rc["source"]).open()as f:
            for i,l in enumerate(f):
                r=json.loads(l);fr=r["observationFrame"];z=rows[i];sc=r["roadScene"];o=r["observation"];x=h.observe(fr/60,o,sc)
                if x is None or not domain(x):continue
                tr=h.last[1];obj=next(a for a in sc["actors"]if a["id"]==tr);cx=obj["footprint"]["center"];why=next((p.get("reason")for p in sc["plans"] if p["name"]in ("proceed","approach_stop","approach_junction","approach_crosswalk")),None)
                a=dict(seed=seed,frame=fr,track=tr,physicalTrack=None,x=x.tolist(),veto=r["decisionInterval"]["authority"]=="guard" and why=="standing queue",trueNow=None,trueNextMinimum=None)
                ref=[(np.linalg.norm(transform(act,z["observer"])[:2]-cx),act)for act in z["actors"] if act[1]in ("car","truck","bus","van")];ref.sort(key=lambda k:k[0])
                if z["frame"]!=fr:raise ValueError("Incorrect native exposure")
                if ref and ref[0][0]<=1.75 and(len(ref)==1 or ref[1][0]-ref[0][0]>=1.25)and i+5<len(rows):
                    k=ref[0][1][0];qs=[next((t for t in z1["actors"] if t[0]==k),None)for z1 in rows[i:i+6]]
                    if all(qs):
                        phys=np.asarray([transform(t,z["observer"]) for t in qs]);v=np.diff(phys[:,:2],axis=0)/.2
                        if max(abs(v[:,0]))<=1.5 and min(v[:,1])>=-.45 and abs(math.sin(phys[0,2]))<=.38:a.update(physicalTrack=k,trueNow=v[0,1],trueNextMinimum=min(v[:4,1]))
                allrows.append(a)
    return allrows
def domain(x):return x[0]<=1.8 and 2.7<x[2]<5 and x[3]<=1.25 and not x[13]
def export(m,init):
    ts=[];starts=[]
    for e in m.estimators_[:,0]:
        t=e.tree_;starts.append(len(ts));ts.extend(np.column_stack([t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]]))
    return dict(trees=np.asarray(ts,"f8"),starts=np.asarray(starts,"i8"),params=np.array([init,m.learning_rate]))
def grade(rows,rg,cg,margin,cut):
    prev={};sel=[];false=[];unlabelled=[];verified=0;still=0;rolling=0
    for i,(r,a,b)in enumerate(zip(rows,rg,cg,strict=True)):
        key=(r["seed"],r["track"]);on=a-margin>=1.30 and b>=cut;confirm=on and prev.get(key)==r["frame"]-12
        prev[key]=r["frame"] if on else None
        if r["trueNow"]is not None:
            verified+=1;still+=min(r["trueNow"],r["trueNextMinimum"])<.45;rolling+=int(target(r))
        if not confirm:continue
        if r["trueNow"]is None:unlabelled.append(i)
        elif not target(r):false.append(i)
        sel.append(i)
    return dict(rows=len(rows),physicallyVerified=verified,alreadyRolling=int(rolling),stationary=int(still),approvals=len(sel),falseStarts=len(false),unverifiedStarts=len(unlabelled),
                queues=len({(rows[i]["seed"],rows[i]["physicalTrack"])for i in sel}),guardOnly=sum(bool(rows[i]["veto"])for i in sel),changes=[(rows[i]["seed"],rows[i]["frame"])for i in sel][:15])
def run(labels,reg_report,cls_report,truth,parent,out):
    out.mkdir(parents=True,exist_ok=True);rg=json.loads(reg_report.read_text());cg=json.loads(cls_report.read_text());cfg=rg["settings"];leaf=cg["leaf"];margin=rg["margin"];cut=cg["minimumProbability"]
    rows=[]
    for s in SEEDS:
        with gzip.open(labels/f"{s}.jsonl.gz","rt")as f:rows += [q for l in f if domain((q:=json.loads(l))["x"])]
    tr=[q for q in rows if q["seed"]in SEEDS[:4]];blind=native(truth)
    def calculate(train,test):
        a=fit_reg(train,cfg);b=fit_cls(train,leaf);x=expand([r["x"]for r in test]);return a,b,a.predict(x),b.predict_proba(x)[:,1]
    cv=[];za=[];zb=[]
    for s in SEEDS[:4]:
        tst=[r for r in tr if r["seed"]==s];_,_,a,b=calculate([r for r in tr if r["seed"]!=s],tst);cv+=tst;za+=list(a);zb+=list(b)
    score=grade(cv,za,zb,margin,cut);a,b,_,_=calculate(tr,tr);stats={}
    for name,tst in ((k,[r for r in rows if r["seed"]in seeds])for k,seeds in (("train",SEEDS[:4]),("validation",SEEDS[4:5]),("test",SEEDS[5:]))):
        xx=expand([r["x"]for r in tst]);stats[name]=grade(tst,a.predict(xx),b.predict_proba(xx)[:,1],margin,cut)
    if blind:
        xx=expand([r["x"]for r in blind]);stats["native"]=grade(blind,a.predict(xx),b.predict_proba(xx)[:,1],margin,cut)
    else:stats["native"]={"rows":0,"approvals":0}
    nativegrade=stats["native"];known=[score,*[stats[k]for k in ("train","validation","test")]]
    work=all(z["approvals"]>=2 and z["guardOnly"]>=1 and z["queues"]>=2 and not z["falseStarts"] for z in known)
    go=work and nativegrade["approvals"]>0 and not nativegrade.get("falseStarts") and not nativegrade.get("unverifiedStarts")
    rep=dict(passed=bool(go),developmentPassed=work,cv=score,sets=stats,speedFloorMps=1.30)
    if work:
        ck=out/("checkpoint" if go else "development-checkpoint");ck.mkdir(exist_ok=True);shutil.copy2(parent/WEIGHTS,ck/WEIGHTS);prior=b.init_.class_prior_[1]
        pack={k+"."+n:x for k,m,init in (("reg",a,a.init_.constant_.item()),("cls",b,math.log(prior/(1-prior))))for n,x in export(m,init).items()};pack["thresholds"]=np.array([margin,cut]);pp=ck/WEIGHTS
        save_file(pack,str(ck/FILE),metadata=dict(schema=SCHEMA,base=hashlib.sha256(pp.read_bytes()).hexdigest()));m=load(ck/FILE,pp);allr=rows+blind;xx=expand([r["x"]for r in allr]);outp=np.array([values(m,q["x"]) for q in allr]);np.testing.assert_allclose(outp[:,0],a.predict(xx),atol=1e-10,rtol=0);np.testing.assert_allclose(outp[:,1],b.predict_proba(xx)[:,1],atol=1e-10,rtol=0);rep["reloadRows"]=len(allr)
    (out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False));print({k:v for k,v in rep.items()if k!="sets"},stats["native"])
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("labels","reg_report","cls_report","truth","parent","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
