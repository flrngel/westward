"""Label camera-only motion hypotheses with independent future physical boxes and three ego paths."""
import argparse,gzip,json,math
from pathlib import Path
import numpy as np
from drivers.local_vision.body_motion_history import History
SEEDS=(8421,11003,152003,152009,17389,29443)
def transform(p,obs):
    x,z,yaw=obs;dx=p[2]-x;dz=p[3]-z;co,si=math.cos(yaw),math.sin(yaw)
    return np.array([-dx*co+dz*si,dx*si+dz*co,yaw-p[4],p[5],p[6]])
def overlap(path,box,pad=0.):
    # Every row has a time-matched camera-frame car heading, width and length. SAT checks the two physical boxes.
    sig=np.column_stack([np.sin(box[:,2]),np.cos(box[:,2])]);side=np.column_stack([sig[:,1],-sig[:,0]]);ep=np.column_stack([np.sin(path[:,2]),np.cos(path[:,2])]);es=np.column_stack([ep[:,1],-ep[:,0]])
    delta=box[:,:2]-path[:,:2];dot=lambda a,b:np.abs(np.sum(a*b,axis=-1));flags=np.ones(len(box),bool)
    for n in (sig,side,ep,es):
        flags &= dot(delta,n)<=box[:,4]/2*dot(sig,n)+box[:,3]/2*dot(side,n)+2.33*dot(ep,n)+.99*dot(es,n)+pad
    return bool(flags.any())
def paths(sc,v):
    t=np.arange(1,16)*.2;p=next((a for a in sc["plans"] if a["name"] in ("proceed","approach_stop","approach_junction","approach_crosswalk")),None)
    if not p:return
    q=np.array([[0,0,0],*p["timed"]]);line=np.asarray(p["path"]);z=v*t
    if len(q)<2 or np.any(np.diff(q[:,0])<=0)or np.any(np.diff(line[:,1])<=0):return
    def pose(x,z):
        dx,dz=np.gradient(x),np.gradient(z);return np.column_stack([x,z,np.arctan2(dx,np.maximum(.001,dz))])
    return [pose(np.interp(t,q[:,0],q[:,1]),np.interp(t,q[:,0],q[:,2])),pose(np.interp(z,line[:,1],line[:,0]),z),np.zeros((15,3))]
def run(root,truth,out):
    out.mkdir(exist_ok=True,parents=True);stats={}
    for seed in SEEDS:
        p=root/str(seed);card=json.loads((p/"complete.json").read_text());rc=json.loads((truth/f"{seed}.json").read_text());limit=rc["verifiedThrough"]
        if rc["source"]!=card["source"] or rc["seed"]!=seed:raise ValueError("Wrong detached traffic")
        poses={}
        with gzip.open(truth/f"{seed}.jsonl.gz","rt")as f:
            for l in f:
                z=json.loads(l);fr=z["frame"]
                if fr>limit:break
                poses[fr]=z["observer"],{a[0]:a for a in z["actors"]}
        h=History();n=0
        with gzip.open(p/"camera-choices.jsonl.gz","rt") as f,gzip.open(out/f"{seed}.jsonl.gz","wt")as sink:
            for l in f:
                r=json.loads(l);fr=r["frame"]
                if fr+180>limit:break
                sc=r["scene"];v=r["observation"]["vehicle"];actors=sc["actors"];hyp=h.update(fr/60,v,actors)
                if not hyp:continue
                curves=paths(sc,v["wheelSpeedMps"])
                if curves is None:continue
                world,cars=poses[fr];real={k:transform(a,world) for k,a in cars.items()if a[1]in ("car","van","truck","bus")}
                matches={}
                for a in actors:
                    if a["id"]not in hyp:continue
                    b=a["footprint"];x=np.asarray(b["center"]);dist=sorted((np.linalg.norm(w[:2]-x),k) for k,w in real.items() if abs(w[3]-b["widthM"])<.85 and abs(w[4]-b["lengthM"])<3.5)
                    if not dist or dist[0][0]>1.9 or len(dist)>1 and dist[1][0]-dist[0][0]<1.1:continue
                    matches.setdefault(dist[0][1],[]).append(a)
                for identity,aa in matches.items():
                    if len(aa)!=1:continue
                    a=aa[0];b=a["footprint"];x=np.array(b["center"]);vec,feat=hyp[a["id"]];future=[poses[fr+j*12][1].get(identity) for j in range(1,16)]
                    if not all(future):continue
                    boxes=np.array([transform(c,world)for c in future]);relative=boxes[:,:2]-real[identity][:2];t=np.arange(1,16)*.2
                    observed=np.array([overlap(q,boxes) for q in curves]);vote={};err={};explicit=any(p["name"] in ("proceed","approach_stop","approach_junction","approach_crosswalk") and (p["conflict"]or{}).get("actor")==a["id"] for p in sc["plans"])
                    for mode in range(4):
                        for strength in ((0.,)if mode==0 else (.35,.7,1.)):
                            vel=vec[0]+strength*(vec[mode]-vec[0]);disp=t[:,None]*vel
                            proj=np.column_stack([x+disp,np.full(15,math.radians(b["axisDeg"])),np.full(15,b["widthM"]),np.full(15,b["lengthM"])])
                            name=f"{mode}.{strength}"
                            vote[name]=[overlap(q,proj,.09*t) for q in curves];err[name]=float(np.mean(np.linalg.norm(relative-disp,axis=1)))
                    item=dict(seed=seed,frame=fr,actor=identity,station=r["observation"]["routeEstimate"]["stationM"],features=feat,risk=observed.tolist(),predictions=vote,errors=err,explicit=explicit)
                    sink.write(json.dumps(item,allow_nan=False,separators=(",",":"))+"\n");n+=1
        stats[seed]=dict(rows=n,physicalSource=rc["source"],verifiedThrough=limit);print(seed,n,flush=True)
    (out/"report.json").write_text(json.dumps(stats,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","truth","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
