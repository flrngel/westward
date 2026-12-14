"""Check isolated rear-camera detections against distinct vehicles in independent physical recordings."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.optimize import minimize
from scipy.special import expit

KINDS={"car","truck","bus"}


def overlap(a,b):
    x,y,w,h=a;u,v,j,k=b
    return max(0,min(x+w,u+j)-max(x,u))*max(0,min(y+h,v+k)-max(y,v))/max(1,w*h)


def candidates(tracks):
    strong=[v for v in tracks if v["kind"] in KINDS and v["ageS"]<=.02 and len(v["views"])>=2 and "rear" in v["imageBoxes"] and v.get("body")]
    for q in tracks:
        box=q["imageBoxes"].get("rear");b=q.get("body")
        if not box or not b or q["kind"] not in KINDS or q["views"]!=["rear"] or q["ageS"]>.02 or not -28<b["center"][1]<-5 or abs(b["center"][0])>8:continue
        center=np.array(b["center"]);x=box[0]+box[2]/2
        def order(a):return abs(a["imageBoxes"]["rear"][0]+a["imageBoxes"]["rear"][2]/2-x)
        neighbors=sorted([a for a in strong if -7<a["body"]["center"][1]-center[1]<14 and abs(a["body"]["center"][0]-center[0])<6.5],key=order)
        if len(neighbors)<2:continue
        a,c=neighbors[:2];boxes=[t["imageBoxes"]["rear"] for t in (a,c)];cx=[z[0]+z[2]/2 for z in boxes]
        inside=min(cx)<x<max(cx)
        fs=np.asarray([inside,box[2],box[3],box[2]/max(1.,box[3]),max(overlap(box,z) for z in boxes),sum(overlap(box,z) for z in boxes),
                       min(abs(x-v)/max(1,box[2]) for v in cx),q["confidence"],b.get("boxIoU") or 0.,q.get("relativeForwardMps",0.),
                       max(t.get("relativeForwardMps",0.) for t in (a,c)),min(t.get("stationaryObservedS",0.) for t in (a,c)),abs(center[0]),
                       max(t["body"]["center"][1]-center[1] for t in (a,c)),min(t["body"]["center"][1]-center[1] for t in (a,c)),
                       min(np.linalg.norm(np.array(q.get("paintRgb") or (0,0,0))-np.array(t.get("paintRgb") or (0,0,0))) for t in (a,c))],dtype='f8')
        yield q,(a,c),fs


def observe(path,seed):
    rows=[]
    for l in path.open():
        r=json.loads(l);ref=r.get("operatorReference")
        if ref is None:continue
        if r["operator"]["trafficSeed"]!=seed or seed in (61583,367021,439031):raise ValueError("Wrong research traffic")
        tracks=r["observation"]["surround"]["tracks"];physical=ref["actors"]
        for q,ns,x in candidates(tracks):
            if len(physical)<2:continue
            c=np.asarray([a["center"] for a in physical]);xy=np.asarray([n["body"]["center"] for n in ns])
            d=np.linalg.norm(xy[:,None,:]-c[None,:,:],axis=-1);i,j=linear_sum_assignment(d)
            # The two frontmost multi-camera cars must each be independently verified at a different physical vehicle.
            if np.max(d[i,j])>2.4 or any(physical[k]["kind"] not in KINDS for k in j):continue
            pos=np.asarray(q["body"]["center"]);res=c-pos
            # Never certify an unobserved near car if any third road user could occupy that part of the corridor.
            nearby=[k for k,(dx,dz) in enumerate(res) if abs(dx)<2.25 and abs(dz)<6.2 and k not in j]
            suspect=not nearby
            rows.append(dict(seed=seed,frame=r["observationFrame"],track=q["id"],x=x.tolist(),missing=suspect,
                anchors=[n["id"] for n in ns],onboardSpeed=r["observation"]["vehicle"]["wheelSpeedMps"]))
    return rows


def run(archives,source,out):
    out.mkdir(parents=True,exist_ok=True);groups={"train":[8421,152009,11003],"validation":[17389],"test":[29443]};sets={}
    for k,ss in groups.items():
        rows=[]
        for s in ss:
            p=archives/str(s)/"drive.jsonl" if s in (8421,17389,29443) else source/f"{s}.jsonl"
            rows.extend(observe(p,s))
        sets[k]=rows
    pop={k:dict(rows=len(z),tracks=len({(v["seed"],v["track"]) for v in z}),missing=sum(v["missing"] for v in z)) for k,z in sets.items()}
    tr=sets['train'];report=dict(population=pop,passed=False)
    if tr and len({v['missing'] for v in tr})>1:
        x=[v['x'] for v in tr];y=[v['missing'] for v in tr]
        keys=[(v['seed'],v['track']) for v in tr];freq={k:keys.count(k) for k in set(keys)};sw=np.array([1/freq[k] for k in keys]);sw/=sw.mean()
        x=np.asarray(x);y=np.asarray(y,dtype=float);center=x.mean(axis=0);sd=np.maximum(1e-6,x.std(axis=0))
        def design(values):
            v=(np.asarray(values)-center)/sd;return np.c_[np.ones(len(v)),v]
        xx=design(x)
        def loss(b):
            z=xx@b;return sw@(np.logaddexp(0,z)-y*z)+2.5*(b[1:]@b[1:]),xx.T@(sw*(expit(z)-y))+np.r_[0.,5*b[1:]]
        beta=minimize(loss,np.zeros(xx.shape[1]),jac=True,method="L-BFGS-B").x
        def grade(rows):
            if not rows:return dict(selected=0,realMistakes=0,tracks=0,examples=[])
            pred=expit(design([v['x'] for v in rows])@beta);picked=[r for r,z in zip(rows,pred) if z>=.975 and r['x'][0] and r['x'][11]>=.5]
            return dict(selected=len(picked),realMistakes=sum(not r['missing'] for r in picked),tracks=len({(r['seed'],r['track']) for r in picked}),examples=[(r['seed'],r['frame'],r['track']) for r in picked[:4]])
        report['assessment']={k:grade(v) for k,v in sets.items()}
        v,t=(report['assessment'][k] for k in ('validation','test'));report['passed']=bool(v['tracks']>=2 and t['tracks']>=2 and max(v['realMistakes'],t['realMistakes'])==0)
    (out/"report.json").write_text(json.dumps(report,indent=2));print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("archives","source","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
