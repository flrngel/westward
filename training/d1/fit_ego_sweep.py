"""Identify the ego vehicle's lateral response from onboard instruments and verify future swept poses."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from demonstration_seeds import splits
from teacher_queue_returns import sha


def load(root,poses,seed):
    path=root/f"{seed}-source.jsonl"
    with np.load(poses/f"{seed}.npz",allow_pickle=False) as d:
        if str(d["source"])!=sha(path):raise ValueError("Different ground-truth trip")
        truth=d["truth"];frames=d["frames"]
    if not np.array_equal(frames,np.arange(len(frames))*60):raise ValueError("Discontinuous physical poses")
    all_=[];side=previous_request=0.
    for l in path.open():
        r=json.loads(l)
        for b in r["bus"]:
            v=b["wheelSpeedMps"];yaw=np.deg2rad(b["yawRateDegS"]);rack=b["rackDeg"];acc=b["lateralAccelMps2"]
            side+=(acc-v*yaw)/60
            if abs(v)<.03:side=0.
            elif v<2.99:side=1.38*yaw
            elif v>2.99 and abs(yaw)<.015 and abs(rack)<2.5 and abs(acc)<.2:side+=.10*(1.38*yaw-side)
            all_.append([v,rack,yaw,side,previous_request])
        previous_request=450*r["command"]["steer"]
    arr=np.asarray(all_)[:frames[-1]+1]
    if len(arr)!=frames[-1]+1:raise ValueError("Missing vehicle samples")
    return arr,truth


def rates(v,rack,y,u,coef):
    front,rear,front_limit,rear_limit,lf,lr,angular,v_blend,width=coef
    delta=np.deg2rad(rack/14.5);kin=v*np.tan(delta)/2.8;vv=np.maximum(.7,v);blend=np.clip((v-v_blend)/width,0.,1.)
    # Independent front and rear lateral forces estimated from signed tyre slip.
    af=delta-np.arctan2(u+lf*y,vv);ar=-np.arctan2(u-lr*y,vv)
    ff=front_limit*np.tanh(front*af/front_limit)*np.cos(delta);rf=rear_limit*np.tanh(rear*ar/rear_limit)
    dyn_y=y+angular*(lf*ff-lr*rf)/60;dyn_u=u+(ff+rf-v*y)/60
    return (1-blend)*kin+blend*dyn_y,(1-blend)*1.38*kin+blend*dyn_u


def fit(trips):
    train=[]
    for seed,(a,_) in trips.items():
        ix=np.nonzero((a[1:,0]>2)&(np.abs(a[1:,1])>.8))[0]+1
        rng=np.random.default_rng(seed)
        # Preserve gentle corrections and the transient response to substantial steering.
        sharp=ix[np.abs(a[ix,1])>18];gentle=ix[np.abs(a[ix,1])<=18]
        pick=np.r_[rng.choice(sharp,min(4200,len(sharp)),replace=False),rng.choice(gentle,min(4200,len(gentle)),replace=False)]
        train.append(np.c_[a[pick,:4],a[pick-1,2:4]])
    g=np.vstack(train);v,r,y,u,py,pu=g.T
    def residual(coef):
        yy,uu=rates(v,r,py,pu,coef)
        return np.r_[(yy-y)*40,(uu-u)*12]
    guess=[32.,32.,4.,4.,1.3,1.4,.55,3.,3.]
    lo=[5.,5.,.8,.8,.7,.7,.2,1.,1.];hi=[130.,130.,11.,11.,2.,2.,1.8,6.,7.]
    m=least_squares(residual,guess,bounds=(lo,hi),loss="soft_l1",f_scale=.08,max_nfev=100)
    if not m.success:raise ValueError(m.message)
    return m.x


def measure(data,coef):
    a,truth=data;origin=np.arange(len(truth)-3);start=origin*60
    x=np.zeros(len(start));z=x.copy();h=x.copy();rack=a[start,1].copy();yaw=a[start,2].copy();side=a[start,3].copy()
    report={};is_turn=np.zeros(len(start),bool)
    for step in range(1,181):
        v=a[start+step,0];request=a[start+step,4]
        rack+=np.clip(request-rack,-520/60,520/60)
        if coef is None:yaw=v*np.tan(np.deg2rad(rack/14.5))/2.8;side=1.38*yaw
        else:yaw,side=rates(v,rack,yaw,side,coef)
        mid=h+yaw/120;x+=(np.sin(mid)*v+np.cos(mid)*side)/60;z+=(np.cos(mid)*v-np.sin(mid)*side)/60;h+=yaw/60
        is_turn|=(np.abs(rack)>6)&(v>4)
        if step%60:continue
        j=step//60;delta=truth[origin+j,:2]-truth[origin,:2];head=truth[origin,2]
        dx=np.cos(head)*delta[:,0]-np.sin(head)*delta[:,1];dz=np.sin(head)*delta[:,0]+np.cos(head)*delta[:,1]
        pos=np.hypot(x-dx,z-dz);lateral=abs(x-dx);angular=np.rad2deg(abs(h-(truth[origin+j,2]-head)))
        report[j]=dict(origins=len(start),steeringWindows=int(is_turn.sum()),lateralMean=float(lateral.mean()),allP95=float(np.quantile(pos,.95)),
                turnLatP95=float(np.quantile(lateral[is_turn],.95)),turnHeadingP95=float(np.quantile(angular[is_turn],.95)))
    return report


def run(root,poses,out):
    reg=splits(True);tr={s:load(root,poses,s) for s in reg["train"]};coef=fit(tr);out.mkdir(parents=True,exist_ok=True)
    rep={"parameters":coef.tolist(),"trainSeeds":list(tr),"evaluation":{}}
    for name,ss in reg.items():
        reports=[]
        for s in ss:
            data=tr[s] if s in tr else load(root,poses,s);a=measure(data,None);b=measure(data,coef)
            ok=b[3]["turnLatP95"]<.8*a[3]["turnLatP95"] and b[3]["allP95"]<=a[3]["allP95"]
            reports.append(dict(seed=s,geometric=a,learned=b,passed=bool(ok)))
        rep["evaluation"][name]=reports
    rep["passed"]=all(g["passed"] for k in ("validation","test") for g in rep["evaluation"][k]);(out/"report.json").write_text(json.dumps(rep,indent=2,allow_nan=False))
    print(rep["passed"],[(q["seed"],round(q["geometric"][3]["turnLatP95"],3),round(q["learned"][3]["turnLatP95"],3)) for v in rep["evaluation"].values() for q in v],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","poses","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
