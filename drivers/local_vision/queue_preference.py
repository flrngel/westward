"""Estimate the relative traffic in two already-checked lanes from the original D1 camera state."""
import math
import numpy as np
from .passing_cost import features as geometry_features,THROUGH


def features(s,n,lane):
    geo=geometry_features(s,n,lane);plans=s["feasiblePaths"];forward=[plans[k] for k in THROUGH if k in plans];side=1 if n=="change_right" else -1
    # Infer the local lane tangent from the checked through trajectory, not a world pose.
    p=max(forward,key=lambda q:q["inThreeSecondsM"][1])["inThreeSecondsM"] if forward else [0.,1.]
    slope=float(np.clip(p[0]/max(8.,p[1]),-.24,.24));cap=max(1.,s["navigation"]["limitMph"]*.44704);speed=s["vehicle"]["wheelSpeedMps"]
    near=[[],[]];rear=[];opposing=0
    for u in s["nearbyRoadUsers"]:
        if u["kind"] not in ("car","truck","bus"):continue
        e=u.get("evidence") or {};v=e.get("motionMps");c=u.get("bodyCenterM") or u["rightForwardM"];x,z=c;dx=x-z*slope
        if -23<z<0 and abs(dx-3.2*side)<1.6:
            rear.append((z,v[1] if v is not None else None));continue
        if not 4<z<54 or e.get("observationAgeS",0)>.42:continue
        k=0 if abs(dx)<1.45 else 1 if abs(dx-3.2*side)<1.45 else None
        if k is None:continue
        if v is not None and v[1]<-2:opposing+=1;continue
        near[k].append((z,v[1] if v is not None else None,len(u.get("views",[])),e.get("observedForS",0.)))
    out=[]
    for a in near:
        a.sort(key=lambda q:q[0]);g,v,views,age=a[0] if a else (0.,None,0,0.)
        out += [min(3,len(a)),g/40 if a else 0.,float(v is not None), np.clip(v/cap,0,1.4) if v is not None else 0.,
                min(2,views)/2,min(2.,age)/2, sum(t[1] is not None and t[1]<2. for t in a)]
    # A lane with no visible track explicitly has zero support; absence is never a positive observation of free space.
    out += [len(rear)>0,max([0.]+[(v-speed)/cap for _,v in rear if v is not None]),min(2,opposing),abs(s["vehicle"]["yawRateDegS"])/24.]
    return np.r_[geo,out]
