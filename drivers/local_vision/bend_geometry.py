"""Calibrated curvature of a local itinerary, with the existing lateral and braking envelopes."""
import hashlib,math
import numpy as np
from safetensors import safe_open
FILE="measured-bend-geometry.safetensors"
SCHEMA="westward-measured-bend-v1"
A=2.1
def geometric(path,station,cap,span):
    distance=np.arange(0,82,2,dtype=float);k=station+distance
    x,z=(np.interp((k[:,None]+np.array([-span,0,span])).ravel(),path[:,0],path[:,j]).reshape(-1,3) for j in (1,2))
    dx,dz=np.diff(x,axis=1),np.diff(z,axis=1)
    c=np.abs(np.arctan2(dx[:,0]*dz[:,1]-dz[:,0]*dx[:,1],dx[:,0]*dx[:,1]+dz[:,0]*dz[:,1]))/span
    return min(cap,float(np.min(np.sqrt(A/np.maximum(c,.0001)+2*A*np.maximum(0,distance-3)))))
def features(path,n,v,vis):
    cap=.44704*min(n["limitMph"],40);old=n["curveSpeedMph"]*.44704;speed=v["wheelSpeedMps"]
    if speed<3 or cap-old<.45 or n["remainingM"]<85 or (n["signalAheadM"] is not None and n["signalAheadM"]<65):return
    g=[geometric(path,n["stationM"],cap,s) for s in (3.,6.,9.,12.,18.)]
    curve=max(abs(math.radians(v["yawRateDegS"]))/speed,abs(v["lateralAccelMps2"])/speed**2)
    return np.array([old/cap,*[z/cap for z in g],min(1.,curve*20),min(1.,abs(n["crossTrackM"])/2),vis.get("laneInlierFraction") or 0.])
def load(file,parent):
    if not file.exists():return
    with safe_open(file,framework="numpy") as f:
        if f.metadata()!={"schema":SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Invalid native geometry head")
        m={k:f.get_tensor(k) for k in f.keys()}
    if (set(m)!={"trees","starts","params"} or m["trees"].ndim!=2 or m["trees"].shape[1]!=5 or m["params"].shape!=(3,)
        or min(m["starts"])<0 or max(m["starts"])>=len(m["trees"]) or not all(np.isfinite(v).all()for v in m.values())):raise ValueError("Invalid measured curvature fit")
    return m
def reserve(m,x,cap):
    base,rate,margin=m["params"];raw=x.astype("f4")
    for off in m["starts"]:
        i=int(off)
        while True:
            left,right,feature,threshold,leaf=m["trees"][i]
            if left<0:base+=rate*leaf;break
            i=int(off+(left if raw[int(feature)]<=threshold else right))
    return float(min((min(x[2:6])-x[0])*cap,base*cap)-margin)
def within_lateral_bound(timed):
    p=np.array([[0.,0.,0.],*timed]);dt=np.diff(p[:,0]);dz=np.diff(p[:,1:],axis=0)
    if len(dz)<3 or min(dt)<=0:return False
    v=np.linalg.norm(dz,axis=1)/dt
    headings=np.unwrap(np.arctan2(dz[:,0],dz[:,1]));a=np.diff(headings)/(dt[:-1]+dt[1:])*(v[1:]+v[:-1])
    return bool(np.all(np.abs(a)<=A))
def opportunity(m,route,packet,scene):
    v,vis,n=packet["vehicle"],packet["vision"],packet["routeEstimate"];old=n["curveSpeedMph"]*.44704
    if (scene["rule"] or scene["crosswalk"] or scene["occludedSides"] or vis["frontGapM"] is not None or abs(v["lateralAccelMps2"])>1.9
            or scene.get("laneEndAheadM")is not None or scene.get("laneOffsetFromItineraryM") or packet["surround"]["cornerHazard"]):return
    p=next((z for z in scene["plans"] if z["allowed"] and z["name"]=="proceed"),None)
    if not p or abs(p["targetMps"]-old)>.25:return
    x=features(route.path,n,v,vis)
    if x is None:return
    cap=.44704*min(n["limitMph"],40);delta=reserve(m,x,cap)
    if delta>=.45:return min(cap,old+delta)
