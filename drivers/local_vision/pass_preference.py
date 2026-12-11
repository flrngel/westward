"""A measured time preference between two legal options in the original D1 decision head."""
import hashlib,math
from pathlib import Path
import numpy as np
from safetensors import safe_open

FILE="pass-preference.safetensors"
SCHEMA="westward-incumbent-pass-clock-v1"


def pair(names,s,p):
    menu=s["feasiblePaths"]
    shifts=[n for n in ("change_left","change_right") if n in names and "passingLane" in menu[n]]
    thru=[n for n in ("proceed","follow","slow_for_traffic") if n in names]
    if len(shifts)!=1 or not thru or s["road"].get("merging"):return None
    n=max(thru,key=lambda k:p[names.index(k)])
    return (n,shifts[0]) if names[np.argmax(p)] in (n,shifts[0]) else None


def vector(names,h,s,p,m):
    through,change=pair(names,s,p);pp=s["feasiblePaths"]
    a=pp[change];lane=a["passingLane"];bus=s["vehicle"];v=max(0,bus["wheelSpeedMps"]);cap=max(1,s["navigation"]["limitMph"]*.44704)
    temp=s["temporal"];g=temp.get("frontGapM");c=temp.get("closingMps");hrs=temp.get("recent",[])
    lead=(min(1.5,max(0.,v-c)/cap) if c is not None else 0.)
    movement=[abs(r["gapM"]-(g+c*r["secondsAgo"]))/max(.3,r["secondsAgo"]) for r in hrs if g is not None and c is not None and r.get("gapM") is not None and .05<r["secondsAgo"]<=2.2]
    # The original frozen hidden state still contributes even when two structured scenes are similar.
    h=np.asarray(h,dtype="f8");unit=h/max(1e-9,np.linalg.norm(h));z=math.log(max(1e-8,p[names.index(change)])/max(1e-8,p[names.index(through)]))
    f=np.r_[1.,float(change=="change_left"),lane["endsNearSignal"],min(60,lane["travelSeconds"])/30.,
        v/cap,lead,c is not None,min(40,g)/25 if g is not None else 0.,min(20,max(movement,default=0))/8.,
        min(40,abs(bus["yawRateDegS"]))/20.,a.get("fasterTrafficApproachingFromBehind",False),
        np.clip((unit-m["center"])@m["direction"]/m["spread"][0],-3,3)]
    return f,z


def predict(names,h,s,p,m):
    ab=pair(names,s,p)
    if not ab:return p
    x,z=vector(names,h,s,p,m);shift=float(x@m["beta"])
    if m["reduceOnly"][0]:shift=min(0.,shift)
    n,j=map(names.index,ab);v=1/(1+math.exp(-float(np.clip(z+shift,-25.,25.))));result=np.array(p,dtype="f8")
    mass=result[n]+result[j];result[n],result[j]=mass*(1-v),mass*v
    return result if int(np.argmax(result)) in (j,n) else p


def load(path,parent):
    if not path.is_file():return None
    with safe_open(path,framework="numpy") as f:
        if f.metadata()!={"schema":SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Different original D1 readout")
        m={k:f.get_tensor(k) for k in f.keys()}
    if (m["beta"].shape!=(12,) or m["direction"].ndim!=1 or m["center"].shape!=m["direction"].shape or m["spread"].shape!=(1,) or m["spread"][0]<=0
        or m["reduceOnly"].shape!=(1,) or m["reduceOnly"][0] not in (0,1) or any(not np.isfinite(v).all() for v in m.values())):raise ValueError("Invalid native time preference")
    return m
