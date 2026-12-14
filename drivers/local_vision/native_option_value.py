"""Estimate the arrival-time value of two existing D1 actions from onboard observations."""
import hashlib
import numpy as np
from safetensors import safe_open
FILE="native-option-clock.safetensors"
SCHEMA="westward-d1-native-option-clock-v1"
def load(path,parent):
    if not path.is_file():return
    with safe_open(path,framework="numpy")as f:
        if f.metadata()!={"schema":SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Mismatched native action clock")
        m={k:f.get_tensor(k)for k in f.keys()}
    if set(m)!={"center","direction","spread","beta"}or not all(np.isfinite(x).all()for x in m.values()):raise ValueError("Invalid native action clock")
    return m
def eligible(names,s,p):
    if "yield"not in names or any(k in names for k in ("change_left","change_right","back_off","abort_change")) or s["road"]["signalForOurApproach"]in ("red","amber")or not 0<=s["vehicle"]["wheelSpeedMps"]<10:return
    alts=[i for i,n in enumerate(names)if n not in ("yield","creep","ease_left","ease_right","clear_rear")]
    if not alts:return
    i=max(alts,key=lambda i:p[i]);j=names.index("yield")
    if np.argmax(p)not in (i,j)or min(p[i],p[j])<.07:return
    return i,j
def features(names,s,p,h,m):
    ij=eligible(names,s,p)
    if ij is None:return
    i,j=ij;n=names[i];o=s["road"];t=s["temporal"];g=t.get("frontGapM");v=s["vehicle"]["wheelSpeedMps"];plan=s["feasiblePaths"][n];z=plan["inThreeSecondsM"][1];a=s["nearbyRoadUsers"];stop=o["plannedStopLineAheadM"]
    norm=h/max(1e-9,np.linalg.norm(h));proj=float(np.clip((norm-m["center"])@m["direction"]/m["spread"][0],-3,3))
    x=np.array([1.,np.clip(np.log(p[i]/p[j]),-3,3)/2.,float(n=="slow_for_traffic"),v/7.,float(np.clip((plan["targetMph"]*.44704-v)/5.,-2,2)),np.clip((z-v*2.5)/9.,-2,2),float(g is not None and g<16),float(stop is not None and stop<25),float(o['visibleCrosswalk']),float(any(b['kind']in ('pedestrian','bicycle','motorcycle')and n in b['conflictsWith'] for b in a)),float(o['constraint'] is not None),proj])
    return i,j,x
def predict(names,s,p,h,m):
    f=features(names,s,p,h,m)
    if f is None:return p
    i,_,x=f;z=p.copy();z[i]*=np.exp(np.clip(x@m["beta"],-2.5,2.5));return z/z.sum()
