"""Conditional D1 pass logits supported across distinct physically measured traffic episodes."""
import math
import numpy as np
from .entry_progress import pair
from .route_lane_policy import geometry

SCHEMA="westward-supported-native-pass-v1"


def context(names,state,pair_,prior):
    through,change=pair_;plan=state["feasiblePaths"][change];lane=plan["passingLane"]
    side=1 if change=="change_right" else -1
    observed=plan.get("observedTraffic");pp=observed or {"current":geometry(state,0.),"adjacent":geometry(state,side*3.2)}
    def traffic(a):
        gap=a["nearestClearanceM"];pace=a["nearestPaceMps"]
        return [min(3,a["observedVehicles"])/2,float(gap is not None),min(65.,max(0.,gap))/35 if gap is not None else 0.,
                float(pace is not None),np.clip(pace,-5.,25.)/12 if pace is not None else 0.]
    speed=max(0.,state["vehicle"]["wheelSpeedMps"]);line=state["road"].get("stopLineAheadM")
    odds=math.log(max(1e-8,prior[names.index(change)])/max(1e-8,prior[names.index(through)]))
    x=np.r_[side,lane["atLeast"],lane["endsNearSignal"],np.log1p(max(0,lane["availableM"]))/2.5,
        min(90.,lane["travelSeconds"])/30,speed/10,state["navigation"]["limitMph"]/35,
        line is not None,min(120.,max(0.,line))/50 if line is not None else 0.,
        plan.get("fasterTrafficApproachingFromBehind",False),observed is not None,traffic(pp["current"]),traffic(pp["adjacent"])]
    return x,odds


def weights(x,h,m):
    unit=np.asarray(h,dtype="f8")/max(1e-9,np.linalg.norm(h))
    geom=((x-m["passContexts"])**2).sum(axis=1)
    # Radius of an observed context also depends on the actual model image representation.
    embedding=1-np.clip(m["passEmbeddings"]@unit,-1.,1.)
    return np.exp(-(geom+5*embedding)/m["passBandwidth"][0])


def predict(names,h,state,p,m):
    ab=pair(names,state,p)
    if ab is None:return p
    x,base=context(names,state,ab,p);k=weights(x,h,m)
    # Multiple photographed ticks from one traffic episode cannot establish independent support.
    supports=[max(k[m["passGroups"]==v],default=0.) for v in np.unique(m["passGroups"])]
    if len(supports)<2 or sorted(supports)[-2]<.20:return p
    z=base+m["passLogits"]@k
    if not (min(z)>.15 or max(z)<-.15):return p
    lo,hi=min(z),max(z);zz=lo if lo>0 else hi
    ii,jj=map(names.index,ab);v=1/(1+np.exp(-np.clip(zz,-25,25)))
    out=np.asarray(p,dtype="f8").copy();mass=out[ii]+out[jj];out[ii],out[jj]=mass*(1-v),mass*v
    return out if np.argmax(out) in (ii,jj) else p


def validate(m):
    x=m["passContexts"];h=m["passEmbeddings"];coef=m["passLogits"];g=m["passGroups"]
    if (x.ndim!=2 or x.shape[1]!=21 or h.ndim!=2 or len(h)!=len(x) or g.shape!=(len(x),) or
        coef.shape!=(len(np.unique(g)),len(x)) or m["passBandwidth"].shape!=(1,) or m["passBandwidth"][0]<=0 or
        any(not np.isfinite(v).all() for v in m.values())):raise ValueError("Invalid grouped native pass head")
