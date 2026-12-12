"""A local supervised D1 logit adjustment for optional passes with measured return costs."""
import hashlib,math
import numpy as np
from safetensors import safe_open

FILE="pass-return-cost.safetensors"
SCHEMA="westward-d1-pass-return-cost-v1"
REGION_FILE="lane-return-regions.safetensors"
REGION_SCHEMA="westward-d1-conditional-return-v1"
THROUGH=("proceed","follow","slow_for_traffic")


def observe(state,plans,route,*,retain_taper=False):
    # This is a numerical input to the decision head. It does not change the original language prompt.
    out={}
    for n,p in plans.items():
        side=p.get("targetLaneSide")
        if n not in ("change_left","change_right") or side not in (-1,1) or ("slowerLeadM" not in p and not retain_taper) or state["road"].get("merging"):continue
        room=route.lane_end_ahead(side)
        if room is None or not math.isfinite(room) or room<0:continue
        speed=max(1.,state["vehicle"]["wheelSpeedMps"],state["navigation"]["limitMph"]*.44704*.7)
        line=state["road"].get("stopLineAheadM")
        out[n]=dict(availableM=round(min(1200.,room)),travelSeconds=round(min(120.,room/speed),1),endsNearSignal=bool(line is not None and -4<line and -10<=room-line<=40))
        if "slowerLeadM" not in p:
            # The leader may disappear from the current range estimate just
            # as it forces a slowdown. Do not present this as a fresh pass.
            if n=="change_right" and out[n]["endsNearSignal"]:
                out[n]["unmarkedTaper"]=True
            else:
                del out[n]
    return out


def features(s,n,lane):
    t=s["temporal"];g=t.get("frontGapM");v=s["vehicle"]["wheelSpeedMps"];cap=max(1.,s["navigation"]["limitMph"]*.44704)
    close=t.get("closingMps");line=s["road"].get("stopLineAheadM")
    return np.asarray([n=="change_right",lane["endsNearSignal"],np.log1p(lane["availableM"]/85.),
                       np.log1p(lane["travelSeconds"]/8.),np.clip(v/cap,0,1.5),
                       min(60.,max(0,g))/30 if g is not None else 2.5,
                       np.clip(close,-7,9)/5 if close is not None else 0.,
                       float(close is not None),min(1.,abs(lane["availableM"]-line)/60.) if line is not None else 1.],dtype="f8")


def correction(x,m):
    if "regions" in m:
        for ix,bounds in enumerate(m["regions"]):
            if np.all(x>=bounds[0]) and np.all(x<=bounds[1]):return float(m["penalties"][ix])
        return 0.
    rows=m["points"];cfg=m["settings"];width,threshold,strength=cfg
    # Local comparisons require actual independent traffic support. Thirteen exposures from one
    # queue cannot outvote a single observation from a different drive.
    ds=np.linalg.norm((rows[:,2:]-x[2:])/m["scales"],axis=1)
    good=(rows[:,0]==x[0])&(rows[:,1]==x[1])&(ds<=2.5*width)
    vs=[];ws=[]
    for s in np.unique(m["seeds"][good]):
        selected=good&(m["seeds"]==s);d=ds[selected];w=np.exp(-.5*(d/width)**2);y=m["logits"][selected]
        ws.append(float(w.max()));vs.append(float(w@y/max(1e-12,w.sum())))
    if len(ws)<3 or sum(ws)<1.35:return 0.
    evidence=float(np.average(vs,weights=ws))
    return min(0.,strength*(evidence+threshold))


def predict(names,state,probs,aux,m):
    n=names[int(np.argmax(probs))]
    if n not in aux:return probs
    thru=[k for k in THROUGH if k in names]
    if not thru:return probs
    j=names.index(n);k=max(map(names.index,thru),key=lambda i:probs[i]);d=correction(features(state,n,aux[n]),m)
    if d==0:return probs
    z=math.log(max(probs[j],1e-12)/max(probs[k],1e-12))+d
    v=1/(1+math.exp(-np.clip(z,-24.,24.)));res=np.array(probs,dtype="f8");mass=res[j]+res[k]
    res[j],res[k]=mass*v,mass*(1-v)
    return res if np.argmax(res) in (j,k) else probs


def load(path,parent):
    if not path.exists():return None
    with safe_open(path,framework="numpy") as f:
        if f.metadata()!={"schema":SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Mismatched native pass cost")
        m={k:f.get_tensor(k) for k in f.keys()}
    n=len(m["points"])
    if not n or m["points"].shape!=(n,9) or m["seeds"].shape!=(n,) or m["logits"].shape!=(n,) or m["scales"].shape!=(7,) or m["settings"].shape!=(3,) or min(m["scales"])<=0 or m["settings"][0]<=0 or m["settings"][2]<=0 or not all(np.isfinite(v).all() for v in m.values()):raise ValueError("Invalid pass-cost weights")
    return m


def load_regions(path,parent):
    if not path.exists():return None
    with safe_open(path,framework="numpy") as f:
        if f.metadata()!={"schema":REGION_SCHEMA,"base":hashlib.sha256(parent.read_bytes()).hexdigest()}:raise ValueError("Different original D1")
        m={k:f.get_tensor(k) for k in f.keys()}
    b=m["regions"];delta=m["penalties"]
    if b.ndim!=3 or b.shape[1:]!=(2,9) or not len(b) or delta.shape!=(len(b),) or not np.all(b[:,1]>=b[:,0]) or np.max(delta)>=0 or not np.isfinite(b).all() or not np.isfinite(delta).all():raise ValueError("Invalid conditional return weights")
    return m
