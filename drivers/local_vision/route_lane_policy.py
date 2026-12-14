"""A native D1 readout for entering a passing lane and returning to the continuing lane."""
import math
import numpy as np
from .lane_decisions import THROUGH,SHIFTS,features,compact

SCHEMA="westward-entry-and-return-v1"

def options(names,state):
    pp=state["feasiblePaths"];m=state["road"].get("merging") or {}
    thru=[n for n in names if n in THROUGH];values={}
    for n in names:
        if n not in SHIFTS:continue
        dest=pp[n];side=1 if n=="change_right" else -1
        if dest.get("returnToRouteLane") or (m.get("gapCheckedClear") and
                dest.get("routeLane")=="continues to destination" and m["continuingLane"]==("right" if side>0 else "left")):
            values[n]="return"
        elif not m and (dest.get("observedTraffic") or dest.get("passingLane")):values[n]="entry"
    return thru,values


def geometry(state,shift):
    found=[]
    for a in state["nearbyRoadUsers"]:
        x,z=a.get("bodyCenterM") or a["rightForwardM"];ev=a.get("evidence") or {};motion=ev.get("motionMps")
        if not 2.5<z<68 or abs(x-shift)>1.65:continue
        shape=a.get("footprintM") or {};size=shape.get("lengthM",4.6) if isinstance(shape,dict) else 4.6
        found.append((max(0.,z-size/2-2.33),motion[1] if motion is not None else None))
    found.sort(key=lambda item:item[0])
    return dict(observedVehicles=len(found),nearestClearanceM=found[0][0] if found else None,nearestPaceMps=found[0][1] if found else None)


def vector(n,h,s,p,k,m):
    thru,candidates=options(n,s)
    if not thru or k not in candidates:raise ValueError("Outside observed lane choice")
    plan=s["feasiblePaths"][k];mode=candidates[k];side=1 if k=="change_right" else -1
    measured=plan.get("observedTraffic");pair=measured or dict(current=geometry(s,0.),adjacent=geometry(s,side*3.2))
    extended={**s,"feasiblePaths":{**s["feasiblePaths"],k:{**plan,"observedTraffic":pair}}}
    prior=float(p[n.index(k)]);straight=max(float(p[n.index(t)]) for t in thru)
    v=max(0.,s["vehicle"]["wheelSpeedMps"]);road=s["road"];merge=road.get("merging") or {}
    end=min(240.,merge.get("laneEndsInM",240.));temp=s.get("temporal") or {}
    front=temp.get("frontGapM");close=temp.get("closingMps");line=road.get("stopLineAheadM")
    f=features(k,extended,compact(h,m),math.log(max(1e-9,prior)/max(1e-9,straight)))
    gap=lambda a:50. if a["nearestClearanceM"] is None else min(50.,a["nearestClearanceM"])
    pace=lambda a:v if a["nearestPaceMps"] is None else a["nearestPaceMps"]
    own,adj=pair["current"],pair["adjacent"]
    v0=np.r_[f,mode=="return",measured is not None,side,end,min(40.,end/max(1.,v)),min(85.,85 if line is None else line),
      min(45.,45. if front is None else front),np.clip(close or 0.,-10,10),bool(plan.get("fasterTrafficApproachingFromBehind")),
      gap(adj)-gap(own),pace(adj)-pace(own),float(road["signalForOurApproach"]=="green"),
      float(road["signalForOurApproach"] in ("red","amber")),len(road["occludedSides"]),
      plan["targetMph"]*.44704,plan["inThreeSecondsM"][1],abs(plan["inThreeSecondsM"][0])]
    if "horizonInput" not in m:return v0
    lane=plan.get("passingLane") or {};room=lane.get("availableM",0.)
    seconds=lane.get("travelSeconds",0.);delta=pace(adj)-pace(own)
    required=gap(own)+9.+max(0.,pace(own))*.8
    return np.r_[v0,bool(lane),min(1200.,room)/100.,seconds, bool(lane.get("endsNearSignal")),
        bool(lane.get("atLeast")),min(100.,required),np.clip(seconds*delta-required,-100.,100.)]



def predict(n,h,s,p,m):
    thru,candidates=options(n,s);old=n[int(np.argmax(p))]
    if not thru or not candidates or old not in (*thru,*candidates):return p
    if "entryVetoOnly" in m and candidates.get(old)!="entry":return p
    stay=max(thru,key=lambda t:p[n.index(t)]);best=None;cut,risk,agreement=m["policyLimits"]
    for shift in candidates:
        if old not in thru and old!=shift:continue
        x=np.r_[1.,np.clip((vector(n,h,s,p,shift,m)-m["mean"])/m["scale"],-4.,4.)]
        pr=1./(1.+np.exp(-np.clip(x@m["policyWeights"],-30,30)))
        win=pr[:,0] if old in thru else 1.-pr[:,0];danger=pr[:,1 if old in thru else 2]
        score=float(np.mean(win)-np.std(win))
        if score<cut or np.quantile(win,.2)<agreement or np.max(danger)>risk:continue
        if best is None or score>best[0]:best=score,shift if old in thru else stay
    if best is None:return p
    r=np.asarray(p,"f8").copy();i=n.index(old);j=n.index(best[1]);r[i],r[j]=r[j],r[i]
    return r


def validate(m):
    width=len(m["mean"]);w=m["policyWeights"]
    if (w.ndim!=3 or w.shape[0]<2 or w.shape[1:]!=(width+1,3) or m["policyLimits"].shape!=(3,) or
        m["scale"].shape!=(width,) or m["basis"].shape!=(len(m["center"]),len(m["spread"])) or min(m["scale"])<=0 or min(m["spread"])<=0 or
        any(not np.isfinite(t).all() for t in m.values())):raise ValueError("Invalid D1 route-lane policy")
