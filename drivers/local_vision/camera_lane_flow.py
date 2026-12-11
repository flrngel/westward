"""Features from the exact native decision packet for predicting the movement of visible traffic."""
import math
import numpy as np

KINDS={"bus","truck","car","van"}
def leader_features(state, strip):
    actors=[]
    for a in state["nearbyRoadUsers"]:
        if a["kind"] not in KINDS or "bodyCenterM" not in a:continue
        x,z=a["bodyCenterM"];ev=a.get("evidence") or {};theta=a.get("bodyAxisDegMod180")
        if (not -2<z<55 or theta is None or abs(math.sin(math.radians(theta)))>.57 or
                ev.get("observationAgeS",10.)>.35 or not a.get("views")):continue
        actors.append((x,z,a,ev))
    same=sorted((r for r in actors if abs(r[0]-strip)<1.55 and r[1]>3.1),key=lambda q:q[1])
    if not same:return
    x,z,a,e=same[0];bus=state["vehicle"];v=max(0.,bus["wheelSpeedMps"]);t=state["temporal"];road=state["road"]
    motion=e.get("motionMps");front=t.get("frontGapM");closing=t.get("closingMps")
    fallback=max(0.,v-closing) if abs(strip)<1 and front is not None and abs(front-(z-4.65))<4 and closing is not None else v
    pace=max(0.,min(30.,motion[1] if motion is not None else fallback))
    sig=road.get("signalForOurApproach");line=road.get("stopLineAheadM")
    vec=[strip,v,bus["longitudinalAccelMps2"],bus["pitchDeg"],abs(bus["yawRateDegS"]),bus["throttle"],bus["brake"],
        state["navigation"]["limitMph"]*.44704,x-strip,z,math.cos(2*math.radians(a["bodyAxisDegMod180"])),
        a["kind"] in ("truck","bus"),len(a["views"]),e.get("exposures",0),e.get("observedForS",0.),
        e.get("weight",0.),e.get("geometryWeight",0.),motion is not None,pace,motion[0] if motion else 0.,
        60. if front is None else min(60.,front),0 if closing is None else closing,closing is not None,
        sig=="green",sig in ("red","amber"),min(100.,line) if line is not None else 100.,
        road["visibleCrosswalk"] is not None and bool(road["visibleCrosswalk"])]
    for center in (strip,strip-3.2,strip+3.2):
        cars=sorted((q for q in actors if abs(q[0]-center)<1.6 and q[1]>z+.8),key=lambda r:r[1])
        vm=[q[3]["motionMps"][1] for q in cars if q[3].get("motionMps") is not None]
        vec.extend([len(cars),min(55.,cars[0][1]-z) if cars else 55.,len(vm),min(vm) if vm else pace])
    xvec=np.asarray(vec,"f4")
    if not np.isfinite(xvec).all():raise ValueError("Non-finite native traffic features")
    return xvec,pace,a


def expected_pace(state,strip,model):
    """This contextual forecast never certifies pavement, right of way or stopping room."""
    item=leader_features(state,strip)
    if item is None:return np.zeros(4)
    x,base,_=item;values=[]
    for k in range(3):
        name=f"flow{k}"
        value=float(model[name+"_bias"].item())
        for t in model[name+"_nodes"]:
            node=0
            while not t[node,4]:
                feature,cut,left,right=t[node,:4]
                node=int(left if x[int(feature)]<=cut else right)
            value+=t[node,5]
        values.append(max(0.,min(36.,value)))
    return np.r_[1.,values]
