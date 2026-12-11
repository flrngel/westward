"""Motion consistency and passing-time evidence from recent on-board measurements."""
import math
import numpy as np
from .passing_room import timing
from .route_lane_policy import geometry


def features(state,change):
    plan=state["feasiblePaths"][change];lane=plan["passingLane"];tr=state["temporal"];bus=state["vehicle"]
    own,cap=max(0.,bus["wheelSpeedMps"]),state["navigation"]["limitMph"]*.44704
    side=-1 if change=="change_left" else 1
    tracks=plan.get("observedTraffic") or dict(current=geometry(state,0),adjacent=geometry(state,side*3.2))
    home=tracks["current"];next_=tracks["adjacent"]
    g=tr.get("frontGapM");closing=tr.get("closingMps");home_gap=home.get("nearestClearanceM");home_v=home.get("nearestPaceMps")
    prior=[r for r in tr.get("recent",[]) if r.get("gapM") is not None and .05<r["secondsAgo"]<=2.2]
    # A rapid jump can mean a newly sighted vehicle as our line of sight rotates.
    # Express the difference from constant relative motion without extrapolating through it.
    jumps=[abs(r["gapM"]-(g+closing*r["secondsAgo"]))/max(.3,r["secondsAgo"]) for r in prior] if g is not None and closing is not None else []
    gv=0. if g is None or home_gap is None else min(35,abs(g-home_gap))
    pv=0. if closing is None or home_v is None else min(18,abs(own-closing-home_v))
    lead_g=home_gap if home_gap is not None else plan.get("overtake",{}).get("slowerLeadM")
    lead_v=max(0,home_v) if home_v is not None else (max(0,own-closing) if closing is not None else None)
    potential=0.;room=0.
    if lead_g is not None and lead_v is not None:
        # A best-case passing advantage. An unobserved receiving lane does not certify a gap.
        adj=next_.get("nearestPaceMps");top=cap if adj is None else min(cap,max(0,adj))
        advantage=max(0,top-lead_v);horizon=min(45.,lane["travelSeconds"])
        shifts=2*timing()["interceptSeconds"]
        required=max(0,lead_g)+4.5+2.7+1.2*lead_v
        potential=min(15.,advantage)
        room=np.clip((max(0,horizon-shifts)*advantage-required)/max(5,required),-1,3.)
    return np.array([float(side),abs(bus["yawRateDegS"])/15,abs(bus["rackDeg"])/100,
        min(30,max(jumps,default=0.))/10,float(bool(jumps)),gv/10,pv/5,
        float(home_gap is not None and g is not None),float(home_v is not None and closing is not None),
        float(next_["nearestPaceMps"] is not None),sum(r.get("nearConflict",False) for r in tr.get("recent",[]))/3,
        potential/6,room],dtype="f8")
