"""Describe where an optional passing lane ends before the driver chooses to enter it."""
import math


def describe(state,query,plans,route):
    changes=0
    for name,p in plans.items():
        dest=p.get("targetLaneSide")
        if name not in ("change_left","change_right") or dest not in (-1,1) or name not in state["feasiblePaths"]:continue
        # The active lane can continue while the adjacent lane ends just past
        # the visible signal. A camera gap today supplies no future merge.
        room=route.lane_end_ahead(dest)
        if room is None or not math.isfinite(room) or room<0:continue
        item=state["feasiblePaths"][name]
        if "overtake" not in item and "observedTraffic" not in item:continue
        if "overtake" in item:item["overtake"].pop("continuingLane",None)
        side="right" if dest>0 else "left";rejoin="left" if dest>0 else "right"
        v=max(1.,state["vehicle"]["wheelSpeedMps"],float(state["navigation"]["limitMph"])*.44704*.7)
        line=state["road"].get("stopLineAheadM")
        item["passingLane"]={"availableM":round(min(room,1200.)),
            "atLeast":bool(room>1200),"travelSeconds":round(min(120.,room/v),1),
            "returnDirection":rejoin,"endsNearSignal":bool(line is not None and -4<line and -10<=room-line<=40)}
        query["maneuver"]["criteria"][name]=(f"Pass on the {side} if the gain justifies merging back {rejoin}. "
               "The current entry is checked. A gap to return has not been confirmed.")
        changes+=1
    if changes:query["maneuver"]["instructions"]+=" Consider the usable length of the passing lane and the need to merge back before it ends."
    return changes
