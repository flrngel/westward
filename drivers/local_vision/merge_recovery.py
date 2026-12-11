"""Keep the existing taper stop boundary when the driver aborts into an ending lane."""


def recovery_limit(route, side, limit_mph):
    if side not in (-1, 1):
        return None
    end = route.lane_end_ahead(side)
    if end is None or end > 25 + 12 * max(7.0, limit_mph * .44704):
        return None
    # This is the same pocket used while this lane is currently occupied.
    return end - 25.0


def describe(state,query,plans,origin_side,intended_side):
    plan=plans.get("abort_change")
    if not plan or origin_side is None or intended_side==origin_side:return
    # The steering angle can momentarily point the other way if the car has
    # barely left its original lane. It does not identify the original lane.
    side="right" if origin_side>intended_side else "left"
    requested="left" if side=="right" else "right"
    info=state["road"].setdefault("merge",{})
    info.update(originalLane=side,requestedLane=requested)
    if plan.get("recoveryPocketM") is not None:
        info["originalLaneStopBoundaryM"]=plan["recoveryPocketM"]
    info["holdPreservesRequest"]=True
    criteria=query["maneuver"]["criteria"]
    criteria["yield"]="Brake while retaining the requested lane. Recheck the receiving gap before moving."
    criteria["abort_change"]=f"Cancel the request and settle into the original lane on the {side}, within its checked stopping distance."
    query["maneuver"]["instructions"]+=" Consider the space left in the original lane and whether the receiving gap is temporarily occupied."
