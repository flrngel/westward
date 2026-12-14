"""Constrain a clipped vehicle fit with live, unobstructed median paint."""
import math


def register_median(tracks, markings, bands, speed, grid):
    # A curb, a map segment or an old stripe cannot establish clearance.
    from .road_scene import cell_at, GROUND
    clear = bands[0]["livePavementFraction"] >= .90 and bands[0]["occludedFraction"] <= .04
    if not clear and (bands[0]["livePavementFraction"] < .68 or any(
            cell_at(grid, x, z) not in GROUND for x in (-.15, .15) for z in (3,4,5,6,7))):
        return
    stripes = []
    for m in markings:
        if m["kind"] != "yellow":
            continue
        (x0, z0), (x1, z1) = sorted(m["points"], key=lambda p: p[1])
        if (z1 < 0 or z0 > 28 or z1-z0 < .55 or abs(x1-x0) > (z1-z0)*.35
                or not -3.1 < x0 < -.65):
            continue
        stripes.append((m["view"], x0, z0, x1, z1))
    if not stripes:
        return
    for track in tracks:
        shape = track.get("body")
        if (track["kind"] not in ("car", "bus", "truck") or not shape or track["ageS"]
                or track.get("cycleAmbiguous") or shape.get("wheelViews") or shape["axisDeg"] is None
                or (shape.get("cameraCount",0) < 2 and track.get("stationaryObservedS",0) < .6)
                or shape.get("boxIoU",0) < .68 or track["relativeForwardMps"] is None):
            continue
        x,z = shape["center"]
        if not -5 < x < -1.35 or not 1.5 < z < 26:
            continue
        boxes = track["imageBoxes"]
        if not any(v in boxes and sum((boxes[v][0],boxes[v][2])) < 160
                   for v in ("front-main", "front-narrow", "front-wide")):
            continue
        length, width = shape["lengthM"], shape["widthM"]
        low, high = z - length*.5, z + length*.5
        evidence = []
        for view, ax, az, bx, bz in stripes:
            lo, hi = max(az, low-.15), min(bz, high+.15)
            if hi-lo < .35:
                continue
            ends = [(view, ax+(pz-az)*(bx-ax)/(bz-az), pz) for pz in (lo,hi)]
            if all(abs(px-x) <= width*.74 for _,px,_ in ends):
                evidence.extend(ends)
        if len(evidence)<4:
            continue
        # Either two camera baselines or two distinct parallel yellow lines
        # through a multi-view box must corroborate the measured boundary.
        if len({v for v,_,_ in evidence})<2:
            if shape.get("cameraCount",0)<2 or not any(
                .14 < abs(px-qx) < .4 and abs(pz-qz)<.3
                for _,px,pz in evidence for _,qx,qz in evidence):
                continue
        _, x0, z0 = min(evidence,key=lambda v: v[2])
        _, x1, z1 = max(evidence,key=lambda v: v[2])
        if z1-z0 < .5*length:
            continue
        slope = (x1-x0)/(z1-z0)
        mid = x0 + slope*(z-z0)
        yaw = math.degrees(math.atan(slope))
        vz = track["relativeForwardMps"] + speed
        # Doorway-sized clipped masks carry poor yaw information. Anchor
        # a standing flank to paint only when every forward camera sees
        # the vehicle entirely to the left and cut by the image edge.
        clipped = track.get("stationaryObservedS",0) >= .6 and all(
            v in boxes and boxes[v][0] < 3 and boxes[v][0]+boxes[v][2] < 158
            for v in ("front-main","front-narrow","front-wide"))
        if not clear and not clipped:
            continue
        angle_limit = 35 if clipped else 15
        if (abs(slope) > .3 or x > mid+.2 or abs((shape["axisDeg"]-yaw+90)%180-90)>angle_limit
                or vz > 1 or abs(track["relativeRightMps"]-slope*vz) > .65):
            continue
        # The optical body overlaps a stripe which is actually visible
        # from both ends. Constrain its near edge to the far side of the
        # observed paint, retaining the actor for every trajectory check.
        center = min(x, mid - (.5*width+.12)*math.hypot(1,slope))
        track["body"] = dict(shape, center=[round(center,2),z], axisDeg=round(yaw%180,1),
                             unconstrainedCenter=shape["center"], source="camera box bounded by visible median")
