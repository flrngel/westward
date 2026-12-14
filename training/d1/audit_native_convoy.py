"""Attribute slow following on a complete independent native drive to time-aligned physical traffic."""
import argparse,gzip,json,math,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from label_body_motion import transform
from drivers.local_vision.lane_change import lane_offset
from drivers.local_vision.sensor_harness import RouteEstimate

def audit(movie,truth,itinerary,out):
    receipt=json.loads(movie.with_suffix(".result.json").read_text());seed=receipt["seed"]
    if seed==61583 or not receipt["final"]["atGoal"] or receipt["startFrame"] or receipt["branchedFrom"]:raise ValueError("Unassisted independent full-route training source required")
    rc=json.loads((truth/f"{seed}.json").read_text())
    with movie.open("rb")as f:
        if rc["source"]!=hashlib.file_digest(f,"sha256").hexdigest() or not rc["complete"]:raise ValueError("Unverified native physical traffic")
    nav=RouteEstimate(json.loads(itinerary.read_text()));out.mkdir(parents=True,exist_ok=True);bins=defaultdict(Counter);leaders=defaultdict(Counter);prev=None
    with gzip.open(truth/f"{seed}.jsonl.gz","rt")as physical,movie.open()as drive,gzip.open(out/"matched.jsonl.gz","wt")as pairs:
        for pl,dl in zip(physical,drive,strict=True):
            z=json.loads(pl);r=json.loads(dl);fr=r["observationFrame"];s=r["roadScene"];o=r["observation"];v=o["vision"];vehicle=o["vehicle"];na=o["routeEstimate"];nav.station=na["stationM"];bin=int(nav.station//250)*250
            if z["frame"]!=fr:raise ValueError("Mismatched exposure")
            ref={a[0]:a for a in z["actors"]};last=prev;prev=ref
            if last is None:continue
            sp=vehicle["wheelSpeedMps"];g=v["frontGapM"]
            if sp<0 or g is None or g>20 or sp>7:continue
            stats=bins[bin];stats["close"]+=1
            if r["decisionInterval"]["maneuver"]=="yield":stats["yield"]+=1
            ss=[side for side in (-1,1) if lane_offset(s["map"]["laneOptions"],side,30) is not None and (nav.lane_end_ahead(side)or 0)>=max(90,11*sp)]
            if ss:stats["mappedPassingRoom"]+=1
            line=s["lane"];lx=np.array([a[0] for a in line]);lz=np.array([a[1]for a in line])
            if len(lx)<3 or not np.all(np.diff(lz)>0):continue
            near=[]
            for k,t in ref.items():
                if t[1] not in ("car","van","truck","bus","motorcycle","bicycle")or k not in last:continue
                x,d,ang,w,L=transform(t,z["observer"])
                if not 0<d<min(30.,lz[-1]+.1):continue
                tangent=math.atan2(np.interp(d+1,lz,lx)-np.interp(d-1,lz,lx),2)
                ds=d-2.33;rel=ang-tangent;long=.5*(L*abs(math.cos(rel))+w*abs(math.sin(rel)))
                dx=(x-np.interp(d,lz,lx))*math.cos(tangent)
                if abs(dx)> .75+.5*(w*abs(math.cos(rel))+L*abs(math.sin(rel))):continue
                gap=ds-long;vel=(transform(t,z["observer"])-transform(last[k],z["observer"]))[:2]/.2
                if gap<-.5:continue
                near.append((gap,k,vel[1]*math.cos(tangent)+vel[0]*math.sin(tangent),dx))
            near.sort();p=near[0] if near else None
            stats["pathCovered"]+=1
            if p:
                gap,k,lead,dx=p;leaders[bin][k]+=1
                stats["actualBodyWithin20"]+=gap<20;stats["within3mOfReportedGap"]+=abs(gap-g)<=3;stats["trulySlowCloseLeader"]+=0<=lead<7 and gap<20
            if not p or p[0]>g+4:stats["unconfirmedShortRange"]+=1
            pairs.write(json.dumps(dict(frame=fr,station=na["stationM"],street=na["street"],wheelMps=sp,reportedGap=g,reportedLeadMps=max(0,sp-(v["closingMps"]or 0)),legalAdjacent=ss,actual=p,choice=r["decisionInterval"]["maneuver"],sources=v["rangeSources"],main=v["mainLead"],wide=v["wideLead"]),default=float)+"\n")
    q={str(b):dict(**dict(st),topVehicles=leaders[b].most_common(4)) for b,st in bins.items()};(out/"report.json").write_text(json.dumps(q,indent=2,default=int))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("movie","truth","itinerary","out"):p.add_argument(k,type=Path)
    audit(**vars(p.parse_args()))
