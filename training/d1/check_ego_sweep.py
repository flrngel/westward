"""Count legal ordinary-lane alternatives while retaining the original traffic and pavement checks."""
import argparse,gzip,json,math
from collections import Counter
from pathlib import Path
from demonstration_seeds import splits
from drivers.local_vision.ego_sweep import advance
from drivers.local_vision.road_scene import cell_at,path_axes,WALK,YELLOW,CROSSWALK
from drivers.local_vision.braking_horizon import later_stop_clear
from drivers.local_vision.trajectory_planner import forecast_intersection
from visible_surface_examples import grid_of
from teacher_queue_returns import sha


def context(q):
    sc=q["scene"];vi=q["observation"];bus=vi["vehicle"];v=bus["wheelSpeedMps"];nav=vi["routeEstimate"];j=sc["junction"];t=nav["nextTurn"]
    return (4<v<20 and bus["gear"]=="D" and not q["changing"] and not sc["occludedSides"] and not sc["crosswalk"] and
        not vi["surround"]["cornerHazard"] and abs(sc["laneOffsetFromItineraryM"])<.1 and sc["stopPositionM"] is None and
        (not j or abs(j["distanceM"])>28) and (not t or t["distanceM"]>58) and
        not any(a["kind"] in ("pedestrian","bike","bicycle","motorcycle") and -8<a["at"][1]<32 and abs(a["at"][0])<8 for a in sc["actors"]))


def body_ok(trace,sc,grid):
    for t,x,z,h in trace:
        for axle in (-2.33,2.33):
            for side in (-1.05,1.05):
                px=x+axle*math.sin(h)+side*math.cos(h);pz=z+axle*math.cos(h)-side*math.sin(h)
                _,left,right=path_axes(sc["lane"],pz)
                if px<left+.05 or px>right-.05:return False
                if pz>=2.8 and cell_at(grid,px,pz) in (WALK,YELLOW,CROSSWALK):return False
    return True


def test(q,plan,side,coef,*,brake=False):
    sc=q["scene"];vehicle=q["observation"]["vehicle"];v=vehicle["wheelSpeedMps"];pose=(0.,0.,0.,vehicle["rackDeg"],math.radians(vehicle["yawRateDegS"]),side);prev=0.;t0=0.;path=[];pv=plan["path"]
    for t,xx,d in plan["timed"]:
        dt=t-t0;target=max(0.,2*(d-prev)/dt-v)
        if brake and t0>=.2:target=max(0.,v-4.5*dt)
        pose=advance(pose,pv,v,target,dt,coef);path.append([t,*pose[:3]]);v=target;prev=d;t0=t
    while brake and v>.01:
        n=max(0.,v-4.5*.2);pose=advance(pose,pv,v,n,.2,coef);t0+=.2;path.append([t0,*pose[:3]]);v=n
    before=[p for p in path if p[0]<=3.001];aft=[p for p in path if p[0]>3.001]
    if forecast_intersection(before,sc["actors"],side_margin=.15):return "occupied",path
    if aft and not later_stop_clear(aft,sc["actors"]):return "post-horizon uncertainty",path
    if not body_ok(path,sc,grid_of(q)):return "boundary",path
    return "clear",path


def run(cams,tapes,fit,out):
    report=json.loads(fit.read_text())
    if not report["passed"]:raise ValueError("Failed independent vehicle prediction")
    coef=report["parameters"];res=[];counts=Counter();clusters=set()
    for s in splits(True)["train"]:
        d=cams/str(s);t=tapes/f"{s}-source.jsonl";card=json.loads((d/"complete.json").read_text())
        if card["source"]!=sha(t):raise ValueError("Changed instrument trip")
        side=0.;sides={}
        for l in t.open():
            r=json.loads(l)
            for b in r["bus"]:
                v=b["wheelSpeedMps"];y=math.radians(b["yawRateDegS"]);side+=(b["lateralAccelMps2"]-v*y)/60
                if abs(v)<.03:side=0.
                elif v<2.99:side=1.38*y
                elif abs(y)<.015 and abs(b["rackDeg"])<2.5 and abs(b["lateralAccelMps2"])<.2:side+=.1*(1.38*y-side)
            sides[r["frame"]]=side
        for l in gzip.open(d/"camera-choices.jsonl.gz","rt"):
            q=json.loads(l)
            if not context(q):continue
            sc=q["scene"];blocked=list(q["state"]["feasiblePaths"])==["yield"]
            pp=[p for p in sc["plans"] if p["name"] in ("proceed","follow","slow_for_traffic") and
                    (blocked and p["reason"]=="path occupied" or not blocked and p["allowed"] and p["name"]=="proceed")]
            if not pp:continue
            if not blocked and q["frame"]%60:continue
            for p in pp:
                why,path=test(q,p,sides[q["frame"]],coef);counts[("blocked" if blocked else "permitted")+" / "+why]+=1
                if blocked and why=="clear":
                    bk,_=test(q,p,sides[q["frame"]],coef,brake=True);counts["contingency / "+bk]+=1
                    if bk=="clear":
                        clusters.add((s,q["frame"]//600));res.append(dict(seed=s,frame=q["frame"],name=p["name"],poses=path,preview=p["path"],old=p["timed"]))
                        break
    out.mkdir(parents=True,exist_ok=True);(out/"clear.json").write_text(json.dumps(res));(out/"metrics.json").write_text(json.dumps(dict(counts=dict(counts),clusters=len(clusters),eligible=len(res)),indent=2));print(counts,len(clusters),len(res),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cams","tapes","fit","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
