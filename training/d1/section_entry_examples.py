"""Recover the passing-lane horizon from logged navigation and verify each separate two-minute outcome."""
import bisect,copy,gzip,hashlib,json
from pathlib import Path
from PIL import Image
from collect_early_lane_sites import SETTINGS
from checked_lane_returns import result
from drivers.local_vision.passing_horizon import describe
from drivers.local_vision.sensor_harness import RouteEstimate
from teacher_queue_returns import sha


def describe_record(row, route, wheel_distance):
    # The next turn's distance is the rounded onboard route estimator output. Match it to
    # pre-trip directions and check against the independently integrated wheel distance.
    st=row["state"];nav=st["navigation"];turn=nav["nextTurn"]
    if not turn:return False
    candidates=[]
    for j,(limit,angle,_) in enumerate(route.turns):
        where=limit-turn["distanceM"]
        if (round(angle)!=turn["angleDeg"] or (angle>0)!=(turn["direction"]=="right") or where<0
                or bisect.bisect_left(route.turn_stations,where)!=j
                or abs(where-wheel_distance)>max(10.,.06*wheel_distance)):
            continue
        idx=max(0,bisect.bisect_right(route.path[:,0],where)-1)
        if route.names[idx]!=nav["street"] or route.path[idx,3]!=nav["limitMph"]:continue
        candidates.append(where)
    if len(candidates)!=1:return False
    plans={n:dict(targetLaneSide=1 if n=="change_right" else -1) for n in row["menu"] if n in ("change_right","change_left")}
    # At a rounding boundary, accept only a result invariant across the entire feasible interval.
    variants=[]
    for delta in (-.0051,.0051):
        route.station=candidates[0]+delta;s,q=copy.deepcopy(st),copy.deepcopy(row["query"])
        if not describe(s,q,plans,route):return False
        variants.append((s,q))
    if variants[0]!=variants[1]:return False
    row["state"],row["query"]=variants[0]
    return True


def build(root,navs,media,group):
    nav={n:RouteEstimate(json.loads((navs/f"{n}.json").read_text())) for n in SETTINGS["stations"]}
    sym=media/"sections"
    if not sym.exists():sym.symlink_to(root.resolve(),target_is_directory=True)
    if sym.resolve()!=root.resolve():raise ValueError("Source media changed")
    for sid in SETTINGS[group]:
        for sec,n in enumerate(SETTINGS["stations"]):
            folder=root/str(sid)/str(sec);receipt=json.loads((folder/"receipt.json").read_text());tape=folder/"wheel-drive.jsonl.gz";cases=folder/"cases.jsonl"
            if (sid==61583 or (receipt["seed"],receipt["section"],receipt["originStation"])!=(sid,sec,n)
                    or receipt["tape"]!=sha(tape) or receipt["cases"]!=sha(cases)):
                raise ValueError("Unverified training section")
            wheel={};dist=0.
            with gzip.open(tape,"rt") as t:
                for j,line in enumerate(t):
                    rec=json.loads(line);fr=rec["frame"]
                    if fr!=j*12 or len(rec["bus"])!=(1 if j==0 else 12):raise ValueError("Missing wheel packets")
                    if j:dist+=sum(abs(b["wheelSpeedMps"]) for b in rec["bus"])/60
                    wheel[fr]=dist
            for line in cases.open():
                z=json.loads(line);i=z["input"];f=i["frame"]
                if i["seed"]!=sid or i["section"]!=sec or i["image"]!=f"{sid}/{sec}/{f:07d}.png":raise ValueError("Different archive")
                physical=json.loads((folder/f"{f:07d}.returns.json").read_text())
                if set(physical)!=set(z["target"]["arms"]):raise ValueError("Missing measured option")
                for side,b in z["target"]["arms"].items():
                    got=physical[side]
                    if (got["frame"]!=f or got["seed"]!=sid or not got["repeated"] or
                            got["side"]!=(1 if side=="change_right" else -1) or
                            b["keep"]!=result(got["arms"]["stay"]) or b["shift"]!=result(got["arms"]["shift"])):
                        raise ValueError("Changed measured outcome")
                if not all(b["keep"]["valid"] and b["shift"]["valid"] for b in z["target"]["arms"].values()):continue
                if not describe_record(i,nav[n],wheel[f]):continue
                if not all(i["state"]["feasiblePaths"][k].get("passingLane") for k in physical):continue
                with Image.open(root/i["image"]) as im:
                    if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()!=i["pixels"]:raise ValueError("Different predecision photo")
                i["image"]="sections/"+i["image"];yield z
