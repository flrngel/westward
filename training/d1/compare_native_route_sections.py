"""Compare 250-meter first-arrival intervals on independent native and instructor drives."""
import argparse,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
def develop(movie,training,receipt,out):
    student=json.loads(movie.with_suffix(".result.json").read_text());teacher=json.loads(receipt.read_text())
    if (student["seed"]!=teacher["seed"] or student["seed"]==61583 or student["trafficDensity"]!="moderate" or student["routeIndex"]!=2 or student["branchedFrom"] or student["startFrame"] or student["routeStartM"] or teacher["incident"] or not teacher["reachedGoal"]):raise ValueError("Expected independent complete instructor and matched original student origin")
    with training.open("rb")as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=teacher["sourceTapeSHA256"]:raise ValueError("Different instructor")
    def time_stream(rows):
        first=None;prev=0;times={0:0.};groups=defaultdict(lambda:[Counter(),Counter()]);hi=0;ending=None
        for fr,remaining,speed,why,condition in rows:
            if first is None:first=remaining
            dist=first-remaining
            if fr>prev:
                groups[hi][0]["stop" if abs(speed)<.44704 else "moving"]+=(fr-prev)/60
                groups[hi][1][(why,condition)]+=(fr-prev)/60
            if dist>=(hi+1)*250:
                while dist>=(hi+1)*250:hi+=1;times[hi]=fr/60
            prev=fr;ending=(fr,dist)
        return times,groups,ending
    def instructor():
        for l in training.open():
            r=json.loads(l);yield r["frame"],r["remaining"],r["bus"][-1]["wheelSpeedMps"],"instructor",""
    def native():
        for i,l in enumerate(movie.with_suffix(".jsonl").open()):
            r=json.loads(l);op=r["operator"];d=r["decisionInterval"];m=r["modelInput"]
            last_goal=(op["atGoal"] and op["frame"]==student["final"]["frame"] and 12*i<op["frame"]<=12*(i+1))
            if r["observationFrame"]!=12*i or (op["frame"]!=12*(i+1) and not last_goal) or d["authority"]not in ("guard","model"):raise ValueError("Unassisted continuous native recording required")
            if not i:yield 0,op["remainingM"]+op["odometerM"],0.,"origin",""
            chosen=d["maneuver"];poss=m["feasiblePaths"]
            if d["authority"]=="guard":
                p=next((p for p in r["roadScene"]["plans"] if p["name"]in ("proceed","approach_stop","approach_junction","approach_crosswalk")),None)
                why="guard-only: "+(p["reason"] or "unspecified" if p else "no through path")
            elif chosen=="yield" and len(poss)>1:why="discretionary yield"
            else:why="D1 "+chosen
            yield op["frame"],op["remainingM"],op["speedMph"]*.44704,why,m["road"]["signalForOurApproach"]
    tt,tg,te=time_stream(instructor());nt,ng,ne=time_stream(native());detail=[]
    def stat(g,i):return {k:round(g[i][0][k],2)for k in ("moving","stop")}
    for b in sorted(set(nt)&set(tt)):
        if not b:continue
        t=tt[b]-tt[b-1];n=nt[b]-nt[b-1];g=ng[b-1]
        detail.append(dict(fromM=(b-1)*250,toM=b*250,nativeS=round(n,2),instructorS=round(t,2),excessS=round(n-t,2),native=stat(ng,b-1),instructor=stat(tg,b-1),frequent=[dict(authority=k[0],signal=k[1],seconds=round(sec,2))for k,sec in g[1].most_common(4)]))
    partial=max(nt);q=dict(seed=student["seed"],nativeEnd=student["reason"],nativeSeconds=ne[0]/60,nativeRouteProgressM=round(ne[1],2),nativeOdometerM=round(student["final"]["odometerM"],2),instructorSeconds=teacher["actualEnd"][0]/60,nativeArrived=bool(student["final"]["atGoal"]),sections=detail,largestExcess=sorted(detail,key=lambda z:-z["excessS"])[:4],lastIncomplete=dict(fromM=partial*250,elapsedS=round(ne[0]/60-nt[partial],2),frequent=[dict(reason=k[0],signal=k[1],seconds=round(sec,2))for k,sec in ng[partial][1].most_common(6)]))
    out.write_text(json.dumps(q,indent=2));print({k:v for k,v in q.items()if k not in ("sections","largestExcess","lastIncomplete")})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("movie","training","receipt","out"):p.add_argument(k,type=Path)
    develop(**vars(p.parse_args()))
