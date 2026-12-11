"""Compare a navigation curvature limit with actual independently driven, camera-observed bends."""
import argparse,gzip,itertools,json,math
from pathlib import Path
from collections import Counter
import numpy as np


def run(root,out):
    report={}
    for seed in (8421,11003,152003,152009,17389,29443):
        p=root/str(seed);card=json.loads((p/"complete.json").read_text());hits=[];counts=Counter()
        with gzip.open(p/"camera-choices.jsonl.gz","rt") as a,gzip.open(p/"teacher-motion.jsonl.gz","rt") as b:
            for al,bl in zip(a,b,strict=True):
                q,y=json.loads(al),json.loads(bl)
                if q["frame"]!=y["frame"] or q["pixels"]!=y["pixels"] or q["seed"]!=seed:raise ValueError("Mismatched camera and motion")
                counts["exposures"]+=1
                o=q["observation"];nav=o["routeEstimate"];v=o["vehicle"]["wheelSpeedMps"];vis=o["vision"];sc=q["scene"]
                cap=nav["curveSpeedMph"]*.44704;limit=min(nav["limitMph"],40)*.44704
                if limit-cap<1.33 or nav["remainingM"]<75:continue
                counts["curveLimited"]+=1
                if (q["changing"] or sc["rule"] or sc["crosswalk"] or sc["occludedSides"] or vis["frontGapM"] is not None or (nav["signalAheadM"] is not None and nav["signalAheadM"]<65)):continue
                m=q["state"]["feasiblePaths"]
                if "proceed" not in m or abs(m["proceed"]["targetMph"]*.44704-cap)>.25:continue
                counts["independentlyBinding"]+=1
                arc=np.array(y["arc"])
                if len(arc)<15 or min(arc[:,2])-cap<.9 or max(arc[:,2])>limit+.15:continue
                coords=np.vstack([np.zeros(2),arc[:,:2]]);ds=np.diff(coords,axis=0);a1=np.unwrap(np.arctan2(ds[:,0],ds[:,1]));w=np.diff(a1)/.2
                ay=abs(w*.5*(arc[1:,2]+arc[:-1,2]));body=abs(o["vehicle"]["lateralAccelMps2"])
                if max(ay)>1.9 or body>1.9:continue
                counts["comfortableFasterTrajectory"]+=1
                hits.append(dict(frame=q["frame"],station=nav["stationM"],capMps=cap,speed=v,maximumLateralMps2=float(max(ay)),exampleWindowS=3))
        if counts["exposures"]!=card["stats"]["photos"]:raise ValueError("Incomplete camera archive")
        runs=[list(rows) for _,rows in itertools.groupby(enumerate(hits),lambda z:z[1]["frame"]-12*z[0])]
        report[seed]=dict(counts=dict(counts),observedDurationS=.2*len(hits),independent100mBins=len({int(h["station"]//100) for h in hits}),episodes=[dict(begin=g[0][1],endFrame=g[-1][1]["frame"],samples=len(g)) for g in runs])
    out.write_text(json.dumps(report,indent=2,allow_nan=False));print({k:[v["counts"],v["independent100mBins"]] for k,v in report.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path);run(**vars(p.parse_args()))
