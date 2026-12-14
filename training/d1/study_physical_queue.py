"""Measure whether camera-held queue leaders have actually started moving before recommending a restart."""
import argparse,gzip,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from label_body_motion import SEEDS,transform

def run(root,truth,vetoes,out):
    qset={(a["seed"],a["frame"]) for l in vetoes.open() if (a:=json.loads(l))["reason"]=="standing queue" and a["startMps"]<1.5}
    report={};out.mkdir(exist_ok=True,parents=True)
    for seed in SEEDS:
        p=root/str(seed);rc=json.loads((truth/f"{seed}.json").read_text());card=json.loads((p/"complete.json").read_text())
        if rc["source"]!=card["source"]:raise ValueError("Unverified queue drive")
        poses={}
        with gzip.open(truth/f"{seed}.jsonl.gz","rt")as f:
            for l in f:
                a=json.loads(l)
                if a["frame"]>rc["verifiedThrough"]:break
                poses[a["frame"]]=a["observer"],{x[0]:x for x in a["actors"]}
        c=Counter();prev=None;hist=[]
        with gzip.open(p/"camera-choices.jsonl.gz","rt")as f,gzip.open(out/f"{seed}.jsonl.gz","wt")as sink:
            for l in f:
                a=json.loads(l);fr=a["frame"];o=a["observation"];v=o["vehicle"];vis=o["vision"];g=vis["frontGapM"];m=vis["mainLead"];w=vis["wideLead"]
                veto=(seed,fr)in qset
                if veto:c["veto"]+=1
                if (fr+60>rc["verifiedThrough"] or not 0<=v["wheelSpeedMps"]<3.5 or g is None or not 1.3<g<9 or not m or not w
                    or not m["inPath"] or not w["inPath"] or m["clippedSide"] or w["clippedSide"] or m.get("trackId") is None or m.get("trackId")!=w.get("trackId")):prev=None;hist=[];continue
                tr=next((t for t in a["scene"]["actors"] if t["id"]==m["trackId"] and t["kind"] in ("car","truck","bus") and not t.get("cycleAmbiguous")),None)
                if not tr:prev=None;hist=[];continue
                b=tr["footprint"];cx,cz=b["center"];ax=b.get("axisDeg")
                if (b.get("cameraCount",0)<2 or (b.get("boxIoU")or 0)<.65 or ax is None or abs(math.sin(math.radians(ax)))>.35 or abs(cx)>1.2 or tr["ageS"]>.03 or not tr["forecast"]):prev=None;hist=[];continue
                wo,ac=poses[fr];real={k:transform(a,wo)for k,a in ac.items() if a[1]in ("car","truck","bus","van")}
                ds=sorted((float(np.linalg.norm(z[:2]-b["center"])),k)for k,z in real.items()if abs(z[0])<2.4 and z[1]>2.)
                if not ds or ds[0][0]>1.75 or len(ds)>1 and ds[1][0]-ds[0][0]<1.25:prev=None;hist=[];continue
                k=ds[0][1];z=real[k];end=[poses[fr+j*12][1].get(k) for j in range(6)]
                if not all(end) or abs(math.sin(z[2]))>.38:prev=None;hist=[];continue
                physical=np.array([transform(item,wo) for item in end]);vel=np.diff(physical[:,:2],axis=0)/.2
                if max(abs(vel[:,0]))>1.5 or min(vel[:,1])<-.45:prev=None;hist=[];continue
                gap=z[1]-2.33-.5*(abs(math.sin(z[2]))*z[3]+abs(math.cos(z[2]))*z[4]);base=max(0.,v["wheelSpeedMps"]-(vis["closingMps"]or 0))
                if veto:
                    c["verifiedVeto"]+=1;c["initiallyStill" if vel[0,1]<.4 else "rollingBelowRelease" if vel[0,1]<1.25 else "alreadyDeparted"]+=1
                    c["lowReportedSpeed"]+=int(base<1.25 and min(vel[:3,1])>=1.25);c["underRange"]+=int(gap-g>1)
                # Only measurements above this line include physical identities, positions and future motion.
                # Nothing below uses an identity or world pose as an inference feature.
                src=vis["rangeSources"];lamp=bool(vis["rearBrakeFaces"]);cur=[v["wheelSpeedMps"],v["yawRateDegS"]/10,g,base,cz,m["imageBox"][2],m["imageBox"][3],w["imageBox"][2],w["imageBox"][3],m["gapM"],w["gapM"],m.get("monocularGapM")or 0,w.get("monocularGapM")or 0,float(lamp),src.get("trackedRearPanel")or 0,src.get("rearLampHousings")or 0]
                if prev!=(fr-12,tr["id"]):hist=[]
                prev=(fr,tr["id"]);hist=(hist+[cur])[-6:]
                if len(hist)<4:continue
                old=np.array(hist[-4]);now=np.array(cur);x=np.r_[now,(now-old)/.6,(now-np.array(hist[-2]))/.2]
                c["trainable"]+=1
                sink.write(json.dumps(dict(seed=seed,frame=fr,station=o["routeEstimate"]["stationM"],track=tr["id"],physicalTrack=k,x=x.tolist(),sourceGap=g,measuredGap=gap,sourceLeadMps=base,trueNow=vel[0,1],trueNextMinimum=min(vel[:4,1]),trueMean=float(np.mean(vel[:4,1])),veto=veto),allow_nan=False)+"\n")
        report[seed]=dict(c)
    (out/"report.json").write_text(json.dumps(report,indent=2));print(report,flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","truth","vetoes","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
