"""Reobserve original cameras and check proposed upstream lane returns in a detached copy of the planner."""
import argparse,copy,hashlib,json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import cv2
from incumbent_pass_cases import CameraSampler
from drivers.local_vision.trajectory_planner import TrajectoryPlanner
from drivers.local_vision.memory_pressure import require_headroom


class Original:
    def system_one(self,state,query,media):
        if self.orig["modelInput"]!=state or self.orig["modelQuery"]!=query or self.orig["modelViewSHA256"]!=hashlib.sha256(media[0].tobytes()).hexdigest():
            raise ValueError("Different original D1 exposure at "+str(self.orig["observationFrame"]))
        return {"answers":self.orig["answers"]}


class Shadow(TrajectoryPlanner):
    def plan(self,*args):
        row=self.row;g=row["modelInput"]["road"];v=row["modelInput"]["vehicle"]["wheelSpeedMps"]
        if g.get("merging") and 0<=v<=1.25 and g["signalForOurApproach"] in ("green","red") and row["observationFrame"]>1800:
            probe=TrajectoryPlanner();probe.restore(self.state());probe.checked_upstream_return=True
            packet,route,grid,cross,edges,now,hold,vectors=args
            z=probe.plan(copy.deepcopy(packet),copy.copy(route),grid.copy(),copy.deepcopy(cross),copy.deepcopy(edges),now,hold,copy.deepcopy(vectors));added=[p for p in z["plans"] if "upstreamReturnBarM" in p]
            if added:
                item=dict(frame=row["observationFrame"],aspect=g["signalForOurApproach"],meters=g["stopLineAheadM"],
                    original=list(row["modelInput"]["feasiblePaths"]),proposed=[dict(name=p["name"],allowed=p["allowed"],reason=p["reason"],speed=p["targetMps"],bar=p["upstreamReturnBarM"])for p in added])
                self.evidence.append(item)
        return super().plan(*args)


def run(nav,source,out):
    cv2.setNumThreads(1);h=CameraSampler(json.loads(nav.read_text()));h.passing_lane_horizon=False;h.model=Original();h.planner=Shadow();h.planner.evidence=[]
    receipt=json.loads(source.with_suffix(".result.json").read_text())
    if receipt["seed"]!=152009 or receipt["decisionInputSchema"]!="road" or receipt["startFrame"] or receipt["branchedFrom"]:raise ValueError("Expected original independent training drive")
    with ZipFile(source.with_suffix(".inputs.zip")) as photos,source.with_suffix(".jsonl").open() as tape:
        for k,l in enumerate(tape):
            row=json.loads(l);fr=row["observationFrame"]
            if k%30==0:require_headroom()
            raw=photos.read(f"{fr:07}.jpg");h.model.orig=h.planner.row=row
            if fr!=12*k or hashlib.sha256(raw).hexdigest()!=row["inputSHA256"]:raise ValueError("Broken camera sequence")
            cmd,_,_,r=h.decide(raw,row["samples"])
            bad=[key for key in ("modelInput","modelViewSHA256","decisionInterval") if r[key]!=row[key]]
            if cmd!=row["command"]:bad.append("command")
            if bad:
                partial=dict(verifiedTicks=k,firstMismatch=fr,fields=bad,events=[e for e in h.planner.evidence if e["frame"]<fr],
                    original={key:row[key] for key in bad},rebuilt={key:(cmd if key=="command" else r[key]) for key in bad})
                out.with_suffix(".unmatched.json").write_text(json.dumps(partial,allow_nan=False))
                raise ValueError("Different native source at "+str(fr)+" in "+", ".join(bad))
    es=h.planner.evidence;z=dict(ticks=k+1,proposed=len(es),legal=sum(any(v["allowed"]for v in q["proposed"])for q in es),reasons=dict(Counter(str(v["reason"]) for q in es for v in q["proposed"])),events=es)
    out.write_text(json.dumps(z,indent=2,allow_nan=False));print({k:v for k,v in z.items() if k!="events"},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("nav","source","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
