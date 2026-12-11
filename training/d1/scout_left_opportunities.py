"""Sample physically present left passing opportunities under the native camera planner."""
import argparse,gzip,hashlib,json,random
from pathlib import Path
import cv2
from playwright.sync_api import sync_playwright
from collect_commitment_returns import drive,observe
from collect_early_lane_sites import LaneKeeper
from pass_scout_sets import seeds
from collect_fresh_choices import CollectionPolicy
from drivers.local_vision.inertial_calibration import CalibratedGyro
from drivers.local_vision.memory_pressure import require_headroom
from teacher_queue_returns import sha


def collect(out,sensor,seed,url):
    if seed not in seeds(out):raise ValueError("Only prespecified training traffic")
    folder=out/str(seed);folder.mkdir(parents=True,exist_ok=True);tape=folder/"scout.jsonl.gz"
    if (folder/"receipt.json").exists():
        if json.loads((folder/"receipt.json").read_text())["tape"]!=sha(tape):raise ValueError("Damaged scout trace")
        return
    cv2.setNumThreads(1)
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900});pg.route("**/scout-left",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"))
            pg.goto(url.rstrip("/")+"/scout-left")
            nav=pg.evaluate("""async seed=>{const{run}=await import('/scripts/nike-commute/film.js');
                window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});
                return rec.resetTrial({seed,station:0})}""",seed)
            policy=CollectionPolicy(nav,random.Random(seed));policy.model=LaneKeeper();policy.decision_input_schema="road";policy.describe_passing_lanes=True
            policy.harness.inertial_calibration=CalibratedGyro(sensor);odometer=0.;site=None;incidents=None
            with gzip.open(tape,"wt") as f:
                for j in range(225):
                    if j%40==0:require_headroom()
                    rgb,bus=observe(pg);cmd,_,_,r=policy.decide(rgb,bus);fr=j*12;m=r["modelInput"]["feasiblePaths"]
                    record=dict(frame=fr,odo=odometer,bus=bus,command=cmd,paint=r["roadScene"]["map"]["markings"],camera=hashlib.sha256(rgb).hexdigest())
                    f.write(json.dumps(record,allow_nan=False)+"\n")
                    if fr>=600 and "proceed" in m and "passingLane" in m.get("change_left",{}) and r["decisionInterval"]["modelCalled"]:
                        site=[fr,"change_left"];break
                    state=drive(pg,cmd)
                    if state["frame"]!=fr+12:raise ValueError("Lost sensors in bridge scout")
                    odometer=state["odometerM"]
                    if any(state["incidents"]):incidents=state["incidents"];break
            receipt=dict(seed=seed,site=site,incident=incidents,observations=j+1,tape=sha(tape),sensor=sha(sensor),
                         placement="camera through-action scout",station=0,density="moderate")
            (folder/"receipt.json").write_text(json.dumps(receipt,indent=2));print(receipt,flush=True)
        finally:b.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);p.add_argument("sensor",type=Path)
    p.add_argument("--seed",required=True,type=int);p.add_argument("--url",required=True);collect(**vars(p.parse_args()))
