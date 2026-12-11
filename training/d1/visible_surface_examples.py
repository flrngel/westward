"""Match camera-visible semantic and metric-depth labels to the recorded lane checks."""
import argparse,base64,gzip,hashlib,io,json,math
from collections import Counter
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright
from camera_plan_archive import reuse_complete
from collect_recorded_maneuvers import equal_bus
from demonstration_seeds import SEEDS
from drivers.local_vision.lane_change import check_change,lane_offset
from drivers.local_vision.road_scene import CODES,GROUND,UNKNOWN,OCCLUDED,ROAD,WHITE,XX,ZZ,ground_pixels
from drivers.local_vision.trajectory_planner import forecast_intersection
from drivers.local_vision.surround_scene import RIG
from teacher_queue_returns import sha

CAMERAS=('front-main','front-wide','front-narrow','rear','left-repeater','left-pillar','right-pillar','right-repeater')
LUT=np.zeros(256,dtype='u1');LUT[np.frombuffer(CODES.encode(),'u1')]=np.arange(len(CODES))
REPLAY="""async seq=>{const photos=[];for(const [frame,cmd,odo,photo,label] of seq){
let exposure=null;if(photo)exposure=rec.observe();else rec.takeTrainingInstruments();
if(label)photos.push([frame,exposure.jpeg,exposure.samples,await rec.trainingSurfaceLabels()]);
const {info:i}=rec.trialStep(cmd);if(i.frame!==frame+12||Math.abs(i.odometerM-odo)>1e-6||i.contacts.contacts||i.collisions||
i.contacts.peopleHit||i.disabled||i.motion!=='road'||i.signalCrossings.some(a=>a.aspect==='red'))throw Error('Changed teacher at '+frame);
}return photos;}"""


def grid_of(q):
    return LUT[np.frombuffer("".join(q["surface"]).encode(),"u1")].reshape(len(q["surface"]),-1)


def blocked(q):
    sc=q["scene"];vi=q["observation"]["vision"];veh=q["observation"]["vehicle"];v=veh["wheelSpeedMps"];g=vi["frontGapM"]
    if q["changing"] or abs(sc["laneOffsetFromItineraryM"])>.1 or sc["crosswalk"] or q["observation"]["surround"]["cornerHazard"] or sc["occludedSides"]:return []
    if g is None or g>48 or g<2.8 or v<-.02 or not vi["rangeObserved"] or vi.get("provisionalRange"):return []
    line=sc["signal"]["stopLineM"];j=sc["junction"];turn=q["observation"]["routeEstimate"]["nextTurn"]
    if (line is not None and line<24) or (j and j["kind"]=="intersection" and -6<j["distanceM"]<18) or (turn and turn["distanceM"]<55):return []
    grid=grid_of(q);res=[]
    for side in (-1,1):
        offset=lane_offset(sc["map"]["laneOptions"],side,34)
        if offset is None:continue
        why=check_change(sc["lane"],offset,grid,sc["actors"],v,forecast_intersection)
        if why in ("adjacent lane unverified","rear visibility insufficient"):res.append([side,offset,why])
    return res


def select(root,seed):
    photos={};rows={};jobs={};regular={}
    for l in gzip.open(root/str(seed)/"camera-choices.jsonl.gz","rt"):
        q=json.loads(l);f=q["frame"];photos[f]=q["image"];a=blocked(q)
        if a:jobs[f]=a;rows[f]=q
        bucket=f//720;key=hashlib.sha256(f"{seed}/{f}/road".encode()).digest()
        if bucket not in regular or key<regular[bucket][0]:regular[bucket]=(key,f,q)
    # Spread regular traffic across the whole trip; blocked cases are kept separately.
    for _,f,q in sorted(regular.values(),key=lambda v:v[0])[:100]:
        jobs.setdefault(f,[]);rows[f]=q
    return photos,jobs,rows


def votes(mask):
    if mask.shape!=(360,1280,3):raise ValueError("Invalid multicamera label sheet")
    hits=np.zeros(XX.shape,dtype="u1");bad=np.zeros_like(hits)
    for i,name in enumerate(CAMERAS):
        tile=mask[(i//4)*180:(i//4+1)*180,(i%4)*320:(i%4+1)*320]
        cls=tile[:,:,0];depth=.01*(tile[:,:,1].astype("f4")*256.+tile[:,:,2])
        if not set(np.unique(cls))<={0,48,96,144,192}:raise ValueError("Non-discrete surface classes")
        u,v,w=ground_pixels(name);rig=RIG[name];yaw,pitch=np.radians([rig["yaw"],rig["pitch"]])
        x=XX+rig["position"][0];z=ZZ-rig["position"][2];expect=np.cos(pitch)*(np.sin(yaw)*x+np.cos(yaw)*z)-np.sin(pitch)*rig["position"][1]
        aligned=(w>.09)&(expect>0)&(abs(expect-depth[v,u])<=.22+.026*np.maximum(0,expect))
        # A patch must be visibly asphalt as well as the right distance away. A road
        # farther behind the curb or past an overpass cannot certify this ground cell.
        eroded=cv2.erode((cls==48).astype("u1"),np.ones((3,3),"u1"))
        hits+=((eroded[v,u]>0)&aligned).astype("u1")
        bad+=(np.isin(cls[v,u],[96,192])&aligned).astype("u1")
    return hits,bad


def run(cams,tapes,out,seed,url):
    if seed not in SEEDS or not reuse_complete(tapes,cams,seed,None,True):raise ValueError("Unregistered or incomplete source")
    cv2.setNumThreads(1);d=out/str(seed);d.mkdir(exist_ok=True,parents=True)
    photos,jobs,queries=select(cams,seed);raw=tapes/f"{seed}-source.jsonl"
    tape=[(r["frame"],r["command"],r["odo"],r["bus"]) for l in raw.open() if(r:=json.loads(l))]
    records=[];excluded=[];counts=Counter();sites={1:set(),2:set()}
    with sync_playwright() as pw:
        b=pw.chromium.launch(channel="chrome",args=["--use-angle=metal"])
        try:
            pg=b.new_page(viewport={"width":1600,"height":900})
            pg.route("**/visible-road-labels",lambda r:r.fulfill(content_type="text/html",body="<canvas></canvas>"));pg.goto(url.rstrip("/")+"/visible-road-labels")
            pg.evaluate("async seed=>{const{run}=await import('/scripts/nike-commute/film.js');window.rec=await run({modelDrive:true,trainingLaneTrials:true,trafficDensity:'moderate',seed});rec.resetTrial({seed,station:0})}",seed)
            for k in range(0,len(tape)-1,24):
                inds=list(range(k,min(k+24,len(tape)-1)))
                seq=[[tape[i][0],tape[i][1],tape[i+1][2],tape[i][0] in photos,tape[i][0] in jobs] for i in inds]
                for f,rgb,bus,labs in pg.evaluate(REPLAY,seq):
                    q=queries[f]
                    if not equal_bus(tape[f//12][3],bus):raise ValueError("Different measured wheel state")
                    image=base64.b64decode(rgb);png=base64.b64decode(labs)
                    with Image.open(cams/str(seed)/photos[f]) as im,Image.open(io.BytesIO(image)) as mosaic:
                        if hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()!=q["pixels"]:raise ValueError("Altered D1 photo")
                        if im.convert("RGB").crop((0,48,624,312)).tobytes()!=mosaic.convert("RGB").resize((624,264),Image.Resampling.BILINEAR).tobytes():
                            excluded.append(f);continue
                    g=grid_of(q);mask=np.array(Image.open(io.BytesIO(png)).convert('RGB'));hi,bad=votes(mask)
                    sc=q['scene'];v=q["observation"]["vehicle"]["wheelSpeedMps"];rescued={}
                    for side,offset,why in jobs[f]:
                        counts["blocked"]+=1;counts["blockedSlow"]+=int(v<.8)
                        for threshold in (1,2):
                            # Never replace observed sidewalk or any road marking. All
                            # actor, paint, rear and braking checks below remain active.
                            fix=np.isin(g,[UNKNOWN,OCCLUDED])&(hi>=threshold)&(bad==0)
                            alt=np.where(fix,ROAD,g)
                            r=check_change(sc["lane"],offset,alt,sc["actors"],v,forecast_intersection)
                            if not r:
                                sites[threshold].add(f//600);counts["clear"+str(threshold)]+=1
                                counts["clearSlow"+str(threshold)]+=int(v<.8);rescued.setdefault(side,[]).append(threshold)
                    (d/f"{f}.jpg").write_bytes(image);(d/f"{f}.png").write_bytes(png)
                    records.append(dict(frame=f,raw=hashlib.sha256(image).hexdigest(),label=hashlib.sha256(png).hexdigest(),
                            sourcePixels=q["pixels"],blocked=jobs[f],newlySupported=rescued))
            pg.evaluate("rec.closeSurfaceLabels()")
        finally:b.close()
    rf=d/"pairs.jsonl";rf.write_text("".join(json.dumps(x)+"\n" for x in records))
    card=dict(seed=seed,tape=sha(raw),pairs=sha(rf),retained=len(records),excluded=excluded,counts=dict(counts),windows={str(k):len(v) for k,v in sites.items()})
    (d/"receipt.json").write_text(json.dumps(card,indent=2));print(seed,card["counts"],card["windows"],len(records),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("cams","tapes","out"):p.add_argument(n,type=Path)
    p.add_argument("--seed",type=int,required=True);p.add_argument("--url",required=True)
    run(**vars(p.parse_args()))
