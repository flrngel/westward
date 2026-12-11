"""Label real near-car camera crops using synchronized, separately stored evaluation geometry."""
import argparse, hashlib, json, math
from pathlib import Path
from zipfile import ZipFile
import cv2, numpy as np
from drivers.local_vision.sensor_harness import camera_views
from drivers.local_vision.surround_scene import body_image_box, RIG

SEEDS=(8421,17389,29443)


def iou(a,b):
    if b is None:return 0.
    w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]))
    return w*h/max(1.,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h)


def collect(root,out,seed):
    if seed not in SEEDS:raise ValueError("Unregistered archive")
    out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(1)
    samples=[];meta=[];manifest=json.loads((root/str(seed)/"sections.json").read_text())
    for j,seg in enumerate(manifest["segments"]):
        folder=root/seg["directory"]
        rr=json.loads((folder/"drive.result.json").read_text())
        if rr["seed"]!=seed or rr["routeIndex"]!=2 or rr["trafficDensity"]!="moderate":raise ValueError("Wrong physical source")
        prev={};before=len(meta)
        with (folder/"drive.jsonl").open() as drive,(folder/"episodes/evaluator-traffic.jsonl").open() as labels,ZipFile(folder/"drive.inputs.zip") as cam:
            for i,(obs,truth) in enumerate(zip(drive,labels,strict=True)):
                if i%5:continue
                q=json.loads(obs);g=json.loads(truth);fr=q["observationFrame"]
                if fr!=g["frame"]:raise ValueError("Unmatched label time")
                nearby=[{**a,"heightM":1.55,"roadHeightRelativeM":0.} for a in g["actors"] if a["kind"]=="car" and math.hypot(*a["center"])<22]
                if not nearby:continue
                memo={};views=None
                for tr in q["observation"]["surround"]["tracks"]:
                    if tr["ageS"]>.01 or tr["kind"]!="car" or math.hypot(tr["rightM"],tr["forwardM"])>18:continue
                    for name,(u,v,w,h) in tr.get("imageBoxes",{}).items():
                        if min(w,h)<23:continue
                        if name not in memo:memo[name]=[body_image_box(a,name) for a in nearby]
                        obs_box=[u,v,min(320.,u+w),min(180.,v+h)]
                        matches=sorted(((iou(obs_box,b),k) for k,b in enumerate(memo[name])),reverse=True)
                        if matches[0][0]<.54 or (len(matches)>1 and matches[0][0]-matches[1][0]<.17):continue
                        score,k=matches[0];a=nearby[k];key=(a["actorId"],name)
                        if fr-prev.get(key,-360)<180:continue
                        prev[key]=fr
                        if views is None:
                            jpg=cam.read(f"{fr:07d}.jpg")
                            if hashlib.sha256(jpg).hexdigest()!=q["inputSHA256"]:raise ValueError("Different measured photograph")
                            views=camera_views(jpg)
                        im=views[name];r=im.shape[1]/320
                        x0,y0,x1,y1=[int(round(z*r)) for z in obs_box]
                        crop=im[max(0,y0):min(im.shape[0],y1),max(0,x0):min(im.shape[1],x1)]
                        if min(crop.shape[:2])<8:continue
                        axis=tr.get("body",{}).get("axisDeg");sc_actor=next((s for s in q["roadScene"]["actors"] if s["id"]==tr["id"]),{})
                        scene_yaw=sc_actor.get("footprint",{}).get("axisDeg")
                        focal=160/math.tan(math.radians(RIG[name]["hfov"]*.5))
                        ray=RIG[name]["yaw"]+math.degrees(math.atan((u+w*.5-160)/focal))
                        samples.append(cv2.resize(crop,(48,40),interpolation=cv2.INTER_AREA))
                        meta.append(dict(section=j,frame=fr,id=a["actorId"],camera=name,ray=ray,box=obs_box,
                            yaw=a["axisDeg"],near=math.hypot(*a["center"]),measured=axis,geometric=scene_yaw,single=len(tr["imageBoxes"])==1,
                            right=tr["rightM"],forward=tr["forwardM"],match=float(score)))
        print(seed,j,len(meta)-before,flush=True)
    if not samples:raise ValueError("No matched camera crops")
    target=out/f"{seed}.npz";np.savez_compressed(target,crops=np.stack(samples),meta=np.array(json.dumps(meta)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("out",type=Path);p.add_argument("--seed",required=True,type=int)
    collect(**vars(p.parse_args()))
