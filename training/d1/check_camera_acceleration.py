"""Compare native camera inference on identical unscored model exposures."""
import argparse
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from drivers.local_vision.camera_runtime import camera_runtime, fast_camera
from drivers.local_vision.front_objects import FrontObjects
from drivers.local_vision.memory_pressure import require_headroom
from drivers.local_vision.road_scene import RoadSurface
from drivers.local_vision.sensor_harness import camera_views


def sample(source, output):
    cv2.setNumThreads(3)
    if fast_camera():
        import mlx.core as mx
        mx.set_cache_limit(128 * 1024**2)
    if json.loads(source.with_suffix(".result.json").read_text())["seed"] == 61583:
        raise ValueError("Use a development camera recording")
    model, road = FrontObjects(), RoadSurface()
    rows = []
    with zipfile.ZipFile(source.with_suffix(".inputs.zip")) as archive:
        for name in archive.namelist()[::275]:
            require_headroom()
            data = archive.read(name)
            cameras = camera_views(data)
            start = time.monotonic()
            with ThreadPoolExecutor(max_workers=1) as w:
                future = w.submit(road.segment, cameras)
                boxes = model.detect_views(cameras)
                seg = future.result()
            sec = time.monotonic() - start
            digest = hashlib.sha256()
            for view in seg.values():
                for x in view:
                    digest.update(x.tobytes())
            rows.append(dict(camera=hashlib.sha256(data).hexdigest(), seconds=sec, boxes=boxes,
                             segments=digest.hexdigest()))
    output.write_text(json.dumps(dict(runtime=camera_runtime(), rows=rows)))


def compare(paths):
    a,b = [json.loads(path.read_text()) for path in paths]
    if "detector" in a["runtime"] or b["runtime"].get("detector")!="mlx-fp32":
        raise ValueError("Expected original and accelerated execution")
    count=0
    pixel=prob=0.
    for x,y in zip(a["rows"], b["rows"], strict=True):
        if any(x[k]!=y[k] for k in ("segments","camera")) or x["boxes"].keys()!=y["boxes"].keys():
            raise ValueError("Different input or road segmentation")
        for key, original in x["boxes"].items():
            values=list(y["boxes"][key])
            for box,label,score in original:
                nearest=min((r for r in values if r[1]==label),
                            key=lambda r: np.linalg.norm(np.subtract(r[0],box)), default=None)
                if nearest is None:
                    raise ValueError(f"Missing detection in {key}")
                pixel=max(pixel,float(np.max(np.abs(np.subtract(box,nearest[0])))))
                prob=max(prob,abs(score-nearest[2]))
                count+=1
                values.remove(nearest)
            if values:
                raise ValueError("Additional detections")
    median=[float(np.median([r["seconds"] for r in x["rows"][1:]])) for x in (a,b)]
    result=dict(exposures=len(a["rows"]), boxes=count, maxPixelDelta=pixel, maxConfidenceDelta=prob,
                medianSeconds=median, speedup=median[0]/median[1])
    print(json.dumps(result))
    if count==0 or pixel>.01 or prob>.0001 or median[0]<=median[1]:
        raise ValueError("No verified acceleration")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs=2, type=Path)
    p.add_argument("--compare", action="store_true")
    args=p.parse_args()
    if args.compare:
        compare(args.files)
    else:
        sample(*args.files)
