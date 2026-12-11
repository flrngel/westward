"""Reject a duplicate pass-only evaluation without treating a replay as a drive."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from build import view
from check_focus import frozen_model
from compare_commute import receipt
from local_fit import capture
from drivers.local_vision.camera_runtime import camera_runtime
from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.maneuver_head import ManeuverAdapter
from drivers.local_vision.memory_pressure import require_headroom
from drivers.local_vision.pass_margin import FILE as MARGIN
from drivers.local_vision.passing_cost import FILE as COST, REGION_FILE


def identity(ck):
    h=hashlib.sha256()
    for f in sorted(ck.glob("*.safetensors")):
        if f.name not in {WEIGHTS,COST,REGION_FILE,MARGIN}:
            raise ValueError("Only a pass readout can change in this test")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def audit(movie,source,candidate):
    m=receipt(movie)
    if m["policyRevision"]!=identity(source) or m["decisionInputSchema"]!="road":
        raise ValueError("Different source checkpoint or camera prompt")
    if m["cameraRuntime"]!=camera_runtime():
        raise ValueError("Use the original engine")
    if (source/WEIGHTS).read_bytes()!=(candidate/WEIGHTS).read_bytes():
        raise ValueError("Expected identical parent maneuver weights")
    info=dict(source=m["policyRevision"],candidate=identity(candidate),seed=m["seed"],
              decisions=0,opportunities=0,firstDifferentFrame=None,kind="pass-only screening replay")
    old,new=ManeuverAdapter(source),ManeuverAdapter(candidate)
    model=None
    with movie.with_suffix(".jsonl").open()as rows,ZipFile(movie.with_suffix(".inputs.zip"))as pictures:
        for i,line in enumerate(rows):
            r=json.loads(line)
            frame=r["observationFrame"]
            if frame!=i*12:
                raise ValueError("Discontinuous exposure history")
            if not r["decisionInterval"]["modelCalled"]:
                continue
            info["decisions"]+=1
            g=r["onboardPassGeometry"]
            if not g:
                continue
            info["opportunities"]+=1
            require_headroom()
            if model is None:
                model=frozen_model()
            # Only the reconstructed pre-decision view, logged model prompt
            # and onboard geometry enter this calculation. No rewards or fitting.
            data=view(r,pictures.read(f"{frame:07}.jpg"))
            with Image.open(io.BytesIO(data)) as image,capture(model.engine) as slot:
                act=model.system_one(r["modelInput"],r["modelQuery"],media=[image.convert("RGB")])["answers"]["maneuver"]
            names=tuple(r["modelInput"]["feasiblePaths"])
            prior=np.array([act["probabilities"][n]for n in names])
            def readout(head):
                return head.predict(names,slot["hidden"],r["modelInput"],prior,geometry=g)
            p=readout(old)
            expected=r["answers"]["maneuver"]
            np.testing.assert_allclose(p,[expected["probabilities"][k] for k in names],atol=1.e-6,rtol=0)
            if names[np.argmax(p)]!=expected["choice"] or expected["choice"]!=r["decisionInterval"]["maneuver"]:
                raise ValueError("Original D1 action not reproduced")
            if np.argmax(p)!=np.argmax(readout(new)):
                info["firstDifferentFrame"]=frame
                break
        else:
            if i+1!=m["controlTicks"] or info["decisions"]!=m["modelCalls"]:
                raise ValueError("Incomplete original tape")
    info["duplicateOnTape"]=info["firstDifferentFrame"] is None
    return info


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("movie","source","candidate","report"):
        p.add_argument(name,type=Path)
    q=p.parse_args()
    result=audit(q.movie,q.source,q.candidate)
    q.report.write_text(json.dumps(result,indent=2))
    print(result)
