"""Reconstruct the first changed native pass vote on an identical recorded observation."""
import argparse,json
from pathlib import Path
import numpy as np
from drivers.local_vision.passing_cost import REGION_FILE,load_regions,predict
from drivers.local_vision.maneuver_features import WEIGHTS


def run(ref,candidate,checkpoint):
    w=load_regions(checkpoint/REGION_FILE,checkpoint/WEIGHTS)
    with ref.open() as a,candidate.open() as b:
        for l,z in zip(a,b):
            if not l.endswith("\n") or not z.endswith("\n"):break
            u,v=json.loads(l),json.loads(z)
            for k in ("observationFrame","inputSHA256","samples","modelInput","onboardPassGeometry","modelViewSHA256","modelQuery"):
                if u[k]!=v[k]:raise ValueError("Different source before native readout: "+k)
            if u["decisionInterval"]["modelCalled"]:
                n=tuple(u["modelInput"]["feasiblePaths"]);p=np.array([u["answers"]["maneuver"]["probabilities"][k] for k in n])
                calc=predict(n,u["modelInput"],p,u["onboardPassGeometry"],w)
                live=np.array([v["answers"]["maneuver"]["probabilities"][k] for k in n])
                np.testing.assert_allclose(calc,live,atol=1e-8,rtol=0)
                if np.argmax(p)!=np.argmax(calc):
                    if v["decisionInterval"]["maneuver"]!=n[np.argmax(calc)]:raise ValueError("Selected action was not applied")
                    return dict(frame=u["observationFrame"],source=u["inputSHA256"],original=n[np.argmax(p)],learned=n[np.argmax(calc)],largestProbabilityError=float(np.max(np.abs(calc-live))))
            if u["command"]!=v["command"]:raise ValueError("Control differs before a changed D1 vote")
    raise ValueError("No verified change yet")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("ref","candidate","checkpoint"):p.add_argument(k,type=Path)
    print(json.dumps(run(**vars(p.parse_args()))))
