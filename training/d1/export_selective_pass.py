"""Verify a deployed selective D1 readout at every original decision slot."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from drivers.local_vision.maneuver_features import WEIGHTS
from drivers.local_vision.pass_margin import FILE, SCHEMA, load, predict
from fit_selective_pass import ranked, read
from fit_native_pass_slots import grade


def export(src, parent, report):
    result = json.loads(report.read_text())
    if not result["passed"]:
        raise ValueError("Refusing to export a rejected fit")
    model = {k:np.ascontiguousarray(v) for k,v in np.load(report.with_suffix(".npz"), allow_pickle=False).items()}
    ck = report.parent/"checkpoint"
    ck.mkdir(exist_ok=True)
    shutil.copy2(parent/WEIGHTS, ck/WEIGHTS)
    save_file(model, str(ck/FILE), metadata=dict(schema=SCHEMA, base=hashlib.sha256((ck/WEIGHTS).read_bytes()).hexdigest()))
    live = load(ck/FILE, ck/WEIGHTS)
    for k, x in model.items():
        np.testing.assert_array_equal(live[k], x)
    count = 0
    for group, rows in read(src,parent).items():
        outcomes = []
        for r, (margin, (seed, change, _)) in zip(rows, ranked(rows,model),strict=True):
            names, p, s, n, g, hidden, seconds, _ = r
            q = predict(names, hidden, s, p, {n:g}, live)
            delta = int(np.argmax(q)==names.index(n))-int(np.argmax(p)==names.index(n))
            expected = change if margin>=model["cutoff"][0] and change<0 else 0
            if delta!=expected or abs(sum(q)-1)>1.e-5 or min(q)<0:
                raise ValueError("Changed action on reload")
            outcomes.append((seed,delta,delta*seconds))
            count += 1
        if grade(outcomes)!=result["scores"][group]:
            raise ValueError("Different time loss on reload")
    print(count, "verified native slots")
    result["verifiedSlots"] = count
    report.write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("src","parent","report"):
        p.add_argument(name,type=Path)
    export(**vars(p.parse_args()))
