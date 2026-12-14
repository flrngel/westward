"""Replay the actual student camera, instruments and memory around an interrupted return."""
import argparse,copy,hashlib,json,random
from pathlib import Path
from zipfile import ZipFile
from collect_fresh_choices import CollectionPolicy
from collect_recorded_maneuvers import PreviousControl
from demonstration_seeds import splits
from drivers.local_vision.direct_policy import queue_hold
from drivers.local_vision.inertial_calibration import CalibratedGyro
from drivers.local_vision.memory_pressure import require_headroom
from drivers.local_vision.sensor_harness import SensorHarness


def run(folder,nav,sensor):
    source=folder/"original";case=json.loads((folder/"case.json").read_text());i=case["input"];seed=i["seed"]
    if seed not in splits(True)["train"]:raise ValueError("Independent student required")
    route=json.loads(nav.read_text());p=CollectionPolicy(route,random.Random(seed));p.model=PreviousControl();p.decision_input_schema="road";p.harness.inertial_calibration=CalibratedGyro(sensor)
    last=None;seen=0;hold=False
    with source.with_suffix(".jsonl").open() as rows,ZipFile(source.with_suffix(".inputs.zip")) as z:
        for line in rows:
            r=json.loads(line);fr=r["observationFrame"];rgb=z.read(f"{fr:07d}.jpg")
            if hashlib.sha256(rgb).hexdigest()!=r["inputSHA256"] or r["operator"]["trafficSeed"]!=seed:raise ValueError("Changed camera prefix")
            if seen%30==0:require_headroom()
            if fr!=i["frame"]:
                packet=p.harness.observe(rgb,r["samples"]);p.harness.applied_rack_request=450*r["command"]["steer"]
                v=max(0.,packet['vehicle']['wheelSpeedMps']);vis=packet['vision']
                hold=queue_hold(hold,vis['frontGapM'],v,max(0,v-vis['closingMps']) if vis['closingMps'] is not None else 0.)
                last=r["plannerState"];seen+=1;continue
            if last is None:raise ValueError("Expected original active merge")
            p.queue_hold=hold;p.restore(copy.deepcopy(last));packet=p.harness.observe(rgb,r["samples"]);prior=(copy.deepcopy(p.planner),copy.deepcopy(p.road_users),copy.deepcopy(p.intent),copy.deepcopy(p.recent_context),p.clear_since)
            def trial(on):
                p.planner,p.road_users,p.intent,p.recent_context,p.clear_since=copy.deepcopy(prior);p.queue_hold=hold;p.planner.bound_recovery_lane=on
                return p._decide_packet(rgb,packet)[3]
            ref=trial(False);test=trial(True)
            if ref['modelInput']!=r['modelInput'] or ref['modelQuery']!=r['modelQuery'] or ref['modelViewSHA256']!=i['pixels']:raise ValueError("Original native packet is not reproducible")
            a,b=[next(v for v in q['roadScene']['plans'] if v['name']=='abort_change') for q in (ref,test)]
            if not(a['allowed'] and b['recoveryPocketM']<a['timed'][-1][2]+2.33 and
                   (not b['allowed'] or b['timed'][-1][2]+2.33<=b['stopBeforeM']+.01) and b['targetMps']<a['targetMps']):raise ValueError("New proposal did not obey the same ending-lane limit")
            out=dict(seed=seed,frame=fr,verifiedPrefix=seen,initialPixels=i["pixels"],before=a,after=b,originalMenu=list(ref['modelInput']['feasiblePaths']),newMenu=list(test['modelInput']['feasiblePaths']))
            (folder/"envelope.json").write_text(json.dumps(out,indent=2));print(fr,seen,a['targetMps'],b['targetMps'],b['recoveryPocketM'],b['reason'],out['newMenu'],flush=True);return
    raise ValueError("Requested native recovery missing")
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("folder","nav","sensor"):ap.add_argument(n,type=Path)
    run(**vars(ap.parse_args()))
