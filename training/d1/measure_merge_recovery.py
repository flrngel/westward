"""Register the first real D1 abort that goes back to a lane ending within sight."""
import argparse,json
from pathlib import Path
from demonstration_seeds import splits
from drivers.local_vision.sensor_harness import RouteEstimate
from fork_native_entry import prepare


def run(source,itinerary,out):
    route=RouteEstimate(json.loads(itinerary.read_text()));previous=None
    out.mkdir(parents=True,exist_ok=True)
    with source.with_suffix(".jsonl").open() as rows:
        for l in rows:
            if not l.endswith("\n"):break
            r=json.loads(l);seed=r["operator"]["trafficSeed"]
            if seed not in splits(True)["train"]:raise ValueError("Unregistered training seed")
            decision=r["decisionInterval"]
            if decision["modelCalled"] and decision["maneuver"]=="abort_change" and previous:
                recovery=next(p for p in r["roadScene"]["plans"] if p["name"]=="abort_change")
                side=recovery["targetLaneSide"]
                if previous["laneSide"]==0 and side==previous["changeFrom"] and side in (-1,1) and r["modelInput"]["road"].get("merge") and "yield" in r["modelInput"]["feasiblePaths"]:
                    route.station=r["observation"]["routeEstimate"]["stationM"]
                    end=route.lane_end_ahead(side)
                    if end is not None and end<=60:
                        i=dict(seed=seed,frame=r["observationFrame"],pixels=r["modelViewSHA256"],state=r["modelInput"],query=r["modelQuery"])
                        record=dict(input=i,expected="abort_change",alternative="yield",laneRemainingM=end,
                            originalSideRelativeToIntended="left" if side<0 else "right",originalRevision=r["revision"])
                        c=out/"case.json";c.write_text(json.dumps(record,allow_nan=False))
                        prepare(source,c,out);return
            previous=r["plannerState"]
    raise ValueError("No measured original model abort to an ending lane")

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    for k in ("source","itinerary","out"):a.add_argument(k,type=Path)
    run(**vars(a.parse_args()))
