"""Attribute a physical change separately to the D1 pass decision and the longitudinal estimator."""
import argparse, json
from pathlib import Path
from grade_motion_transfer import grade


def evaluate(root, base):
    trials=[]
    for seed in (367021,439031):
        child=root/str(seed)/"candidate.jsonl"
        old=base/str(seed)
        speed=grade(old/"candidate.jsonl",child,pace=True)
        combined=grade(old/"reference.jsonl",child,pace=True,combined=True)
        if any(r["seed"]!=seed or r["seconds"]!=160 for r in (speed,combined)):
            raise ValueError("Invalid physical window")
        trials.append(dict(seed=seed,speed=speed,combined=combined))
    passed=all(all(r["speed"]["clean"]+r["combined"]["clean"]) and
               min(r["combined"]["gains"][s]for s in (120,160))>=-10 for r in trials)
    passed=passed and any(t["combined"]["gains"][120]>0 and t["combined"]["gainM"]>=60 and
                          (t["combined"]["first"] or {}).get("passChoice") for t in trials)
    passed=passed and any(t["speed"]["first"] and t["speed"]["uses"] for t in trials)
    return dict(trials=trials,passed=passed)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","base"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    result=evaluate(a.root,a.base)
    (a.root/"comparison.json").write_text(json.dumps(result,indent=2))
    print(result["passed"])
