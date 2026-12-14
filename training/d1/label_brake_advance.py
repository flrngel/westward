import os, json, math, collections
from pathlib import Path
import sys

o = Path(sys.argv[1])


def label(j, a, b):
    def sound(z):
        return (
            z["frames"] == 12 * (j.get("holdTicks", 6) + 16)
            and z["endSpeed"] < 0.09
            and not any(
                z[k] for k in ("disabled", "collisions", "contacts", "red", "off")
            )
        )

    if not sound(a):
        return None
    if not sound(b):
        # Incomplete deceleration is an untested continuation, not an unsafe label.
        return (
            ("yield", "unsafe continuation")
            if any(b[k] for k in ("disabled", "collisions", "contacts", "red", "off"))
            else None
        )
    advance = b["progress"] - a["progress"]
    if (
        (b["minimum"] < 0.50 and b["minimum"] < a["minimum"] - 0.32)
        or b["minPerson"] < 1.35
        and b["minPerson"] < a["minPerson"] - 0.42
    ):
        return "yield", "margin depleted"
    if (
        advance >= 0.9
        and b["earlyProgress"] >= 0.55
        and b["minimum"] > 0.95
        and b["minPerson"] > 2.2
        and b["drift"] <= max(0.84, a["drift"] + 0.18)
        and b["peak"] <= max(7.4, j["speed"] + 3.65)
    ):
        return j["action"], "advanced and stopped"


def run():
    out = {}
    allr = []
    for seed in (8421, 17389, 29443):
        ct = collections.Counter()
        for f in sorted((o / "physical").glob(str(seed) + "-*.json")):
            r = json.load(open(f))
            j = r["job"]
            v = label(j, r["keep"], r["shift"])
            if v:
                name, reason = v
                ct[(j["action"], name == j["action"], j["refChoice"] == name)] += 1
                allr.append(
                    dict(
                        seed=seed,
                        section=j["section"],
                        frame=j["frame"],
                        modelViewSHA256=r["modelViewSHA256"],
                        label=name,
                        reason=reason,
                        meters=r["shift"]["progress"] - r["keep"]["progress"],
                        minimumM=r["shift"]["minimum"],
                        pedestrianM=r["shift"]["minPerson"],
                        station=j["station"],
                    )
                )
        out[seed] = dict(n=sum(ct.values()), counts=[[*a, b] for a, b in ct.items()])
        print(seed, out[seed]["n"], ct)
    (o / "paired-labels.json").write_text(json.dumps(allr, separators=(",", ":")))
    (o / "label-audit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
