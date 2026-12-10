"""Supervise intermediate D1 trajectories using independently replayed student and tutor continuations."""

import argparse, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from control_preferences import force
from student_responses import clean, gain
from drivers.local_vision.learned_preview import FILE
from teacher_queue_returns import sha


def incident(arm):
    return bool(
        arm["preUnsafe"]
        or any(
            (arm.get("onward") or {}).get(k)
            for k in ("red", "collisions", "contacts", "off", "disabled")
        )
    )


def build(source, checkpoint, out):
    jobs = json.loads((source / "jobs.json").read_text())
    report = {}
    for seed in (8421, 17389, 29443):
        dest = out / str(seed)
        dest.mkdir(exist_ok=True, parents=True)
        stats = Counter()
        with (dest / "choices.jsonl").open("w") as w:
            last = set()
            for j in jobs:
                if j["seed"] != seed:
                    continue
                sec, f = j["section"], j["frame"]
                key = f"{seed}-{sec}-{f}"
                loc = (sec, f)
                if loc in last:
                    raise ValueError("Duplicate exposure")
                last.add(loc)
                p = source / "physical" / (key + ".json")
                if not p.is_file():
                    if (
                        seed == 8421
                        and sec == 0
                        and f >= 23760
                        and "Actor geometry mismatch at 23760"
                        in (source / f"{seed}.log").read_text()
                    ):
                        stats["excluded divergent section"] += 1
                        continue
                    raise ValueError(f"Missing fork {key}")
                r = json.loads(p.read_text())
                media = source / "media" / f"{seed}-{sec}"
                i = json.loads((media / f"{f}.json").read_text())
                paths = json.loads((media / f"{f}-paths.json").read_text())
                if (
                    j != r["job"]
                    or r["exposureSHA256"] != j["exposureSHA256"]
                    or i["pixels"] != r["modelViewSHA256"]
                    or set(paths) != set(i["menu"])
                    or set(paths) != {*i["state"]["feasiblePaths"]}
                    or "paceRange" not in i["state"]["feasiblePaths"]["track_lane"]
                ):
                    raise ValueError("Inconsistent menu, exposure or profile")
                teacher = r["arms"]["teacher"]
                student = r["arms"]["student"]
                chosen = None
                dt = dm = None
                if clean(teacher) and clean(student):
                    dt, dm = gain(student, teacher)
                    if dt >= 0.6 and dm >= 3:
                        chosen = "teacher progress"
                    elif dt <= -0.6 and dm <= -3:
                        chosen = "student progress"
                    elif (
                        np.mean(
                            np.linalg.norm(
                                np.array(teacher["arc"])[:, :2]
                                - np.array(student["arc"])[:, :2],
                                axis=1,
                            )
                        )
                        < 0.45
                    ):
                        chosen = "agreement"
                elif clean(teacher) and incident(student):
                    chosen = "teacher recovery"
                elif clean(student) and incident(teacher):
                    chosen = "student recovery"
                if not chosen:
                    stats["ambiguous or unverified"] += 1
                    continue
                target = student if chosen.startswith("student") else teacher
                if len(target["arc"]) != 15 or not target["first"]:
                    raise ValueError("Missing matched command or motion")
                stats[chosen] += 1
                ground = np.array(target["arc"])
                v = i["state"]["vehicle"]["wheelSpeedMps"]
                ts = np.arange(1, 16) * 0.2
                measured = {}
                for name, z in paths.items():
                    pr = np.array([[0, 0, 0], *z["timed"]])
                    track = np.stack(
                        [np.interp(ts, pr[:, 0], pr[:, k]) for k in (1, 2)], axis=1
                    )
                    err = np.linalg.norm(track - ground[:, :2], axis=1)
                    measured[name] = dict(
                        ade3=err.mean(),
                        ade1=err[:5].mean(),
                        end=err[-1],
                        forwardM=track[-1, 1],
                        force=abs(force(z["command"], v) - force(target["first"], v)),
                        steer=abs(z["command"]["steer"] - target["first"]["steer"]),
                    )
                pic = source / "media" / i["image"]
                with Image.open(pic) as img:
                    if (
                        hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()
                        != i["pixels"]
                    ):
                        raise ValueError("Wrong native photograph")
                link = dest / (key + ".png")
                if not link.exists():
                    link.symlink_to(pic.resolve())
                i["image"] = str(link.relative_to(out))
                stats["model exposures"] += 1
                print(
                    json.dumps(
                        dict(
                            input=i,
                            measured=measured,
                            teacherProgressM=ground[-1, 1],
                            counterfactualMenu=True,
                            chosen=chosen,
                            tutorNetSeconds=dt,
                            tutorNetMeters=dm,
                            physicalReceipt=sha(p),
                        )
                    ),
                    file=w,
                )
        rep = dict(
            stats=stats,
            source=sha(source / "jobs.json"),
            model=sha(checkpoint / FILE),
            registered=len(last),
        )
        (dest / "complete.json").write_text(json.dumps(rep, indent=2))
        report[seed] = rep
    print(json.dumps(report))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "checkpoint", "out"):
        a.add_argument(k, type=Path)
    build(**vars(a.parse_args()))
