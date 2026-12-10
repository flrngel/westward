"""Claim one local capture shard and reuse only a complete, source-matched set of supervised images."""

import contextlib, fcntl, hashlib, json
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def recipe():
    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    files = [
        root / "training/d1" / s
        for s in (
            "collect_recorded_maneuvers.py",
            "commitment_preferences.py",
            "control_preferences.py",
            "demonstrated_lanes.py",
            "motion_preferences.py",
            "observed_bends.py",
            "pacing_windows.py",
            "preview_duration.py",
        )
    ]
    files += (
        list((root / "drivers/local_vision").glob("*.py"))
        + list((root / "src").glob("*.js"))
        + list((root / "scripts/nike-commute").glob("*.js"))
    )
    for p in sorted(files):
        h.update(str(p.relative_to(root)).encode() + b"\0" + bytes.fromhex(digest(p)))
    return h.hexdigest()


def records(root, c):
    header = hashlib.sha256()
    for name in ("duration", "intent", "lanes", "motion"):
        file = c / (name + ".jsonl")
        header.update(bytes.fromhex(digest(file)))
        if name != "duration":
            continue
        for line in file.open():
            i = json.loads(line)["input"]
            im = Path(i["image"])
            if im.parent != Path(c.name):
                raise ValueError("Unexpected capture image path")
            header.update(bytes.fromhex(digest(root / im)))
    return header.hexdigest()


@contextlib.contextmanager
def claim(a):
    if not a.pacing_events:
        yield False
        return
    c = a.corpus / f"camera-{a.seed}"
    c.mkdir(parents=True, exist_ok=True)
    src = a.corpus / f"{a.seed}-source.jsonl"
    with (c / ".pacing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        stamp = c / "pacing-receipt.json"
        summary = c / "summary.json"
        ident = dict(
            seed=a.seed,
            seconds=a.seconds,
            source=digest(src),
            recipe=recipe(),
            envelope=a.envelope,
            controls=a.control_targets,
            duration=a.duration_targets,
            focused=a.focused,
            events=a.event_windows,
        )
        if stamp.is_file() and summary.is_file():
            q = json.loads(stamp.read_text())
            if (
                q["request"] == ident
                and q["summary"] == digest(summary)
                and q["records"] == records(a.corpus, c)
            ):
                print("Reused verified camera duration shard", a.seed, flush=True)
                yield True
                return
        yield False
        s = json.loads(summary.read_text())
        if not (
            s["sourceTapeSHA256"] == ident["source"]
            and s["stats"]["ticks"] == 5 * a.seconds
            and s["measuredDurationPreferences"]
            and s["teacherOnly"]
            and s["goalSeedExcluded"]
        ):
            raise ValueError("Incomplete independent pacing capture")
        tmp = stamp.with_suffix(".partial")
        tmp.write_text(
            json.dumps(
                dict(
                    request=ident, summary=digest(summary), records=records(a.corpus, c)
                )
            )
        )
        tmp.replace(stamp)
