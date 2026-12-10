"""Count the actual rejection sites in a sampled live planner call, without changing its result."""

from collections import Counter
import inspect
import sys

from drivers.local_vision import learned_preview


class Rejections:
    def __init__(self):
        self.count = Counter()
        self.locations = {}
        for fn in (learned_preview._checked, learned_preview.checked):
            lines, start = inspect.getsourcelines(fn)
            for i, line in enumerate(lines):
                self.locations[start + i] = line.strip()

    def measure(self, model, s, sc, ob, grid, changing):
        reasons = []

        def done(f, event, arg):
            if (
                event == "return"
                and arg is None
                and f.f_code.co_filename == learned_preview.__file__
                and f.f_code.co_name in ("sweep", "_checked")
            ):
                reasons.append((f.f_code.co_name, f.f_lineno))

        old = sys.getprofile()
        sys.setprofile(done)
        try:
            p = learned_preview.checked(model, s, sc, ob, grid, changing)
        finally:
            sys.setprofile(old)
        if p:
            self.count["reapplied feasible"] += 1
            return True
        reason = "/".join(f"{a}@{b}" for a, b in reasons)
        self.count[reason] += 1
        sig = sc["signal"]
        vi = ob["vision"]
        v = ob["vehicle"]["wheelSpeedMps"]
        nav = ob["routeEstimate"]
        for k, b in {
            "near rest": v <= 0.25,
            "fast": v >= 17,
            "changing or close flank": changing,
            "binding stop": sc["stopPositionM"] is not None,
            "painted crossing": bool(sc["crosswalk"]),
            "side occlusion": bool(sc["occludedSides"]),
            "corner object": bool(ob["surround"]["cornerHazard"]),
            "taper": sc.get("laneEndAheadM") is not None,
            "red or amber": sig["aspect"] in ("red", "amber"),
            "rear brake faces": bool(vi.get("rearBrakeFaces")),
            "rear panel": bool(vi.get("trackedRearPanel")),
            "onboard cross-track": nav["crossTrackM"] > 2.8,
            "near bar": sig.get("mappedLineM") is not None
            and sig["mappedLineM"] < max(20, 3.4 * v + 5),
        }.items():
            if b:
                self.count["observed " + k] += 1
        return False
