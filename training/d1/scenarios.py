"""Index consecutive sensor observations as situations with before/after camera context."""

from collections import Counter


KINDS = (
    "perceived_red_wait", "perceived_green_release", "sustained_stop", "restart_after_stop",
    "closing_lead", "visible_crosswalk", "vulnerable_road_user_conflict",
    "lateral_path_available", "lateral_path_selected", "reverse_available", "reverse_selected",
    "occluded_junction", "forced_hold",
)
LATERAL = {"change_left", "change_right", "abort_change"}


class ScenarioIndex:
    """One row per encounter. A one-second dropout does not create a second encounter."""

    def __init__(self, write, start, end):
        self.write = write
        self.start = start
        self.end = end
        self.open = {}
        self.counts = Counter(dict.fromkeys(KINDS, 0))
        self.stopped_at = None
        self.awaiting_restart = False
        self.aspect = None
        self.last_signal = None

    def observe(self, state, step, frame, end):
        road = state["road"]
        gap = state["temporal"]["timeToContactS"]
        speed = abs(state["vehicle"]["speedMph"])
        paths = state["feasiblePaths"]
        choice = step["maneuver"]
        line = road["stopLineAheadM"]
        seen = road["observedAspect"]
        tags = set()
        if speed < 1:
            if self.stopped_at is None:
                self.stopped_at = frame
            if end - self.stopped_at >= 60:
                tags.add("sustained_stop")
                self.awaiting_restart = True
        else:
            self.stopped_at = None
            if self.awaiting_restart and speed >= 3:
                tags.add("restart_after_stop")
                self.awaiting_restart = False
        if speed < 1 and line is not None and -2 <= line <= 45 and road["signalForOurApproach"] == "red":
            tags.add("perceived_red_wait")
        if seen in ("red", "amber", "green") and line is not None and -2 <= line <= 45:
            if (seen == "green" and self.aspect in ("red", "amber")
                    and frame - self.last_signal[0] <= 120 and abs(line - self.last_signal[1]) <= 8):
                tags.add("perceived_green_release")
            self.aspect, self.last_signal = seen, (frame, line)
        if gap is not None and 0 < gap <= 3:
            tags.add("closing_lead")
        if road["visibleCrosswalk"]:
            tags.add("visible_crosswalk")
        if any(a["kind"] in ("pedestrian", "bicycle") and a["conflictsWith"]
               for a in state["nearbyRoadUsers"]):
            tags.add("vulnerable_road_user_conflict")
        if LATERAL.intersection(paths):
            tags.add("lateral_path_available")
        if choice in LATERAL:
            tags.add("lateral_path_selected")
        if "back_off" in paths:
            tags.add("reverse_available")
        if choice == "back_off":
            tags.add("reverse_selected")
        if road["occludedSides"]:
            tags.add("occluded_junction")
        if step["authority"] == "guard":
            tags.add("forced_hold")

        for name in tuple(self.open):
            if frame - self.open[name]["endFrame"] > 60:
                self.close(name)
        for name in sorted(tags):
            if name not in self.open:
                self.open[name] = dict(
                    kind=name, startFrame=frame, firstSequence=step["sequence"], taggedExposures=0,
                )
            window = self.open[name]
            window.update(endFrame=end, lastSequence=step["sequence"])
            window["taggedExposures"] += 1

    def close(self, name):
        window = self.open.pop(name)
        window["contextStartFrame"] = max(self.start, window["startFrame"] - 300)
        window["contextEndFrame"] = min(self.end, window["endFrame"] + 300)
        window["completeContext"] = (
            window["startFrame"] - window["contextStartFrame"] == 300
            and window["contextEndFrame"] - window["endFrame"] == 300
        )
        self.counts[name] += 1
        self.write(window)

    def finish(self):
        for name in tuple(self.open):
            self.close(name)
