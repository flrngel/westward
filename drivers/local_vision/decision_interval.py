"""Renew a maneuver on meaningful scene changes, checking fresh feasible paths on every exposure."""


class DecisionInterval:
    def __init__(self):
        self.active = {}
        self.extension = None

    def event(self, now, state, hazards, gap, ttc):
        prior = self.active
        paths, road = state["feasiblePaths"], state["road"]
        sole = list(paths) == ["yield"]
        stopped = abs(state["vehicle"]["speedMph"]) < 1
        context = {
            "signal": road["signalForOurApproach"],
            "crossing": road["visibleCrosswalk"],
            "clearing": road["clearingIntersection"],
            "amber": road["continueOnAmber"],
            "constraint": road["constraint"],
            "street": state["navigation"]["street"],
            "turn": (state["navigation"]["nextTurn"] or {}).get("direction"),
            "occluded": list(road["occludedSides"]),
            "hazards": sorted(hazards),
            "close": gap is not None and gap < 4,
            "imminent": ttc is not None and 0 < ttc <= 2,
            "paths": list(paths),
            "openLane": bool(road.get("forwardCorridor")),
        }
        bands = road.get("forwardStripSurface")
        if bands:
            support = bands[0]["evidenceWeight"]
            prior_support = prior.get("context", {}).get("nearSurface")
            context["nearSurface"] = (
                "weak" if support < 0.20 else "observed" if support > 0.55 else prior_support or "partial"
            )
        if not prior:
            reason = "initial observation"
        elif sole != prior["forced"]:
            reason = "safety hold" if sole else "alternatives available"
        elif now < prior["start"]:
            reason = "clock reset"
        else:
            reason = next((k + " changed" for k in context if context[k] != prior["context"].get(k)), None)
            if not reason and not sole:
                offered = paths[prior["choice"]]["targetMph"]
                # Refresh target speed and steering at every control tick regardless of model cadence.
                if (
                    stopped
                    and prior["choice"] in ("yield", "creep")
                    and gap is not None
                    and prior["gap"] is not None
                    and gap - prior["gap"] >= 2
                ):
                    reason = "lead gap opened"
                elif abs(offered - prior["target"]) >= 5:
                    reason = "target speed changed"
                elif prior["choice"] in (
                    "change_left",
                    "change_right",
                    "abort_change",
                    "back_off",
                    "clear_rear",
                ):
                    reason = "recheck transient maneuver"
                elif now - prior["start"] >= (3.0 if stopped and prior["stopped"] else 0.8) - 1e-6:
                    reason = "intent timeout"
        if (
            self.extension
            and prior
            and prior["choice"] == "proceed"
            and not sole
            and reason in (None, "target speed changed", "intent timeout")
            and (reason or prior.get("deferred"))
        ):
            from .through_interval import eligible

            if now - prior["start"] < self.extension[2] / 5 - 1e-6 and eligible(
                self.extension, state, context, gap, ttc
            ):
                prior["deferred"] = True
                reason = None
            elif not reason:
                reason = "recheck extended intent"
        if self.extension and len(self.extension) >= 4 and prior and not sole:
            from .through_interval import same_stop

            if reason == "constraint changed" and same_stop(
                prior, state, context, now - prior["start"], self.extension[3], gap, ttc
            ):
                reason = None
        if (
            self.extension
            and len(self.extension) >= 8
            and prior
            and not sole
            and (
                reason in ("paths changed", "target speed changed", "intent timeout")
                or (not reason and prior.get("heldThrough"))
            )
        ):
            from .through_interval import same_through

            if same_through(prior, state, context, now - prior["start"], self.extension[4:8], gap, ttc):
                prior["heldThrough"] = True
                reason = None
            elif not reason and not prior.get("deferred"):
                reason = "recheck through path"
        if (
            self.extension
            and len(self.extension) >= 11
            and prior
            and not sole
            and reason == "constraint changed"
        ):
            from .through_interval import queue_stop

            if queue_stop(
                prior,
                state,
                context,
                now - prior["start"],
                self.extension[8:11],
                gap,
                ttc,
                self.extension[14:],
            ):
                reason = None
        if (
            self.extension
            and len(self.extension) >= 14
            and prior
            and not sole
            and reason
            in (
                "hazards changed",
                "imminent changed",
                "paths changed",
                "target speed changed",
                "intent timeout",
                "recheck through path",
                "recheck extended intent",
            )
        ):
            from .through_interval import released_through

            if released_through(
                prior, state, context, now - prior["start"], self.extension[11:14], gap, ttc
            ):
                # Keep the original D1 clock and command. Refresh the scene
                # so that even a recurrence of the same hazard triggers D1.
                prior["context"] = context
                reason = None
        return sole, context, reason

    def commit(self, now, choice, reason, context, forced, state):
        if reason:
            self.active = {
                "sequence": self.active.get("sequence", 0) + 1,
                "start": now,
                "choice": choice,
                "reason": reason,
                "forced": forced,
                "context": context,
                "target": state["feasiblePaths"][choice]["targetMph"],
                "gap": state["temporal"]["frontGapM"],
                "stopped": abs(state["vehicle"]["speedMph"]) < 1,
            }
            if self.extension and len(self.extension) >= 4 and choice == "approach_stop":
                self.active["stopLine"] = state["road"]["plannedStopLineAheadM"]
        active = self.active
        return {
            "sequence": active["sequence"],
            "startedAtS": round(active["start"], 4),
            "observedAtS": round(now, 4),
            "elapsedS": round(now - active["start"], 3),
            "trigger": active["reason"],
            "newInterval": bool(reason),
            "modelCalled": bool(reason and not forced),
            "authority": "guard" if forced else "model",
            "maneuver": choice,
        }
