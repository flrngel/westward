"""A locally fitted residual choice head for the native D1 answer slot."""

import copy
import json

import mlx.core as mx
import numpy as np
from mlx_vlm.models.d1_lfm3_vl.d1 import SystemOne
from mlx_vlm.models.d1_lfm3_vl.prompt import Choice

from .drive import MODEL, REVISION
from .maneuver_features import (
    JUNCTION_SCHEMA, LANE_SCHEMA, LEGACY_SCHEMA, RESTART, SCHEMA, WEIGHTS, junction_representation, activations, legacy_representation,
    lane_representation as v5_representation, representation as lane_representation, restart_representation,
)

# Existing training recipes continue to produce V1 checkpoints.
representation = legacy_representation


def save_head(path, heads, restart=None, *, lane=False, junctions=False):
    arrays = {}
    for i, (centers, weights) in enumerate(heads.values()):
        arrays[f"centers.{i}"] = mx.array(centers, dtype=mx.float32)
        arrays[f"weights.{i}"] = mx.array(weights, dtype=mx.float32)
    if restart is not None:
        arrays["restart.centers"] = mx.array(restart[0], dtype=mx.float32)
        arrays["restart.weights"] = mx.array(restart[1], dtype=mx.float32)
    mx.save_safetensors(str(path / WEIGHTS), arrays, metadata={
        "schema": JUNCTION_SCHEMA if junctions else SCHEMA if lane else LEGACY_SCHEMA, "model": MODEL, "revision": REVISION, "choices": json.dumps(list(heads))
    })


class ManeuverAdapter:
    """Identical reload and readout for cached local training features and live MLX calls."""

    def __init__(self, path):
        tensors, meta = mx.load(str(path / WEIGHTS), return_metadata=True)
        if meta["schema"] not in (LEGACY_SCHEMA, LANE_SCHEMA, SCHEMA, JUNCTION_SCHEMA) or (meta["model"], meta["revision"]) != (MODEL, REVISION):
            raise ValueError("Incompatible maneuver head or base revision")
        self.encode = {JUNCTION_SCHEMA: junction_representation, SCHEMA: lane_representation, LANE_SCHEMA: v5_representation,
                       LEGACY_SCHEMA: legacy_representation}[meta["schema"]]
        from .pass_preference import FILE,NEW_FILE,load
        self.pass_preference=load(path/FILE,path/WEIGHTS)
        from .passing_cost import FILE as COST,REGION_FILE,load as cost_model,load_regions
        self.return_cost=cost_model(path/COST,path/WEIGHTS)
        if (path/REGION_FILE).exists():
            if self.return_cost is not None:raise ValueError("Duplicate pass-return models")
            self.return_cost=load_regions(path/REGION_FILE,path/WEIGHTS)
        self.pass_geometry={}
        self.new_lane_opportunities=(path/NEW_FILE).is_file()
        if self.new_lane_opportunities:
            if self.pass_preference is not None:raise ValueError("Two different pass readouts on one policy")
            self.pass_preference=load(path/NEW_FILE,path/WEIGHTS,early=True)
        from . import pass_margin, checked_roll
        self.checked_roll = checked_roll.load(path)
        self.pass_margin = pass_margin.load(path/pass_margin.FILE, path/WEIGHTS)
        if sum(m is not None for m in (self.pass_margin,self.return_cost,self.pass_preference)) > 1:
            raise ValueError("Multiple pass models")
        self.heads = {}
        self.restart = None
        if "restart.centers" in tensors:
            centers, weights = (np.array(tensors["restart." + key]) for key in ("centers", "weights"))
            if (centers.ndim != 2 or weights.shape != (len(centers), len(RESTART))
                    or not np.isfinite(centers).all() or not np.isfinite(weights).all()):
                raise ValueError("Invalid restart classifier")
            self.restart = centers, weights
        for i, names in enumerate(json.loads(meta["choices"])):
            centers = np.array(tensors[f"centers.{i}"])
            weights = np.array(tensors[f"weights.{i}"])
            if (centers.ndim != 2 or weights.shape != (len(centers), len(names))
                    or not np.isfinite(centers).all() or not np.isfinite(weights).all()):
                raise ValueError("Invalid maneuver classifier")
            self.heads[tuple(names)] = centers, weights

    def predict(self, names, hidden, state, prior, *, geometry=None):
        p=self.base_probabilities(names,hidden,state,prior)
        if self.checked_roll is not None and "slow_for_traffic" in names:
            from .checked_roll import adjust
            p = adjust(names, state, p, self.checked_roll)
        if self.pass_margin is not None:
            from .pass_margin import predict
            return predict(names,hidden,state,p,self.pass_geometry if geometry is None else geometry,self.pass_margin)
        if self.return_cost is not None:
            from .passing_cost import predict
            return predict(names,state,p,self.pass_geometry if geometry is None else geometry,self.return_cost)
        if self.pass_preference is None:return p
        from .pass_preference import predict
        return predict(names,hidden,state,p,self.pass_preference)

    def base_probabilities(self, names, hidden, state, prior):
        if names not in self.heads:
            return prior
        centers, weights = self.heads[names]
        encode = self.encode
        if (self.restart is not None and names == RESTART
                and state["road"]["occludedSides"] and state["road"]["forwardStripSurface"]
                and abs(state["vehicle"]["speedMph"]) < 1.5):
            centers, weights = self.restart
            encode = restart_representation
        residual = activations(encode(hidden, state), centers) @ weights
        scores = np.asarray(prior) * np.exp(residual - residual.max())
        return scores / scores.sum()


class ManeuverEngine(SystemOne):
    def __init__(self, model, path):
        base = model.engine
        super().__init__(model, base.processor, base.calibration)
        self.adapter = ManeuverAdapter(path)
        from .compact_motion import load

        from . import departure
        self.departure = departure.load(path/departure.FILE, path/WEIGHTS)
        self.compact_motion = load(path)
        if self.compact_motion is not None and self.adapter.checked_roll is not None:
            raise ValueError("Rolling approach calibration requires full D1 prompts")

    def _request(self, state, qs, media, size):
        # Keep the extra input local to this request, even for batched inference.
        self.adapter.brief_receipt = None
        request = copy.copy(self)
        request.driving_state = state
        request.pass_geometry = self.adapter.pass_geometry.copy()
        request.short_read = False
        if (
            self.compact_motion is not None
            and len(qs) == 1
            and isinstance(qs[0], Choice)
            and not qs[0].multiple
        ):
            from .compact_d1 import prompt
            from .compact_motion import supported

            if (
                isinstance(state, dict)
                and "feasiblePaths" in state
                and tuple(qs[0].criteria) == tuple(state["feasiblePaths"])
                and supported(state, self.compact_motion["threshold"])
            ):
                request.short_read = True
                from .road_brief import brief
                text = brief(state) if self.compact_motion.get("brief") else prompt(state)
                answer, tokens = SystemOne._request(request, text, qs, media, size)
                if self.compact_motion.get("brief"):
                    self.adapter.brief_receipt = {
                        "text": text, "tokens": int(tokens), "fullRetry": bool(request.ambiguous)
                    }
                if not request.ambiguous:
                    return answer, tokens
                # A second full-context D1 answer decides unresolved requests.
                request.short_read = False
                answer, more = SystemOne._request(request, state, qs, media, size)
                return answer, tokens + more
        return SystemOne._request(request, state, qs, media, size)

    def _read(self, group, ends, hidden, positions):
        probabilities = super()._read(group, ends, hidden, positions)
        for i, (question, slots) in enumerate(zip(group, ends, strict=True)):
            if not isinstance(question, Choice) or question.multiple:
                continue
            names = tuple(question.criteria)
            if self.short_read:
                from .compact_motion import read

                (slot,) = slots
                result, self.ambiguous = read(
                    np.array(hidden[slot]), self.driving_state, probabilities[i], self.compact_motion
                )
                probabilities[i] = result.tolist()
                continue
            # A native choice menu can be new to the original residual yet covered by
            # a later learned pass model. Its frozen System One logits are still a valid prior.
            active_cost = (self.adapter.return_cost is not None or self.adapter.pass_margin is not None) and any(n in self.pass_geometry for n in names)
            active_pass = self.adapter.pass_preference is not None and any(n in ("change_left","change_right") for n in names)
            rolling = self.adapter.checked_roll is not None and "slow_for_traffic" in names
            if names in self.adapter.heads or active_cost or active_pass or rolling:
                (slot,) = slots
                result = self.adapter.predict(names, np.array(hidden[slot]), self.driving_state, probabilities[i], geometry=self.pass_geometry)
                probabilities[i] = np.asarray(result).tolist()
        if self.departure is not None:
            from .departure import adjust
            for i, question in enumerate(group):
                if isinstance(question, Choice) and not question.multiple and "creep" in question.criteria:
                    names = tuple(question.criteria)
                    p = adjust(names, self.driving_state, probabilities[i], self.departure)
                    probabilities[i] = np.asarray(p).tolist()
        return probabilities


def attach(model, path):
    object.__setattr__(model, "_engine", ManeuverEngine(model, path))
    return model
