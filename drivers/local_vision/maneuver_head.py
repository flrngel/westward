"""A locally fitted residual choice head for the native D1 answer slot."""

import copy
import json

import mlx.core as mx
import numpy as np
from mlx_vlm.models.d1_lfm3_vl.d1 import SystemOne
from mlx_vlm.models.d1_lfm3_vl.prompt import Choice

from .drive import MODEL, REVISION
from .supported_motion import FILE as SUPPORTED_FILE, SupportedMotion
from .sequence_preference import FILE as SEQUENCE_FILE, SequencePreference, eligible as sequence_applicable
from .motion_horizons import FILE as HORIZON_FILE, MotionHorizons, eligible as horizon_applicable
from .preview_choice import FILE as PREVIEW_CHOICE_FILE, PreviewChoice
from .following_choice import FILE as FOLLOW_FILE, FollowingChoice
from .lane_decisions import FILE as LANE_FILE, SHIFTS, LaneDecisions
from .action_values import FILE as ACTION_FILE, LongitudinalChoices, eligible as action_eligible
from .short_preference import (
    FILE as SHORT_FILE,
    ShortPreference,
    applies as short_applies,
)
from .recovery_choice import FILE as RECOVERY_FILE, RecoveryChoice
from .maneuver_features import (
    LANE_SCHEMA,
    LEGACY_SCHEMA,
    RESTART,
    SCHEMA,
    WEIGHTS,
    activations,
    legacy_representation,
    lane_representation as v5_representation,
    representation as lane_representation,
    restart_representation,
)

# Existing training recipes continue to produce V1 checkpoints.
representation = legacy_representation


def save_head(path, heads, restart=None, *, lane=False):
    arrays = {}
    for i, (centers, weights) in enumerate(heads.values()):
        arrays[f"centers.{i}"] = mx.array(centers, dtype=mx.float32)
        arrays[f"weights.{i}"] = mx.array(weights, dtype=mx.float32)
    if restart is not None:
        arrays["restart.centers"] = mx.array(restart[0], dtype=mx.float32)
        arrays["restart.weights"] = mx.array(restart[1], dtype=mx.float32)
    mx.save_safetensors(
        str(path / WEIGHTS),
        arrays,
        metadata={
            "schema": SCHEMA if lane else LEGACY_SCHEMA,
            "model": MODEL,
            "revision": REVISION,
            "choices": json.dumps(list(heads)),
        },
    )


class ManeuverAdapter:
    """Identical reload and readout for cached local training features and live MLX calls."""

    def __init__(self, path):
        tensors, meta = mx.load(str(path / WEIGHTS), return_metadata=True)
        if meta["schema"] not in (LEGACY_SCHEMA, LANE_SCHEMA, SCHEMA) or (
            meta["model"],
            meta["revision"],
        ) != (MODEL, REVISION):
            raise ValueError("Incompatible maneuver head or base revision")
        self.encode = {
            SCHEMA: lane_representation,
            LANE_SCHEMA: v5_representation,
            LEGACY_SCHEMA: legacy_representation,
        }[meta["schema"]]
        self.lanes = LaneDecisions(path, path / WEIGHTS) if (path / LANE_FILE).is_file() else None
        self.recovery = RecoveryChoice(path,path / WEIGHTS) if (path / RECOVERY_FILE).is_file() else None
        self.short = ShortPreference(path) if (path / SHORT_FILE).is_file() else None
        self.action_values = LongitudinalChoices(path) if (path / ACTION_FILE).is_file() else None
        if self.short and self.action_values:
            raise ValueError("The two residual heads require separate reference checkpoints")
        self.supported = SupportedMotion(path) if (path / SUPPORTED_FILE).is_file() else None
        self.sequence = SequencePreference(path) if (path / SEQUENCE_FILE).is_file() else None
        self.horizons = MotionHorizons(path) if (path / HORIZON_FILE).is_file() else None
        self.following = FollowingChoice(path) if (path / FOLLOW_FILE).is_file() else None
        self.preview = PreviewChoice(path) if (path / PREVIEW_CHOICE_FILE).is_file() else None
        self.heads = {}
        self.restart = None
        if "restart.centers" in tensors:
            centers, weights = (
                np.array(tensors["restart." + key]) for key in ("centers", "weights")
            )
            if (
                centers.ndim != 2
                or weights.shape != (len(centers), len(RESTART))
                or not np.isfinite(centers).all()
                or not np.isfinite(weights).all()
            ):
                raise ValueError("Invalid restart classifier")
            self.restart = centers, weights
        for i, names in enumerate(json.loads(meta["choices"])):
            centers = np.array(tensors[f"centers.{i}"])
            weights = np.array(tensors[f"weights.{i}"])
            if (
                centers.ndim != 2
                or weights.shape != (len(centers), len(names))
                or not np.isfinite(centers).all()
                or not np.isfinite(weights).all()
            ):
                raise ValueError("Invalid maneuver classifier")
            self.heads[tuple(names)] = centers, weights

    def uses(self, names):
        return (
            (self.supported is not None and sequence_applicable(names))
            or (self.sequence is not None and sequence_applicable(names))
            or (self.horizons is not None and horizon_applicable(names))
            or (self.preview is not None and "track_lane" in names)
            or (self.following is not None and "follow" in names and "proceed" in names)
            or (self.recovery is not None and set(names)=={"yield","abort_change"})
            or (self.lanes is not None and any(n in SHIFTS for n in names))
            or names in self.heads
            or (self.short is not None and short_applies(names))
            or (self.action_values is not None and action_eligible(names))
        )

    def predict(self, names, hidden, state, prior):
        prob = self.reference(names, hidden, state, prior)
        if self.lanes is not None and any(n in SHIFTS for n in names):
            prob = self.lanes.predict(names, hidden, state, prob)
        elif self.action_values is not None:
            prob = self.action_values.predict(names, hidden, state, prob)
        elif self.short:
            prob = self.short.predict(names, hidden, state, prob)
        if self.following:
            prob = self.following.predict(names, hidden, state, prob)
        if self.preview:
            prob = self.preview.predict(names, hidden, state, prob)
        if self.horizons:
            prob = self.horizons.predict(names, hidden, state, prob)
        if self.sequence:
            prob = self.sequence.predict(names, hidden, state, prob)
        if self.supported:
            prob = self.supported.predict(names, hidden, state, prob)
        return self.recovery.predict(names, hidden, state, prob) if self.recovery else prob

    def reference(self, names, hidden, state, prior):
        if names not in self.heads:
            return prior
        centers, weights = self.heads[names]
        encode = self.encode
        if (
            self.restart is not None
            and names == RESTART
            and state["road"]["occludedSides"]
            and state["road"]["forwardStripSurface"]
            and abs(state["vehicle"]["speedMph"]) < 1.5
        ):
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

    def _request(self, state, qs, media, size):
        # Keep the extra input local to this request, even for batched inference.
        request = copy.copy(self)
        request.driving_state = state
        return SystemOne._request(request, state, qs, media, size)

    def _read(self, group, ends, hidden, positions):
        probabilities = super()._read(group, ends, hidden, positions)
        for i, (question, slots) in enumerate(zip(group, ends, strict=True)):
            if not isinstance(question, Choice) or question.multiple:
                continue
            names = tuple(question.criteria)
            if self.adapter.uses(names):
                (slot,) = slots
                result = self.adapter.predict(
                    names, np.array(hidden[slot]), self.driving_state, probabilities[i]
                )
                # An outcome head can retain D1's original list-valued probabilities.
                probabilities[i] = np.asarray(result).tolist()
        return probabilities


def attach(model, path):
    object.__setattr__(model, "_engine", ManeuverEngine(model, path))
    return model
