"""A locally fitted residual choice head for the native D1 answer slot."""

import copy
import json
import math

import mlx.core as mx
import numpy as np
from mlx_vlm.models.d1_lfm3_vl.d1 import SystemOne
from mlx_vlm.models.d1_lfm3_vl.prompt import Choice

from .drive import MODEL, REVISION

WEIGHTS = "maneuver-head.safetensors"
SCHEMA = "westward.d1-maneuver-head.v1"


def representation(hidden, state):
    """Combine the image-conditioned D1 representation with continuous onboard measurements."""
    proximity = [0.0, 0.0]
    for actor in state["nearbyRoadUsers"]:
        kind = actor["kind"]
        if kind == "surface":
            continue
        vulnerable = kind in ("pedestrian", "bicycle", "rider (bicycle or motorcycle)")
        x, z = actor["rightForwardM"]
        score = math.exp(-0.5 * ((x / 3) ** 2 + (z / 6) ** 2))
        proximity[vulnerable] = max(proximity[vulnerable], score)
    # Different length scales for the unit answer embedding, speed, vehicle
    # proximity, vulnerable-user proximity and the observed crossing.
    vector = np.asarray(hidden, dtype=np.float64)
    return np.r_[vector / (np.linalg.norm(vector) * 0.065),
                 state["vehicle"]["speedMph"] / 5, 1.5 * proximity[0], 5 * proximity[1],
                 2 * float(state["road"]["visibleCrosswalk"])]


def activations(x, centers):
    return np.exp(-0.5 * np.sum((centers - x) ** 2, axis=1))


def save_head(path, heads):
    arrays = {}
    for i, (centers, weights) in enumerate(heads.values()):
        arrays[f"centers.{i}"] = mx.array(centers, dtype=mx.float32)
        arrays[f"weights.{i}"] = mx.array(weights, dtype=mx.float32)
    mx.save_safetensors(str(path / WEIGHTS), arrays, metadata={
        "schema": SCHEMA, "model": MODEL, "revision": REVISION, "choices": json.dumps(list(heads))
    })


class ManeuverEngine(SystemOne):
    def __init__(self, model, path):
        base = model.engine
        super().__init__(model, base.processor, base.calibration)
        tensors, meta = mx.load(str(path / WEIGHTS), return_metadata=True)
        if (meta["schema"], meta["model"], meta["revision"]) != (SCHEMA, MODEL, REVISION):
            raise ValueError("Incompatible maneuver head or base revision")
        self.heads = {}
        for i, names in enumerate(json.loads(meta["choices"])):
            centers = np.array(tensors[f"centers.{i}"])
            weights = np.array(tensors[f"weights.{i}"])
            if weights.shape != (len(centers), len(names)) or not np.isfinite(weights).all():
                raise ValueError("Invalid maneuver classifier")
            self.heads[tuple(names)] = centers, weights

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
            head = self.heads.get(tuple(question.criteria))
            if head is None:
                continue
            centers, weights = head
            (slot,) = slots
            x = representation(np.array(hidden[slot]), self.driving_state)
            residual = activations(x, centers) @ weights
            # Reuse the native calibrated readout as the prior for this softmax.
            scores = np.asarray(probabilities[i]) * np.exp(residual - residual.max())
            probabilities[i] = (scores / scores.sum()).tolist()
        return probabilities


def attach(model, path):
    object.__setattr__(model, "_engine", ManeuverEngine(model, path))
    return model
