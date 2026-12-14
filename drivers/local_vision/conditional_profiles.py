"""Recover joint speed and steering examples from demonstrations in matched forest leaves."""

import numpy as np


class ConditionalProfiles:
    def __init__(self, arrays, number_of_trees):
        self.leaf = arrays["observedProfileLeaves"]
        self.goals = arrays["observedProfileTargets"]
        self.seeds = arrays["observedProfileSeeds"]
        self.blocks = arrays["observedProfileWindows"]
        if not (
            self.leaf.shape == (len(self.goals), number_of_trees)
            and self.goals.shape[1:] == (4,)
            and len(self.seeds) == len(self.goals) == len(self.blocks)
            and np.isfinite(self.goals).all()
            and len(set(self.seeds)) >= 2
            and self.leaf.dtype.kind in "iu"
        ):
            raise ValueError("Invalid training leaf examples")
        # A scalar quadrature estimate sorts whole teacher vectors; use a single
        # real demonstration for all three speeds and the lateral offset.
        self.reach = self.goals[:, :3] @ np.array([0.8, 1.2, 0.7])
        self.order = np.argsort(self.reach, kind="stable")

    def candidates(self, nodes, mean):
        matches = self.leaf == nodes
        weights = (matches / np.maximum(matches.sum(axis=0), 1)).sum(axis=1)
        w = weights[self.order]
        if w.sum() <= 0:
            return []
        cum = np.cumsum(w) / w.sum()
        choices = []
        for quantile in (0.50, 0.25, 0.75):
            lo, hi = max(0.0, quantile - 0.13), min(1.0, quantile + 0.13)
            neighborhood = self.order[(cum >= lo) & (cum <= hi) & (w > 0)]
            if (
                len(set(self.seeds[neighborhood])) < 2
                or len(set(self.blocks[neighborhood])) < 3
            ):
                continue
            i = self.order[min(len(cum) - 1, int(np.searchsorted(cum, quantile)))]
            y = self.goals[i]

            def separate(a, b):
                return np.max(np.abs(a[:3] - b[:3])) >= 0.55 or abs(a[3] - b[3]) >= 0.23

            if separate(y, mean) and all(separate(y, other) for other, _, _ in choices):
                choices.append((y, float(quantile), len(neighborhood)))
        return choices
