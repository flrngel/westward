"""Identify a distinct measured pace between two available in-lane trajectories."""

import numpy as np


def between(timed, plans):
    t = np.array([0.6, 1.0, 1.6, 2.2, 3.0])
    actual = np.array(timed)
    z = np.interp(t, actual[:, 0], actual[:, 2])
    paths = [
        p
        for p in plans
        if p["allowed"]
        and p["name"]
        in (
            "yield",
            "proceed",
            "follow",
            "creep",
            "slow_for_traffic",
            "approach_stop",
            "approach_junction",
            "approach_crosswalk",
        )
    ]
    if len(paths) < 2:
        return False
    others = []
    for p in paths:
        a = np.array([[0.0, 0.0, 0.0], *p["timed"]])
        if a[-1, 0] < 2.99:
            return False
        others.append(np.interp(t, a[:, 0], a[:, 2]))
    zz = np.stack(others)
    return (
        zz[:, -1].min() + 0.7 <= z[-1] <= zz[:, -1].max() - 0.7
        and np.min(np.mean(np.abs(zz - z), axis=1)) >= 0.45
    )
