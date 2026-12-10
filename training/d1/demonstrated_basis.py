"""Learn visual directions that distinguish demonstrated choices at the same native menu."""

from collections import Counter

import numpy as np

from drivers.local_vision.action_values import NAMES


def basis(train, base, images):
    """Use only train records. Remove menu means and balance repeated observations."""
    counts = Counter((r[-1][0], r[-1][1], r[-1][2] // 240, tuple(r[0])) for r in train)
    groups = Counter((seed, tuple(menu)) for seed, _, _, menu in counts)
    weights, targets = [], []
    for names, h, state, raw, target, loc in train:
        p = np.asarray(base.predict(names, h, state, raw)).copy()
        if len(p) != len(names) or not np.isclose(p.sum(), 1, atol=2e-4):
            raise ValueError("Invalid native training prior")
        y = target["label"]
        residual = np.array(
            [
                (int(y == name) - p[names.index(name)]) if name in names else 0.0
                for name in NAMES
            ]
        )
        block = (*loc[:2], loc[2] // 240, tuple(names))
        weights.append(
            min(1.5, max(0.1, target["weight"]))
            / (counts[block] * groups[(loc[0], tuple(names))])
        )
        targets.append(residual)
    w = np.array(weights)
    w /= w.sum()
    T = np.array(targets)
    X = images.copy()
    # Answer slots include the exact question. Within-menu centering prevents
    # an absent answer option from masquerading as visual evidence.
    menus = {}
    for i, r in enumerate(train):
        menus.setdefault(tuple(r[0]), []).append(i)
    for ids in menus.values():
        X[ids] -= np.average(X[ids], axis=0, weights=w[ids])
        T[ids] -= np.average(T[ids], axis=0, weights=w[ids])
    center = np.average(images, axis=0, weights=w)
    s = np.sqrt(w[:, None])
    _, d, vt = np.linalg.svd(s * X, full_matrices=False)
    xx = X @ vt.T
    cov = xx.T @ (w[:, None] * T)
    # Regularized reduced-rank regression on the teacher's correction of
    # D1, combined with four unsupervised visual coordinates.
    ridge = 0.025 * d[0] ** 2
    coeff = vt.T @ (cov / (d[:, None] ** 2 + max(ridge, 1e-12)))
    u, sig, _ = np.linalg.svd(coeff, full_matrices=False)
    count = min(4, int((sig > max(sig[0] * 1e-5, 1e-10)).sum()))
    mixed = np.column_stack([u[:, :count], vt[: 8 - count].T])
    q, r = np.linalg.qr(mixed)
    if len(train) < 20 or q.shape[1] != 8 or min(abs(r.diagonal())) < 1e-7:
        raise ValueError("Insufficient independent decision dimensions")
    return center, q
