# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Constructive original DTLZ5/6 M=4 finite reference.

The exact-real characterization is derived in docs/research/dtlz56-m4-exact-pf.md.
This numerical generator does not import or invoke the independent rational
oracle. Its finite reference and floating-point realization require separate
validation under ADR 0059.
"""
from math import ceil, sqrt
import numpy as np


def sample_m4_ps(mop, n_points):
    """Sample the unit curve and both open positive-g Pareto surfaces."""
    name = type(mop).__name__
    if name not in ("DTLZ5", "DTLZ6") or mop.M != 4:
        raise ValueError("Expected original M=4 DTLZ5/6")
    # The evaluator uses every distance coordinate, including explicit N.
    k = mop.N - 3
    if k < 1 or n_points < 1:
        raise ValueError("Expected positive distance dimension and budget")
    zero = 0.5 if name == "DTLZ5" else 0.0
    n_curve = n_points if n_points <= 2 else min(
        max(2, int(2.0 * sqrt(n_points))), max(2, n_points // 4))
    anchors = np.full((n_curve, mop.N), zero)
    anchors[:, 0] = np.linspace(0., 1., n_curve)
    anchors[:, 1:3] = .5
    if n_points == n_curve:
        return anchors

    # O(n) candidate storage, O(n^2) farthest-first selection. Include
    # the full admissible radial range. Exclude the dominated upper
    # boundary c=c_max by one grid spacing, not by an arbitrary fixed
    # epsilon (the spacing vanishes as the requested budget increases).
    grid = max(8, ceil(sqrt(4 * n_points)))
    fraction = np.arange(1, grid + 1, dtype=float) / grid
    tail = (.5 + .5 * np.sqrt(fraction) if name == "DTLZ5"
            else fraction**10)
    # Recompute the radial parameter from the actual stored tail.
    g = (k * (tail - .5)**2 if name == "DTLZ5" else k * tail**.1)
    r = 1. + g
    beta = np.sin(np.pi / (4. * r))**2
    cmax2 = (1. - 4. * r**2 * beta**2) / (1. - 4. * beta**2)
    if not np.all(np.isfinite(cmax2)) or np.any(cmax2 <= 0.):
        raise ArithmeticError("Unresolved numerical positive-g boundary")
    c = np.sqrt(cmax2)[:, None] * (np.arange(grid) / grid)[None, :]
    x1 = (2. / np.pi) * np.arcsin(c / r[:, None])
    block = np.empty((grid * grid, mop.N), dtype=float)
    block[:, 0] = x1.ravel()
    block[:, 1] = 1.
    block[:, 2] = 0.
    block[:, 3:] = np.repeat(tail, grid)[:, None]
    mirror = block.copy()
    mirror[:, 2] = 1.
    candidates = np.vstack((block, mirror))
    f = mop.evaluation(candidates)["F"]
    fa = mop.evaluation(anchors)["F"]
    # Use raw Euclidean distance, consistent with the independent
    # covering-radius metric. Maintain one positive-g point per
    # branch whenever the remaining budget permits it.
    nearest = np.full(len(f), np.inf)
    for a in fa:
        nearest = np.minimum(nearest, np.sum((f-a)**2, axis=1))
    chosen = []
    def select(i):
        chosen.append(i)
        np.minimum(nearest, np.sum((f-f[i])**2, axis=1), out=nearest)
        nearest[i] = -1.
    remaining = n_points - n_curve
    if remaining >= 2:
        select(int(np.argmax(nearest[:len(block)])))
        select(len(block) + int(np.argmax(nearest[len(block):])))
    while len(chosen) < remaining:
        select(int(np.argmax(nearest)))
    return np.vstack((anchors, candidates[chosen]))
