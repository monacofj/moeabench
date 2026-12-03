# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic necessary condition for original positive-radius DTLZ5/6 PF."""
from .dtlz56_rational_interval import _as_exact_fraction


def max_active_degree(positions):
    """Maximum polynomial degree among exact source-active paths."""
    x = tuple(_as_exact_fraction(v, name="position") for v in positions)
    if not x or any(not 0 <= v <= 1 for v in x):
        raise ValueError("Expected nonempty inner angular positions in [0,1]")
    degree = 0
    for v in reversed(x):
        if v == 1:
            degree += 1
        elif v == 0:
            degree = max(degree, 1)
    return degree
