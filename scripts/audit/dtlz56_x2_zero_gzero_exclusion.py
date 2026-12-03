# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact-declaration universal exclusion of the positive-g original M4 x2=0 face.

The analytic theorem (including strict dominance and the feasible g=0
witness for BOTH x1 cases) is documented in:
docs/research/dtlz56_x2_zero_global_exclusion.md

This proof classifier verifies the theorem's exact *premises*, not stored
floating objectives. It makes no tolerance-based inference, and all other
inputs fail closed. No scientific GT adequacy assertion is made.
"""
from __future__ import annotations

from fractions import Fraction

SCHEMA = "dtlz56_original_m4k1_x2zero_gzero_dominance_v1"


def _fraction(value):
    # Only exact declarations. Never silently round floats.
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value)
    if type(value) is str:
        return Fraction(value)
    raise ValueError("Use exact rational declarations (Fraction, int, str)")


def _rational(value):
    return f"{value.numerator}/{value.denominator}"


def certify_x2_zero_gzero_exclusion(positions, *, g, problem, k=1):
    """Return a replayable theorem-premise certificate or 'unverified'."""
    if problem not in ("DTLZ5", "DTLZ6") or type(k) is not int or k != 1:
        raise ValueError("Restricted to original DTLZ5/6 M=4 K=1")
    if len(positions) != 3:
        raise ValueError("Require exactly three original angular positions")
    x1, x2, x3 = tuple(_fraction(v) for v in positions)
    radial = _fraction(g)
    max_g = Fraction(1, 4) if problem == "DTLZ5" else Fraction(1)
    if any(not 0 <= v <= 1 for v in (x1, x2, x3)):
        raise ValueError("Angular position outside original [0,1]")
    if not 0 <= radial <= max_g:
        raise ValueError("Radial g outside original feasible range")
    proved = x2 == 0 and radial > 0
    return {
        "schema": SCHEMA,
        "problem": problem,
        "M": 4,
        "K": 1,
        "positions": [_rational(v) for v in (x1, x2, x3)],
        "g": _rational(radial),
        "conclusion": (
            "rigorously_strictly_dominated_by_feasible_gzero"
            if proved else "unverified"
        ),
        "proof_basis": (
            "universal_analytic_x2zero_strict_component_bounds"
            if proved else None
        ),
        "exact_witness": (
            "if L=(1+g)*sin(pi*x1/2)>=1: x1prime=1; "
            "else: x1prime=2*arcsin(L)/pi; "
            "x4prime=1/2 (DTLZ5) or 0 (DTLZ6)"
            if proved else None
        ),
        "stored_float_objective_alignment": "unverified",
        "whole_pf_completeness": "unverified",
        "gt_fitness": "unverified",
        "scientific_certification": "unverified",
    }


def replay_x2_zero_gzero_exclusion(positions, record, *, g, problem, k=1):
    """Independently recompute premises; reject forged positive conclusions."""
    try:
        expected = certify_x2_zero_gzero_exclusion(
            positions, g=g, problem=problem, k=k
        )
        return (record == expected and expected["conclusion"] ==
                "rigorously_strictly_dominated_by_feasible_gzero")
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return False
