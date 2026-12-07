# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Source-bound bounded-margin dominance exclusion (ADR 0059 / #175).

The oracle is independent of the existing GT sampler and only excludes
improvements of an explicit margin; it must never claim exact Pareto
membership on the strength of finite floating-point numerics.
"""
import json
import numpy as np
import pytest

from moeabench.mops import DTLZ5, DTLZ6
from moeabench.mops._dtlz56_dominance_bounds import (
    _relaxed_patch_can_fit, audit_delta_dominance,
)


@pytest.mark.parametrize("cls", [DTLZ5, DTLZ6])
def test_independent_margin_exclusion_for_proved_g0_endpoint(cls):
    mop = cls(M=4)
    y = mop.pf(n_points=2)[0]
    audit = audit_delta_dominance(
        y, problem=cls.__name__, k=mop.K, margin=0.05,
        max_intervals=4096)
    assert audit.status == "excluded", audit.to_dict()
    assert audit.excluded_objectives == mop.M
    assert audit.intervals_unresolved == 0
    json.dumps(audit.to_dict(), allow_nan=False)


@pytest.mark.parametrize("cls", [DTLZ5, DTLZ6])
def test_dominated_point_is_not_incorrectly_excluded(cls):
    mop = cls(M=4)
    # This vector is dominated by a feasible g=0 vector at exactly
    # the same angular direction, so margin 0.02 is realizable.
    y = 1.1*mop.pf(n_points=2)[0]
    audit = audit_delta_dominance(
        y, problem=cls.__name__, k=mop.K, margin=.02,
        max_intervals=64)
    assert audit.status == "unverified", audit.to_dict()
    assert audit.excluded_objectives < mop.M


def test_optimistic_interval_relaxation_keeps_known_feasible_corner():
    # At g=0, the positive-sphere g=0 sample must lie in the relaxed
    # feasible patch; excluding it would create a false certificate.
    y = DTLZ5(M=4).pf(n_points=2)[0]
    assert _relaxed_patch_can_fit(y, 1., 0., slack=1e-11)


def test_insufficient_interval_budget_never_returns_a_false_exclusion():
    y = 1.1*DTLZ5(M=4).pf(n_points=2)[0]
    result = audit_delta_dominance(
        y, problem="DTLZ5", k=10, margin=.02, max_intervals=1)
    assert result.status == "unverified"
    assert result.intervals_unresolved > 0

