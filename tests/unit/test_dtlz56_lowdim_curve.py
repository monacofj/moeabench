# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""New tests for independent low-dimensional DTLZ5/6 zero-gap theorem.

These tests do not modify any pre-existing regression or frozen baseline.
"""
from math import cos, pi, sin, sqrt

import numpy as np
import pytest

from moeabench.mops._dtlz56_lowdim_curve import (
    audit_low_dimensional_g0_dominator,
)


def _original_objectives(m, g, theta1, theta2=None):
    """Reconstruct the published M=2/3 equations without a production MOP."""
    radius = 1.0 + g
    if m == 2:
        return np.array([radius*cos(theta1), radius*sin(theta1)])
    return np.array([
        radius*cos(theta1)*cos(theta2),
        radius*cos(theta1)*sin(theta2),
        radius*sin(theta1),
    ])


@pytest.mark.parametrize("m", [2, 3])
def test_invalid_image_rejected(m):
    y = np.ones(m)*3
    with pytest.raises(ValueError, match="outside original feasible image"):
        audit_low_dimensional_g0_dominator(y, problem="DTLZ5", k=2)


def test_original_evaluator_not_reused(monkeypatch):
    from moeabench.mops.DTLZ5 import DTLZ5
    from moeabench.mops.DTLZ6 import DTLZ6

    def forbidden(*_args, **_kwargs):
        raise AssertionError("production evaluator/sampler called")

    for klass in (DTLZ5, DTLZ6):
        monkeypatch.setattr(klass, "evaluation", forbidden)
        monkeypatch.setattr(klass, "ps", forbidden)
        monkeypatch.setattr(klass, "pf", forbidden)
    y = _original_objectives(3, 0.2, pi/4, pi/4)
    assert audit_low_dimensional_g0_dominator(
        y, problem="DTLZ5", k=4
    ).status == "witness"


@pytest.mark.parametrize("bad", [
    [float("nan"), 1.], [1., -0.1], [1., 0., 0., 0.],
])
def test_malformed_objectives_rejected(bad):
    with pytest.raises(ValueError):
        audit_low_dimensional_g0_dominator(bad, problem="DTLZ6", k=3)

