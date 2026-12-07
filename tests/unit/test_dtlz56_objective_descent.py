# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""New independent tests; preserve every existing regression baseline."""
from math import cos, pi, sin

import numpy as np
import pytest

from moeabench.mops._dtlz56_objective_descent import (
    audit_objective_local_descent,
)


def _original_objective(m, g, u):
    """Published angle equations, independently from production MOP classes."""
    assert len(u) == m-1
    theta = [pi*u[0]/2]
    theta.extend(pi*(1+2*g*x)/(4*(1+g)) for x in u[1:])
    f = np.ones(m)
    for j in range(m):
        for i in range(m-j-1):
            f[j] *= cos(theta[i])
        if j > 0:
            f[j] *= sin(theta[m-j-1])
    return (1+g)*f


@pytest.mark.parametrize("problem", ["DTLZ5", "DTLZ6"])
def test_original_evaluator_and_sampler_are_not_used(monkeypatch,problem):
    import moeabench as mb
    klass = getattr(mb.mops,problem)

    def forbidden(*args,**kwargs):
        raise AssertionError("Production evaluation/PS/PF must not be called")

    monkeypatch.setattr(klass,"evaluation",forbidden)
    monkeypatch.setattr(klass,"ps",forbidden)
    monkeypatch.setattr(klass,"pf",forbidden)
    y = _original_objective(4,0.3,[0.3,0.5,0.5])
    assert audit_objective_local_descent(
        y,problem=problem,k=4
    ).status == "witness"


@pytest.mark.parametrize("bad",[
    np.array([1.0,float("nan")]),
    np.array([-0.1,1.0]),
    np.array([4.0,4.0,4.0,4.0]),
])
def test_invalid_reference_rejected(bad):
    with pytest.raises(ValueError):
        audit_objective_local_descent(bad,problem="DTLZ5",k=4)


def test_invalid_options_rejected():
    y = _original_objective(4,0.3,[0.3,0.5,0.5])
    with pytest.raises(ValueError):
        audit_objective_local_descent(y,problem="DTLZ5",k=0)
    with pytest.raises(ValueError):
        audit_objective_local_descent(y,problem="DTLZ5",k=4,tolerance=0)

