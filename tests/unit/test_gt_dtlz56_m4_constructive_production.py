# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent checks of the original M4 production construction."""
import numpy as np
import pytest
from moeabench.mops import DTLZ5, DTLZ6
from scripts.audit.dtlz56_m4_exact_pf import classify_m4_decision
from scripts.audit.dtlz56_paired_gt_evidence import _original_objectives


@pytest.mark.parametrize("cls", [DTLZ5, DTLZ6])
@pytest.mark.parametrize("k", [1, 5, 10])
def test_constructive_public_m4_independent_membership(cls, k):
    mop = cls(M=4, K=k)
    x = mop.ps(n_points=16)
    np.testing.assert_array_equal(x, mop.ps(n_points=16))
    f, g = _original_objectives(x, problem=cls.__name__, m=4, k=k)
    np.testing.assert_allclose(mop.evaluation(x)["F"], f, atol=1e-12, rtol=0)
    assert len(np.unique(f, axis=0)) == 16
    assert set(x[g > 0, 2]) == {0., 1.}
    assert np.all(x[g > 0, 1] == 1.)
    assert set(x[g == 0, 0]) >= {0., 1.}
    for row in x:
        assert classify_m4_decision(row, problem=cls.__name__, k=k)["conclusion"] == "globally_pf"


@pytest.mark.parametrize("cls", [DTLZ5, DTLZ6])
def test_constructive_default_budget_and_explicit_dimension(cls):
    mop = cls(M=4, K=1, N=7)
    x = mop.ps(n_points=2000)
    assert x.shape == (2000, 7)
    assert np.all((0 <= x) & (x <= 1))
    f, g = _original_objectives(x, problem=cls.__name__, m=4, k=4)
    assert len(np.unique(np.round(f, 10), axis=0)) == 2000
    np.testing.assert_allclose(mop.evaluation(x)["F"], f, atol=1e-12, rtol=0)
    assert set(x[g > 0, 2]) == {0., 1.}
    # Numerical diagnostic only; exact pointwise proof remains independent.
    r = 1 + g[g > 0]
    c = f[g > 0, -1]
    assert np.all(c*c + 4*np.sin(np.pi/(4*r))**4*(r*r-c*c) < 1)
