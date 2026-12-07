# SPDX-License-Identifier: GPL-3.0-or-later
"""Routine sampler shape, determinism, bounds and evaluation contract."""
import numpy as np
import pytest
from moeabench.mops import DTLZ5, DTLZ6


@pytest.mark.parametrize("cls,m,k", [(DTLZ5,5,1),(DTLZ5,20,5),
                                      (DTLZ6,10,1),(DTLZ6,10,5),
                                      (DTLZ6,40,1)])
def test_higher_sampler_public_contract(cls,m,k):
    mop = cls(M=m,K=k)
    x = mop.ps(n_points=32)
    assert x.shape == (32,mop.N)
    assert np.isfinite(x).all()
    assert np.all((0 <= x) & (x <= 1))
    np.testing.assert_array_equal(x,mop.ps(n_points=32))
    f = mop.evaluation(x)["F"]
    assert f.shape == (32,m)
    assert np.isfinite(f).all()
    np.testing.assert_array_equal(mop.pf(n_points=32),f)
