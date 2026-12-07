# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from moeabench.mops import DTLZ5, DTLZ6
from scripts.audit.dtlz56_qualification import candidate
from scripts.audit.dtlz56_implicit_batch_audit import audit_decisions


@pytest.mark.parametrize("cls,m,k", [(DTLZ5,5,1),(DTLZ5,20,5),
                                      (DTLZ6,10,1),(DTLZ6,10,5),
                                      (DTLZ6,40,1)])
def test_higher_sampler_matches_qualified_policy(cls,m,k):
    mop = cls(M=m,K=k)
    actual = mop.ps(n_points=32)
    expected, _ = candidate(mop,32)
    np.testing.assert_array_equal(actual,expected)
    proof = audit_decisions(actual,problem=cls.__name__,m=m,k=k,
                            depth=4,root_bits=40,pi_terms=8,dyadic_bits=64)
    assert proof["all_rows_pf"]
