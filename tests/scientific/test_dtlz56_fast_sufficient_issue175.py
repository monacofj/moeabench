# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from moeabench.mops import DTLZ5, DTLZ6
from scripts.audit.dtlz56_fast_sufficient import select_proposals
from scripts.audit.dtlz56_implicit_batch_audit import audit_decisions


@pytest.mark.parametrize("cls",[DTLZ5,DTLZ6])
def test_fast_sufficient_outer_zero_premise_and_selected_membership(cls):
    mop=cls(M=5,K=1)
    x=select_proposals(mop,32,seed=17531)
    # Reproduce exactly the audit indices of the failed CI experiment.
    ids=np.unique(np.linspace(0,31,16,dtype=int))
    result=audit_decisions(x[ids],problem=cls.__name__,m=5,k=1,
                           depth=4,root_bits=32,pi_terms=8)
    assert result["counts"]["dominated"]==0
    assert result["counts"]["globally_pf"]==len(ids)
