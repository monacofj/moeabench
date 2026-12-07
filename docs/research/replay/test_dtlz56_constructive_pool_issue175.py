# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from moeabench.mops import DTLZ5
from scripts.audit.dtlz56_constructive_pool import constructive_pool, select_reference


def test_constructive_pool_preserves_binary_decision_membership():
    pool=constructive_pool(problem="DTLZ5",m=5,k=1,shape_budget=1)
    assert len(pool["candidates"])>=5
    assert all(r["certificate"]["conclusion"]=="globally_pf"
               for r in pool["candidates"])
    assert pool["continuous_front_coverage"]=="unverified"
    x,f,chosen=select_reference(pool,5,DTLZ5(M=5,K=1))
    assert x.shape==(5,5) and f.shape==(5,5)
    assert len(set(chosen))==5
    assert np.unique(f,axis=0).shape[0]==5
    with pytest.raises(RuntimeError):
        select_reference(pool,len(pool["candidates"])+1,DTLZ5(M=5,K=1))
