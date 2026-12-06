# SPDX-License-Identifier: GPL-3.0-or-later
"""New research experiment contracts; no historical regression edits."""
import numpy as np
import pytest
from moeabench.mops import DTLZ5, DTLZ6
from scripts.audit.dtlz56_diversification import select, angular_proposals, certified_indices
from scripts.audit.dtlz56_fast_sufficient import sufficient_pool, select_proposals


@pytest.mark.parametrize("cls", [DTLZ5, DTLZ6])
def test_control_identity_and_diversification(cls):
    mop = cls(M=10, K=1)
    n = 16
    a = select_proposals(mop, n)
    anchors = a[:8]
    pool = sufficient_pool(mop, n)
    assert np.array_equal(select(mop, anchors, pool, n), a)
    b = select(mop, anchors, np.vstack((pool, sufficient_pool(mop, n, batch_factor=32))), n)
    assert np.array_equal(b[:8], anchors)
    assert len(np.unique(mop.evaluation(b)["F"], axis=0)) == n
    x = angular_proposals(mop, pool, 8)
    assert x.ndim == 2 and x.shape[1] == mop.N
    assert len(x) <= 16 and np.isfinite(x).all()
    assert ((x >= 0) & (x <= 1)).all()
    assert np.array_equal(x, angular_proposals(mop, pool, 8))
    assert len(angular_proposals(mop, pool, 0)) == 0


def test_only_replayed_global_proofs_are_admitted():
    rows = [{"certificate": {"conclusion": c}, "replayed": r}
            for c, r in (("globally_pf", True), ("globally_pf", False),
                         ("dominated", True), ("unverified", False))]
    assert certified_indices({"rows": rows}) == [0]
