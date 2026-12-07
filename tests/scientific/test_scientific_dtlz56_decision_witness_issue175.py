# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent DTLZ5/6 PS-decision witness evidence (issue #175)."""
import json
import numpy as np
import pytest

from moeabench.mops import DTLZ5, DTLZ6
from moeabench.mops._dtlz56_decision_witness import (
    inspect_dtlz56_decision_witness,
)


def _published_witness(klass, m=4, g=.2, k=10):
    n = m+k-1
    x = np.empty((2,n), dtype=float)
    x[:, 0] = [0.2, 0.7]
    x[:, 1:m-1] = [[.5]*(m-2), [0., 1.]][:2]
    if klass is DTLZ5:
        x[0, m-1:] = .5
        x[1, m-1:] = .5+np.sqrt(g/k)
    else:
        x[0, m-1:] = 0.
        x[1, m-1:] = (g/k)**10
    return x


@pytest.mark.parametrize("klass", [DTLZ5, DTLZ6])
def test_original_decision_witness_matches_declared_objectives(klass, monkeypatch):
    mop = klass(M=4)
    x = _published_witness(klass)
    # Use original evaluator only to construct fixture. The independent
    # oracle below must not invoke it and can detect a forged F.
    f = mop.evaluation(x)["F"].copy()
    def forbidden(*args, **kwargs):
        pytest.fail("independent witness check called production evaluator")
    monkeypatch.setattr(klass, "evaluation", forbidden)
    observed = mop.assess_rf(
        reference=f, decision_reference=x, probes=16)
    assert observed.feasibility.status == "pass", observed.feasibility.to_dict()
    assert observed.feasibility.value["violations"] == 0
    assert observed.feasibility.value["max_objective_residual"] < 1e-10
    # Class-level evaluator monkeypatch is used only to prove that the
    # independent witness checker does not invoke production evaluation.
    assert observed.validity.status in ("pass", "unverified")
    json.dumps(observed.to_dict(), allow_nan=False)


@pytest.mark.parametrize("klass", [DTLZ5, DTLZ6])
def test_uncertified_objectives_without_witness_remain_unverified(klass):
    mop = klass(M=4)
    x = _published_witness(klass)
    f = mop.evaluation(x)["F"]
    result = mop.assess_rf(reference=f, probes=16)
    assert result.feasibility.status == "unverified"


