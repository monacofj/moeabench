# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent DTLZ5/6 GT checks: no production sampler as its oracle."""
import numpy as np
import pytest

from moeabench.mops import DTLZ5, DTLZ6
from moeabench.mops._dtlz56_independent_audit import inspect_dtlz56_geometry


def test_custom_subclass_never_inherits_original_dtlz56_oracle():
    class CustomDTLZ5(DTLZ5):
        pass
    outcome = CustomDTLZ5(M=4).assess_gt(reference=np.ones((2,4)), probes=16)
    assert outcome.validity.status == "unverified"


def test_independent_oracle_is_not_importing_or_invoking_production_scalarizer(monkeypatch):
    import moeabench.mops._dtlz56_front as production
    monkeypatch.setattr(production, "scalarized_candidate",
                        lambda *args, **kwargs: pytest.fail("production oracle reused"))
    f = DTLZ5(M=3).pf(n_points=7)
    evidence = inspect_dtlz56_geometry(
        f, m=3, k=10, problem="DTLZ5")
    assert evidence["violations"] == 0
    assert evidence["certified_g0"] == len(f)

