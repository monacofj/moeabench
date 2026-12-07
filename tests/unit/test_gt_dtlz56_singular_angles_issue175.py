# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent regression cases for singular original DTLZ5/6 angles (#175).

These are *new* tests. Previously accepted GT regression suites and
frozen baselines remain unchanged.
"""
import numpy as np
import pytest

from moeabench.mops import DTLZ5, DTLZ6
from moeabench.mops._dtlz56_independent_audit import (
    inspect_dtlz56_geometry,
)


@pytest.mark.parametrize("cls,kind", [(DTLZ5, "DTLZ5"), (DTLZ6, "DTLZ6")])
@pytest.mark.parametrize("cls,kind", [(DTLZ5, "DTLZ5"), (DTLZ6, "DTLZ6")])
def test_original_evaluator_generates_singular_last_axis_independently(cls, kind):
    mop = cls(M=5)
    decision = np.empty((1, mop.N), dtype=float)
    decision[:, :mop.M-1] = .5
    decision[:, 0] = 1.
    decision[:, mop.M-1:] = .5 if kind == "DTLZ5" else 0.
    objective = mop.evaluation(decision)["F"]
    expected = np.zeros_like(objective)
    expected[0, -1] = 1.0
    np.testing.assert_allclose(objective, expected, atol=1e-14)
    result = inspect_dtlz56_geometry(
        expected, m=mop.M, k=mop.K, problem=kind)
    assert result["certified_g0"] == 1

