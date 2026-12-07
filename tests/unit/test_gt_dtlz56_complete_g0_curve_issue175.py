# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent full continuous g=0 curve dominance evidence (#175)."""
import json

import numpy as np
import pytest

from moeabench.mops import DTLZ5, DTLZ6
from moeabench.mops._dtlz56_g0_curve import audit_g0_curve_dominance


def _interior_curve_point():
    t = np.pi/4
    return np.array([.5*np.cos(t), .5*np.cos(t),
                     np.sqrt(.5)*np.cos(t), np.sin(t)])


def test_curve_oracle_rejects_invalid_inputs():
    for candidate in ([np.nan, 1.], [-1., 1.], [1.]):
        with pytest.raises(ValueError):
            audit_g0_curve_dominance(candidate)
    with pytest.raises(ValueError):
        audit_g0_curve_dominance([.5, .5], tolerance=0)


def test_curve_oracle_is_independent_of_production_sampler(monkeypatch):
    import moeabench.mops._dtlz56_front as production
    monkeypatch.setattr(
        production, "scalarized_candidate",
        lambda *a, **k: pytest.fail("production scalarizer reused"))
    assert audit_g0_curve_dominance(1.1*_interior_curve_point()).status == "witness"

