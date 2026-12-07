# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent DTLZ9 published-curve and arc-length GT contracts (#119)."""
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ellipeinc

from moeabench.mops.DTLZ9 import DTLZ9
from moeabench.mops._dtlz9_arc import (
    dtlz9_equal_arc_angles, dtlz9_equal_arc_objectives,
)


@pytest.mark.parametrize("m,budget", [(2, 128), (3, 128), (5, 512), (10, 2000)])
def test_dtlz9_arcs_equal_by_independent_quadrature(m, budget):
    f = dtlz9_equal_arc_objectives(m, budget)
    theta = np.arctan2(f[:, -1], f[:, 0])
    # This verifies the defining arc-length integral, independently
    # of the helper's elliptic Newton iteration.
    knots = np.linspace(0, budget-1, min(9, budget), dtype=int)
    lengths = [
        quad(lambda t: np.sqrt((m-1)*np.sin(t)**2 + np.cos(t)**2),
             0, float(theta[k]), epsabs=1e-12, epsrel=1e-12)[0]
        for k in knots
    ]
    total = lengths[-1]
    np.testing.assert_allclose(lengths,
                               total * knots/(budget-1),
                               atol=3e-12, rtol=0)
    if m > 2:
        original_theta = np.arcsin(np.linspace(0, 1, budget))
        old_segments = np.diff(
            ellipeinc(original_theta, 2-m))
        new_segments = np.diff(
            ellipeinc(theta, 2-m))
        assert np.std(new_segments) < 1e-10 * np.mean(new_segments)
        assert np.std(old_segments) > 0.01 * np.mean(old_segments)


