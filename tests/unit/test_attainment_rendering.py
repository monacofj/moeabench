# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Attainment surfaces are joined by lines only when their points are ordered (#303)."""

import numpy as np
import pytest

import moeabench as mb
from moeabench.stats.attainment import AttainmentSurface


@pytest.mark.parametrize("points, expected", [
    ([[0.2, 0.8], [0.8, 0.2]], "lines"),
    ([[0.2, 0.8, 0.5], [0.8, 0.2, 0.5]], "markers"),
])
def test_surface_trace_mode_follows_dimensionality(points, expected):
    surface = AttainmentSurface(np.array(points))
    plot = mb.view.topology(surface, mode="interactive", show=False, show_rf=False)

    assert plot.trace_modes == [expected]
