# SPDX-License-Identifier: GPL-3.0-or-later
"""New selection contracts; historical regression expectations unchanged."""
import numpy as np
from scipy.spatial.distance import cdist
from scripts.audit.dtlz56_selection import refine


class Line:
    def evaluation(self, x):
        return {"F": np.asarray(x, dtype=float)}


def test_refinement_fixed_anchors_cardinality_and_improves_steering():
    initial = np.array([[0.], [1.], [.2]])
    pool = np.linspace(0., 1., 11)[:, None]
    targets = np.array([[.7], [.8]])
    x, steps = refine(Line(), initial, pool, targets, 2)
    assert len(steps) > 0
    assert np.array_equal(x[:2], initial[:2])
    assert len(x) == len(initial) and len(np.unique(x)) == len(x)
    assert all(tuple(r) in set(map(tuple, pool)) for r in x)
    before = cdist(targets, initial).min(axis=1)
    after = cdist(targets, x).min(axis=1)
    assert after.max() < before.max() and after.mean() < before.mean()
    assert np.array_equal(x, refine(Line(), initial, pool, targets, 2)[0])
