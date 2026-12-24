# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
# SPDX-License-Identifier: GPL-3.0-or-later

"""Native MOEAs search within the decision bounds declared by the MOP (#302)."""

import numpy as np
import pytest

import moeabench as mb

ALGORITHMS = ["NSGA3", "U_NSGA3", "SPEA2", "RVEA", "MOEAD", "NSGA2deap"]


class Shifted(mb.mops.BaseMop):
    def __init__(self, xl, xu):
        super().__init__(M=2, N=2, xl=xl, xu=xu)

    def evaluation(self, X, n_ieq_constr=0):
        return {"F": np.column_stack([X[:, 0], -X[:, 0] + X[:, 1]])}


def run(algorithm, mop):
    exp = mb.experiment()
    exp.mop = mop
    exp.moea = getattr(mb.moeas, algorithm)(population=20, generations=3, seed=1)
    exp.run(silent=True)
    return exp


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_every_generation_respects_per_variable_bounds(algorithm):
    exp = run(algorithm, Shifted(xl=[2.0, -5.0], xu=[5.0, -3.0]))
    X = np.vstack([exp[0].pop(g).variables for g in range(len(exp[0]))])

    assert np.all(X >= [2.0, -5.0])
    assert np.all(X <= [5.0, -3.0])


@pytest.mark.parametrize("algorithm", ["NSGA3", "NSGA2deap"])
def test_invalid_bounds_are_rejected(algorithm):
    with pytest.raises(ValueError, match="xl < xu"):
        run(algorithm, Shifted(xl=1.0, xu=1.0))
