# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded native constrained adapter qualification, not convergence certification."""
import numpy as np
import pytest
import moeabench as mb

@pytest.mark.parametrize("problem", ["DTLZ8", "DTLZ9"])
@pytest.mark.parametrize("algorithm", ["NSGA2deap", "NSGA3", "U_NSGA3", "SPEA2", "RVEA", "MOEAD"])
def test_native_constrained_adapter(problem, algorithm):
    mop = getattr(mb.mops, problem)(M=3)
    moea = getattr(mb.moeas, algorithm)(population=40, generations=4, seed=7)
    exp = mb.experiment(mop=mop, moea=moea)
    exp.run(silent=True)
    assert len(exp.last_run) > 0
    for gen in range(len(exp.last_run)):
        p = exp.last_run.pop(gen)
        result = mop.evaluation(p.vars, mop.get_n_ieq_constr())
        mask = np.all(result["G"] <= 0, axis=1)
        np.testing.assert_allclose(p.objs, result["F"])
        np.testing.assert_array_equal(p.feasible().vars, p.vars[mask])
        np.testing.assert_array_equal(p.infeasible().vars, p.vars[~mask])
        np.testing.assert_array_equal(exp.last_run.front(gen), p.non_dominated().objs)
        np.testing.assert_array_equal(exp.last_run.set(gen), p.non_dominated().vars)
        assert len(p.non_dominated()) + len(p.dominated()) == mask.sum()
