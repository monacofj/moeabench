# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent checks of constrained scientific population semantics."""
import numpy as np
import pytest
import moeabench as mb
from moeabench.core.run import Population, Run
from moeabench.core.experiment import experiment, JoinedPopulation
from moeabench.metrics.evaluator import front_ratio


def test_partition_and_rank():
    f = np.array([[0, 0], [1, 2], [2, 1], [3, 3]], dtype=float)
    x = np.arange(4).reshape(-1, 1)
    p = Population(f, x, constraints=[[1], [0], [-1], [-1]])
    assert p.feasible().vars.ravel().tolist() == [1, 2, 3]
    assert p.infeasible().vars.ravel().tolist() == [0]
    assert p.non_dominated().vars.ravel().tolist() == [1, 2]
    assert p.dominated().vars.ravel().tolist() == [3]
    assert p.stratify().tolist() == [0, 1, 1, 2]
    assert (p[:2] + p[2:]).stratify().tolist() == [0, 1, 1, 2]
    joined = JoinedPopulation([p[:2], p[2:]])
    assert joined.non_dominated().vars.ravel().tolist() == [1, 2]
    assert joined.infeasible().vars.ravel().tolist() == [0]


def test_empty_and_unconstrained():
    p = Population([[1, 2], [2, 3]], constraints=[[1], [2]])
    assert p.non_dominated().objs.shape == (0, 2)
    assert p.dominated().objs.shape == (0, 2)
    assert p.stratify().tolist() == [0, 0]
    q = Population([[1, 2], [2, 3]])
    assert len(q.feasible()) == 2
    assert len(q.infeasible()) == 0
    assert q.stratify().tolist() == [1, 2]


@pytest.mark.parametrize("problem", [mb.mops.DTLZ8, mb.mops.DTLZ9])
def test_reconstruct_true_objectives_and_empty_front(problem):
    mop = problem(M=3)
    x = np.zeros((2, mop.N))
    expected = mop.evaluation(x, mop.get_n_ieq_constr())
    payload = ([np.full((2, 3), 1000.)], [x], None, [], [], [], [])
    history, constraints = experiment._scientific_history(payload, mop)
    exp = experiment(mop=mop)
    run = Run(history, experiment=exp, constraint_history=constraints)
    np.testing.assert_array_equal(run.pop().objs, expected["F"])
    assert len(run.pop().infeasible()) == 2
    assert run.front().shape == (0, 3)
    assert run.set().shape == (0, mop.N)
    assert run.pop().stratify().tolist() == [0, 0]
    legacy = Run(payload, experiment=exp)
    with pytest.raises(ValueError, match="Legacy constrained"):
        legacy.front()


def test_real_constrained_history_and_persistence(tmp_path):
    exp = mb.experiment(mop=mb.mops.DTLZ8(M=3),
                        moea=mb.moeas.NSGA2deap(population=40, generations=4, seed=7))
    exp.run(silent=True)
    for gen in range(len(exp.last_run)):
        p = exp.last_run.pop(gen)
        result = exp.mop.evaluation(p.vars, exp.mop.get_n_ieq_constr())
        np.testing.assert_allclose(p.objs, result["F"])
        np.testing.assert_array_equal(p.feasible().vars, p.vars[result["feasible"]])
        np.testing.assert_array_equal(exp.last_run.front(gen), p.non_dominated().objs)
        np.testing.assert_array_equal(exp.last_run.set(gen), p.non_dominated().vars)
    path = exp.save(str(tmp_path / "constrained"))
    loaded = mb.experiment()
    loaded.load(path)
    for gen in range(len(exp.last_run)):
        p, q = exp.last_run.pop(gen), loaded.last_run.pop(gen)
        np.testing.assert_array_equal(p.objs, q.objs)
        np.testing.assert_array_equal(p.vars, q.vars)
        np.testing.assert_array_equal(p.stratify(), q.stratify())
        np.testing.assert_array_equal(p.infeasible().vars, q.infeasible().vars)
