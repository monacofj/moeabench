# SPDX-License-Identifier: GPL-3.0-or-later

"""Public API regressions identified in the reference review (#294)."""

import random

import numpy as np
import pytest

import moeabench as mb
from moeabench.core.run import Population
from moeabench.metrics.evaluator import MetricMatrix


@pytest.mark.parametrize("name, expected", [
    ("GD", 0.1), ("GD+", 0.1), ("IGD", 0.1), ("IGD+", 0.1),
    ("EMD", 0.1), ("Hypervolume (Raw)", 0.8),
    ("Ordinal Hypervolume (Raw)", 0.8), ("Front Ratio", 0.8),
])
def test_best_direction_ignores_nonfinite_values(name, expected):
    matrix = MetricMatrix([[0.4, 0.3, 0.2, 0.5],
                           [0.8, np.nan, 0.1, np.inf]],
                          metric_name=name)
    assert matrix.best() == expected


def test_emd_report_uses_same_minimum_as_best():
    matrix = MetricMatrix([[0.8, 0.1, np.nan]], metric_name="EMD")
    assert matrix.best() == 0.1
    assert "Best: 0.1000" in matrix.report(show=False, markdown=False)


@pytest.mark.parametrize("index", [0, 1, -1, -2, np.int64(-1)])
def test_metric_integer_index_preserves_run_axis(index):
    data = np.arange(6).reshape(3, 2)
    matrix = MetricMatrix(data, metric_name="EMD")
    selected = matrix[index]
    assert isinstance(selected, MetricMatrix)
    assert len(selected) == 1
    np.testing.assert_array_equal(selected.values, data[:, [index]])
    np.testing.assert_array_equal(selected.run(), matrix.run(index))


@pytest.mark.parametrize("index", [2, -3])
def test_metric_integer_index_out_of_bounds(index):
    matrix = MetricMatrix(np.arange(6).reshape(3, 2))
    with pytest.raises(IndexError):
        matrix[index]


@pytest.mark.parametrize("index", [-1, -2, np.int64(-1), 0])
def test_population_integer_index_keeps_aligned_constraints(index):
    F = np.array([[1., 2.], [2., 1.]])
    X = np.array([[0.1, 0.2], [0.7, 0.8]])
    G = np.array([[-1.], [1.]])
    pop = Population(F, X, constraints=G)
    sub = pop[index]
    assert len(sub) == 1
    np.testing.assert_array_equal(sub.objs, F[[index]])
    np.testing.assert_array_equal(sub.vars, X[[index]])
    assert len(sub.feasible()) == int(bool(G[index, 0] <= 0))


@pytest.mark.parametrize("index", [2, -3])
def test_population_integer_index_out_of_bounds(index):
    pop = Population(np.zeros((2, 2)))
    with pytest.raises(IndexError):
        pop[index]


def _experiment(seed):
    return mb.experiment(
        mop=mb.mops.DTLZ2(M=3),
        moea=mb.moeas.NSGA2(population=12, generations=2, seed=seed),
    )


def test_deap_repeated_and_appended_runs_use_recorded_seed():
    seed = 175
    exp = _experiment(seed)
    global_state = random.getstate()
    exp.run(repeat=2, silent=True)
    exp.run(repeat=1, append=True, silent=True)
    assert random.getstate() == global_state
    assert exp.moea.seed == seed
    assert exp.seed == [175, 176, 177]
    for run in exp:
        standalone = _experiment(run.seed)
        standalone.run(silent=True)
        # Independent initialization oracle: Python random in row-major order.
        rng = random.Random(run.seed)
        expected = np.array([[rng.uniform(0, 1) for _ in range(exp.mop.N)]
                             for _ in range(exp.moea.population)])
        np.testing.assert_array_equal(run.pop(0).vars, expected)
        # Verify both decision and objective histories, not just final scores.
        for kind in ("x", "f", "nd", "nd_x"):
            actual = run.history(kind)
            replay = standalone[0].history(kind)
            assert len(actual) == len(replay)
            for left, right in zip(actual, replay):
                np.testing.assert_array_equal(left, right)
        assert standalone.moea.seed == run.seed
    assert not np.array_equal(exp[0].pop(0).vars, exp[1].pop(0).vars)


def test_csv_decision_exports_align_with_objective_exports(tmp_path):
    exp = _experiment(175)
    exp.run(repeat=2, silent=True)
    for name, source, F, X in (
        ("experiment", exp, np.vstack(exp.all_fronts()), np.vstack(exp.all_sets())),
        ("run", exp[1], exp[1].front(), exp[1].set()),
        ("population", exp.last_pop, exp.last_pop.objs, exp.last_pop.vars),
        ("array", exp[0].set(), None, exp[0].set()),
    ):
        xpath = tmp_path / (name + "_variables.csv")
        assert mb.system.export_variables(source, xpath) is None
        assert xpath.read_text().splitlines()[0] == ",".join(
            f"x{i+1}" for i in range(X.shape[1]))
        np.testing.assert_allclose(
            np.loadtxt(xpath, delimiter=",", skiprows=1, ndmin=2),
            X, rtol=0, atol=1e-15)
        if F is not None:
            fpath = tmp_path / (name + "_objectives.csv")
            mb.system.export_objectives(source, fpath)
            np.testing.assert_allclose(
                np.loadtxt(fpath, delimiter=",", skiprows=1, ndmin=2),
                F, rtol=0, atol=1e-15)


def test_export_variables_empty_experiment_warns_without_file(tmp_path, capsys):
    path = tmp_path / "empty.csv"
    assert mb.system.export_variables(_experiment(175), path) is None
    assert "no decision data" in capsys.readouterr().out
    assert not path.exists()
