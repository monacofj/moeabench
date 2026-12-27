# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
# SPDX-License-Identifier: GPL-3.0-or-later

from pickle import PicklingError

import numpy as np
import pytest

import moeabench as mb


@pytest.fixture
def exp():
    return mb.experiment(
        mop=mb.mops.DTLZ2(),
        moea=mb.moeas.NSGA3(population=24, generations=8, seed=42),
    )


@pytest.mark.parametrize('silent', [False, True])
@pytest.mark.parametrize('result, expected', [(np.bool_(True), 2), (np.bool_(False), 8), (0.5, 8), (1.0, 2)])
def test_stop_result_is_independent_of_progress(exp, silent, result, expected):
    exp.run(stop=lambda solver: result, silent=silent)
    assert len(exp[0]) == expected


def test_experiment_stop_can_be_cleared(exp):
    exp.stop = lambda solver: True
    exp.run(silent=True)
    assert len(exp[0]) == 2

    exp.stop = None
    exp.run(silent=True)
    assert len(exp[0]) == 8


def test_per_call_stop_preserves_algorithm_policy(exp):
    def algorithm_stop(solver):
        return True

    exp.moea.stop = algorithm_stop

    exp.run(stop=None, silent=True)
    assert len(exp[0]) == 8
    assert exp.moea.stop is algorithm_stop

    exp.run(silent=True)
    assert len(exp[0]) == 2


def test_per_call_stop_is_restored_after_callback_error(exp):
    def fail(solver):
        raise RuntimeError('stop callback failed')

    with pytest.raises(RuntimeError, match='stop callback failed'):
        exp.run(stop=fail, silent=True)
    assert exp.moea.stop is None


def test_failed_save_preserves_existing_archive(exp, tmp_path):
    exp.run(silent=True)
    path = tmp_path / 'study.zip'
    exp.save(path)
    original = path.read_bytes()

    exp.stop = lambda solver: True
    with pytest.raises(PicklingError):
        exp.save(path)

    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    restored = mb.experiment()
    restored.load(path)
    np.testing.assert_array_equal(restored.front(), exp.front())


@pytest.mark.parametrize('overrides, error, message', [
    ({'generation': 3}, TypeError, 'generation'),
    ({'repeat': 0}, ValueError, 'positive integer'),
    ({'repeat': -1}, ValueError, 'positive integer'),
    ({'repeat': 1.5}, ValueError, 'positive integer'),
])
def test_invalid_run_arguments_preserve_existing_results(exp, overrides, error, message):
    exp.run(generations=3, silent=True)
    assert len(exp[0]) == 3
    original_run = exp[0]

    with pytest.raises(error, match=message):
        exp.run(silent=True, **overrides)

    assert exp[0] is original_run