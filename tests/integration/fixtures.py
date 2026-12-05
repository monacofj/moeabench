# SPDX-FileCopyrightText: 2026 Monaco F. J. <monaco@usp.br>
#
# SPDX-License-Identifier: GPL-3.0-or-later

from __future__ import annotations

import pytest

import moeabench as mb


@pytest.fixture(scope="session")
def canonical_experiment_archives(tmp_path_factory):
    """Generate the established integration inputs once, in pytest-owned storage."""
    directory = tmp_path_factory.mktemp("integration-experiments")
    paths = []
    for algorithm in (mb.moeas.NSGA2, mb.moeas.NSGA3):
        path = directory / f"{algorithm.__name__}.zip"
        exp = mb.experiment(
            mop=mb.mops.DTLZ2(M=3),
            moea=algorithm(population=32, generations=8, seed=17),
        )
        exp.run(repeat=3, silent=True)
        exp.save(str(path))
        paths.append(path)
    return tuple(paths)


@pytest.fixture
def paired_experiments(canonical_experiment_archives):
    """Load fresh independent experiments from test-owned canonical inputs."""
    experiments = []
    for path in canonical_experiment_archives:
        exp = mb.experiment()
        exp.load(str(path))
        experiments.append(exp)
    return tuple(experiments)


@pytest.fixture
def canonical_mop(paired_experiments):
    exp1, _ = paired_experiments
    return exp1.mop


@pytest.fixture
def canonical_gt(canonical_mop, paired_experiments, tmp_path):
    """Explicit GT fixture for both independently loaded MOP instances.

    Keep the historical 1,000-point integration reference unchanged; the
    scientific default density policy is exercised separately by GT tests.
    """
    gt = canonical_mop.pf(n_points=1000)
    for index, exp in enumerate(paired_experiments):
        exp.mop.calibrate(
            source_gt=gt,
            source_baseline=tmp_path / f"integration-mop-{index}-gt.json",
        )
    return gt
