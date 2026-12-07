# SPDX-License-Identifier: GPL-3.0-or-later
"""Focused RF/RS persistence and software contracts; no new scientific claims."""
import json

import numpy as np
import pytest
import moeabench as mb
from moeabench.mops.base_mop import BaseMop


def test_positional_only_ps_and_single_evaluation(tmp_path):
    class Positional(BaseMop):
        def ps(self, count, /):
            return np.tile([0., 1.], (count, 1))

        def evaluation(self, X, n_ieq_constr=0):
            self.calls += 1
            return {"F": np.asarray(X)}

    mop = Positional(M=2, N=2)
    mop.calls = 0
    mop.calibrate(source_baseline=tmp_path / "positional.json", n_points=3)
    assert mop.calls == 1
    np.testing.assert_array_equal(mop.rs.points, mop.rf.points)


def test_external_single_row_csv(tmp_path):
    mop = mb.mops.DTLZ2(M=2)
    x = mop.ps(2)[:1]
    f = mop.evaluation(x)["F"]
    xp, fp = tmp_path / "x.csv", tmp_path / "f.csv"
    np.savetxt(xp, x, delimiter=",")
    np.savetxt(fp, f, delimiter=",")
    mop.calibrate(source_rf=fp, source_rs=xp,
                  source_baseline=tmp_path / "reference.json")
    np.testing.assert_allclose(mop.rs.points, x)
    np.testing.assert_allclose(mop.rf.points, f)


def test_rf_assessment_uses_only_corresponding_retained_witness(tmp_path):
    mop = mb.mops.DTLZ2(M=2)
    mop.calibrate(source_baseline=tmp_path / "rf.json", n_points=16)
    assert mop.assess_rf(probes=16).feasibility.value["decision_rows"] == 16
    assert mop.assess_rf(reference=mop.rf.points, probes=16).feasibility.value is None
    assert mop.assess_rf(decision_reference=None, probes=16).feasibility.value is None
    assert "Reference Front (RF)" in mop.report(show=False, markdown=False,
                                                 assess=False)


def test_empirical_pair_and_experiment_configuration_roundtrip(tmp_path):
    mop = mb.mops.DTLZ2(M=2)
    moea = mb.moeas.NSGA2deap(population=12, generations=2, seed=7)
    sidecar = tmp_path / "empirical.json"
    mop.calibrate(source_baseline=sidecar, source_search=moea)
    assert mop.rs.available and mop.rf.provenance == "empirical_search"
    np.testing.assert_allclose(mop.evaluation(mop.rs.points)["F"], mop.rf.points)
    exp = mb.experiment(mop=mop, moea=moea)
    archive = exp.save(str(tmp_path / "experiment"), mode="config")
    restored = mb.experiment()
    restored.load(archive, mode="config")
    assert restored.mop.rf.provenance == "empirical_search"
    np.testing.assert_array_equal(restored.mop.rs.points, mop.rs.points)
    np.testing.assert_array_equal(restored.mop.rf.points, mop.rf.points)
    reopened = mb.mops.DTLZ2(M=2)
    assert not reopened.calibrate(source_baseline=sidecar)
    np.testing.assert_array_equal(reopened.rs.points, mop.rs.points)


def test_adaptive_resume_preserves_pair_and_rejects_missing_decisions(tmp_path):
    mop = mb.mops.DTLZ2(M=3)
    kw = dict(targets={"mean_nearest_neighbor": 1e-8}, initial_points=16,
              checkpoint=tmp_path / "checkpoint.json",
              source_baseline=tmp_path / "rf.json", max_rounds=1)
    first = mop.calibrate_adaptive(**kw)
    second = mop.calibrate_adaptive(**kw)
    assert first["status"] == second["status"] == "round_limit"
    assert len(second["history"]) == 2
    np.testing.assert_allclose(mop.evaluation(second["decisions"])["F"],
                               second["points"])
    state = json.loads(kw["checkpoint"].read_text())
    state["decisions"] = None
    kw["checkpoint"].write_text(json.dumps(state))
    with pytest.raises(ValueError, match="decision digest mismatch"):
        mop.calibrate_adaptive(**kw)


def test_adaptive_history_persisted_and_defensive(tmp_path):
    mop = mb.mops.DTLZ2(M=3)
    path = tmp_path / "rf.json"
    result = mop.calibrate_adaptive(
        targets={"mean_nearest_neighbor": 10.}, initial_points=16,
        checkpoint=tmp_path / "checkpoint.json", source_baseline=path)
    assert result["status"] == "targets_met"
    history = mop.rf.history
    history.clear()
    assert len(mop.rf.history) == 1
    other = mb.mops.DTLZ2(M=3)
    other.calibrate(source_baseline=path)
    assert other.rf.history == mop.rf.history
    np.testing.assert_array_equal(other.rs.points, mop.rs.points)
