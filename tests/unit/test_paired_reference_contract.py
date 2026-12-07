# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from moeabench.mops import DTLZ2
from moeabench.mops.base_mop import BaseMop


def test_paired_calibration_reload_and_snapshot(tmp_path):
    mop = DTLZ2(M=3)
    path = tmp_path / "reference.json"
    assert mop.calibrate(source_baseline=path, n_points=16)
    assert mop.rs.available
    np.testing.assert_array_equal(mop.evaluation(mop.rs.points)["F"], mop.rf.points)
    old = mop.rs
    copy = old.points
    copy[:] = 99
    assert not np.array_equal(copy, old.points)
    other = DTLZ2(M=3)
    assert not other.calibrate(source_baseline=path)
    np.testing.assert_array_equal(other.rs.points, old.points)
    assert other.rf.provenance == "analytical"
    assert other.rf.assessment.provenance == "analytical"
    other.calibrate(source_baseline=path, source_rf=other.rf.points, force=True)
    assert not other.rs.available and other.rs.points is None
    assert old.available


def test_external_pair_and_rejection(tmp_path):
    mop = DTLZ2(M=3)
    x = mop.ps(8)
    f = mop.evaluation(x)["F"]
    path = tmp_path / "external.json"
    mop.calibrate(source_baseline=path, source_rf=f, source_rs=x)
    np.testing.assert_array_equal(mop.rs.points, x)
    with pytest.raises(ValueError, match="does not match"):
        mop.calibrate(source_baseline=path, source_rf=f+1, source_rs=x, force=True)
    np.testing.assert_array_equal(mop.rf.points, f)


def test_optional_ps(tmp_path):
    class ObjectiveOnly(BaseMop):
        def evaluation(self, X, n_ieq_constr=0):
            return {"F": X}
        def pf(self, n_points=100):
            return np.array([[0.,1.]])
    mop = ObjectiveOnly(M=2,N=2)
    with pytest.raises(NotImplementedError, match="strongly recommended"):
        mop.ps()
    mop.calibrate(source_baseline=tmp_path/"objective.json")
    assert not mop.rs.available


def test_adaptive_pair(tmp_path):
    mop = DTLZ2(M=3)
    result = mop.calibrate_adaptive(targets={"mean_nearest_neighbor":10.},
        checkpoint=tmp_path/"checkpoint.json",source_baseline=tmp_path/"rf.json",
        initial_points=16)
    assert result["status"] == "targets_met"
    np.testing.assert_array_equal(mop.evaluation(mop.rs.points)["F"],mop.rf.points)
