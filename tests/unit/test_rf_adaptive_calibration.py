# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from moeabench.mops import DTLZ2


def test_adaptive_resume(tmp_path):
    mop = DTLZ2(M=3)
    kw = dict(targets={"mean_nearest_neighbor":1e-8}, initial_points=16,
              checkpoint=tmp_path/"checkpoint.json",
              source_baseline=tmp_path/"rf.json",max_rounds=1)
    a = mop.calibrate_adaptive(**kw)
    assert a["status"] == "round_limit"
    b = mop.calibrate_adaptive(**kw)
    assert b["status"] == "round_limit"
    assert len(b["history"]) == 2
    assert b["history"][1]["requested"] == 32
    assert not kw["source_baseline"].exists()
    assert kw["checkpoint"].exists()


def test_adaptive_targets_and_cost(tmp_path):
    mop = DTLZ2(M=3)
    kw = dict(targets={"mean_nearest_neighbor":10.},initial_points=16,
              checkpoint=tmp_path/"checkpoint.json",
              source_baseline=tmp_path/"rf.json",warning_bytes=1)
    with pytest.warns(RuntimeWarning):
        assert mop.calibrate_adaptive(**kw)["status"] == "authorization_required"
    with pytest.warns(RuntimeWarning):
        a = mop.calibrate_adaptive(**kw,allow_expensive=True)
    assert a["status"] == "targets_met"
    np.testing.assert_array_equal(a["points"],mop.rf.points)
    with pytest.raises(FileExistsError):
        mop.calibrate_adaptive(**kw)
