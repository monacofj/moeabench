# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

from moeabench.mops import DTLZ2


def test_reference_front_properties(tmp_path):
    mop = DTLZ2(M=3)
    with pytest.raises(ValueError):
        _ = mop.rf
    mop.calibrate(source_baseline=tmp_path / "reference.json", n_points=32)
    rf = mop.rf
    np.testing.assert_array_equal(rf.points, mop.calibrated_gt)
    modified = rf.points
    modified[:] = 0
    np.testing.assert_array_equal(rf.points, mop.calibrated_gt)
    assert rf.provenance == "analytical"
    assert rf.membership.status == "pass"
    assert rf.density.value["mean"] > 0
    assert rf.density.status == "unverified"
    assert rf.coverage.status in ("pass", "fail", "unverified", "not_applicable")
    assert rf.regularity.status in ("pass", "fail", "unverified", "not_applicable")
