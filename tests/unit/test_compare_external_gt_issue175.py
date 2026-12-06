# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest
from scripts.audit.compare_external_gt import compare,describe,nearest


def test_reference_direction_and_igdplus():
    a=np.array([[2.,0.],[0.,2.]])
    r=np.array([[1.,1.]])
    assert compare(a,r)["GD1"]["mean"]==pytest.approx(2**.5)
    assert compare(a,r)["IGDplus"]["mean"]==pytest.approx(1.)
    assert nearest(np.array([[2.,2.]]),np.array([[1.,1.]]),plus=True)[0]==0
    assert describe(np.vstack([a,a]))["distinct_rows"]==2
