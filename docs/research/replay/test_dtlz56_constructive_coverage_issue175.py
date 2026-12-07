# SPDX-License-Identifier: GPL-3.0-or-later
import pytest
from scripts.audit.dtlz56_constructive_coverage import finite_distances, challenge_set


def test_finite_distance_known_geometry():
    r=finite_distances([[0,0],[2,0]],[[0,0],[1,0],[2,2]])
    assert r["nearest"]==[0.,1.,2.]
    assert r["max"]==2.
    assert r["mean"]==1.
    with pytest.raises(ValueError):
        finite_distances([[0,0]],[])


def test_fixed_challenge_inputs_and_labels():
    a=challenge_set(problem="DTLZ5",m=5,k=1,budget=4)
    b=challenge_set(problem="DTLZ5",m=5,k=1,budget=4)
    assert a==b
    assert all(r["certificate"]["conclusion"]=="globally_pf" for r in a["rows"][:4])
    assert all(r["label"]=="unit_curve" for r in a["rows"][:4])
