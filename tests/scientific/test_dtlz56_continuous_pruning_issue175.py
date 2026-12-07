# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F
from scripts.audit.dtlz56_continuous_superset import dominated_cell,image_box,covering_upper


def test_uniform_unit_axis_exclusion():
    cell=((F(2),F(2)),(F(1),F(1)),(F(1),F(1)),(F(0),F(0)))
    assert dominated_cell(cell,image_box(cell))
    unit=((F(1),F(1)),*cell[1:])
    assert not dominated_cell(unit,image_box(unit))


def test_uniform_interior_exclusion():
    cell=((F(5,4),F(5,4)),(F(0),F(0)),(F(1,2),F(1,2)),(F(1,2),F(1,2)))
    assert dominated_cell(cell,image_box(cell))


def test_pruned_cover_remains_finite():
    refs=[(0,1,0,F(1,2)),(1,1,0,F(1,2))]
    report=covering_upper(refs,problem="DTLZ5",m=4,k=1,splits=8)
    assert report["remaining_cells"]>0
    assert report["pruned_cells"]>=0
    assert report["upper"]**2>=report["squared_upper"]
