# SPDX-License-Identifier: GPL-3.0-or-later
from fractions import Fraction as F
from itertools import product
from scripts.audit.dtlz56_continuous_superset import root_cells,covering_upper,sqrt_bounds
from scripts.audit.dtlz56_active_degree import max_active_degree


def test_stratum_cover():
    for m in range(4,8):
        cells=list(root_cells("DTLZ5",m,1))[1:]
        for inner in product((F(0),F(1,2),F(1)),repeat=m-2):
            if max_active_degree(inner)>=2:
                assert any(all(a<=x<=b for x,(a,b) in zip(inner,c[2:])) for c in cells)


def test_rational_upper_bound():
    assert sqrt_bounds(F(4))==(F(2),F(2))
    x=[(F(0),F(1),F(0),F(1,2)),(F(1),F(1),F(0),F(1,2))]
    report=covering_upper(x,problem="DTLZ5",m=4,k=1,splits=4)
    assert report["upper"]**2>=report["squared_upper"]
    assert report["squared_upper"]<=report["initial_squared_upper"]
    assert report["scope"]=="continuous_pf_superset"
