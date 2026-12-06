# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
import unittest
from fractions import Fraction as F
from scripts.audit.dtlz56_global_scalar_interval import scalar_interval, replay

class ScalarIntervalTest(unittest.TestCase):
    def test_gzero_exact_boundary(self):
        y=(F(1,4),F(1,4),F(1,2),F(1,10))
        kw=dict(lower=1,upper=1,problem="DTLZ5")
        r=scalar_interval(y,**kw)
        self.assertEqual(r["status"],"strict_dominator_radius")
        self.assertTrue(replay(y,r,**kw))
        r["status"]="excluded"
        self.assertFalse(replay(y,r,**kw))

    def test_zero_caps(self):
        for problem in ("DTLZ5","DTLZ6"):
            self.assertEqual(scalar_interval((0,0,0,0),lower=1,
                upper="5/4",problem=problem)["status"],"excluded")

    def test_equal_radius_not_strict(self):
        self.assertEqual(scalar_interval((0,0,0,1),lower=1,
            upper=1,problem="DTLZ6")["status"],"unverified")

    def test_capacity_limited_by_inner_angle(self):
        self.assertEqual(scalar_interval((0,1,1,0),lower=1,
            upper=2,problem="DTLZ6")["status"],"excluded")

    def test_reject_float(self):
        with self.assertRaises(ValueError):
            scalar_interval((0.1,1,1,1),lower=1,upper=1,problem="DTLZ5")

if __name__=="__main__":
    unittest.main()
