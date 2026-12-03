import unittest
from fractions import Fraction as F
from scripts.audit.dtlz56_scalar_adaptive import search

class AdaptiveTest(unittest.TestCase):
    def test_unit_radius(self):
        self.assertEqual(search((0,0,0,1),problem="DTLZ5")["status"],
                         "no_smaller_feasible_radius")
    def test_dominator(self):
        r=search((F(1,4),F(1,4),F(1,2),F(1,10)),problem="DTLZ5")
        self.assertEqual(r["status"],"strict_dominator_radius")
    def test_budget(self):
        r=search((F(1,100),F(1,100),F(1,100),F(11,10)),
                 problem="DTLZ6",budget=1)
        self.assertLessEqual(r["visited"],1)
    def test_unresolved_endpoint(self):
        r=search((F(1,10),F(1,10),F(9,10),0),
                 problem="DTLZ6",depth=0,budget=1)
        self.assertEqual(r["status"],"unverified")
        self.assertTrue(r["unresolved"])
    def test_invalid_norm(self):
        with self.assertRaises(ValueError):
            search((0,0,0,0),problem="DTLZ5")
