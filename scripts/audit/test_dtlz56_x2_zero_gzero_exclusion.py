# SPDX-FileCopyrightText: 2026 Monaco F. J.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Additive research-only tests for the universal x2=0 face exclusion."""
import unittest
from fractions import Fraction

from scripts.audit.dtlz56_x2_zero_gzero_exclusion import (
    certify_x2_zero_gzero_exclusion,
    replay_x2_zero_gzero_exclusion,
)


class OriginalX2ZeroDominanceTest(unittest.TestCase):
    def test_entire_face_at_exact_endpoints(self):
        for problem in ("DTLZ5", "DTLZ6"):
            for g in (Fraction(1, 10**8), Fraction(1, 4)):
                for x1 in (Fraction(0), Fraction(1, 3), Fraction(1)):
                    for x3 in (Fraction(0), Fraction(1, 2), Fraction(1)):
                        positions = (x1, Fraction(0), x3)
                        cert = certify_x2_zero_gzero_exclusion(
                            positions, problem=problem, g=g
                        )
                        self.assertTrue(replay_x2_zero_gzero_exclusion(
                            positions, cert, problem=problem, g=g
                        ))
                        self.assertEqual(
                            cert["scientific_certification"], "unverified"
                        )

    def test_dtlz6_max_g(self):
        positions = ("0", "0", "1")
        cert = certify_x2_zero_gzero_exclusion(
            positions, g="1", problem="DTLZ6"
        )
        self.assertTrue(replay_x2_zero_gzero_exclusion(
            positions, cert, g="1", problem="DTLZ6"
        ))

    def test_fail_closed(self):
        for problem in ("DTLZ5", "DTLZ6"):
            for positions, g in (
                (("0", "0", "0"), "0"),
                (("0", "1", "0"), "1/8"),
                (("0", "1/2", "0"), "1/8"),
            ):
                cert = certify_x2_zero_gzero_exclusion(
                    positions, problem=problem, g=g
                )
                self.assertEqual(cert["conclusion"], "unverified")
                self.assertFalse(replay_x2_zero_gzero_exclusion(
                    positions, cert, problem=problem, g=g
                ))

    def test_reject_tampered_proof(self):
        cert = certify_x2_zero_gzero_exclusion(
            ("1/2", "0", "1"), problem="DTLZ5", g="1/8"
        )
        cert["g"] = "1/7"
        self.assertFalse(replay_x2_zero_gzero_exclusion(
            ("1/2", "0", "1"), cert, problem="DTLZ5", g="1/8"
        ))

    def test_no_float_premise(self):
        with self.assertRaises(ValueError):
            certify_x2_zero_gzero_exclusion(
                (0.0, 0, 0), problem="DTLZ5", g="1/8"
            )


if __name__ == "__main__":
    unittest.main()
