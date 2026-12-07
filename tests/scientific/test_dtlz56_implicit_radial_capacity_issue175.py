# SPDX-License-Identifier: GPL-3.0-or-later
"""Independent algebraic checks for the implicit radial capacity recurrence."""
from fractions import Fraction as F
from random import Random

from scripts.audit.dtlz56_general_interval_cover import expanded_constraints
from scripts.audit.dtlz56_implicit_radial_cover import capacity_path, evaluate_path, w_bounds


def test_implicit_capacity_matches_expanded_constraints():
    rng = Random(175)
    for m in range(3, 13):
        for _ in range(30):
            caps = tuple(F(rng.randrange(101), rng.randrange(1, 20)) for _ in range(m))
            w = F(rng.randrange(2, 10)) + F(rng.randrange(10), 10)
            expected = min(
                sum(a*w**(p-e) for a,e in terms) + b*w**p
                for p,terms,b in expanded_constraints(caps)
            )
            actual, path = capacity_path(caps[:-1], w)
            assert actual == expected
            assert evaluate_path(caps[:-1], w, path) == actual
            # A selected polynomial remains an upper bound away from
            # the radius at which it was selected.
            other = w + F(3, 7)
            assert evaluate_path(caps[:-1], other, path) >= capacity_path(caps[:-1], other)[0]


def test_symbolic_source_active_paths():
    # Rational squared-energy images generated from rational beta and
    # feasible sine-squared allocations. This checks exact activity,
    # independent of the transcendental implementation.
    rng = Random(176)
    for m in range(3, 20):
        for _ in range(30):
            beta = F(1, rng.randrange(3, 10))
            w = 1/beta
            residual = F(rng.randrange(1, 100))
            total = residual
            caps, positions = [], []
            for _ in range(m-2):
                x = F(rng.randrange(3), 2)
                s = beta + x*(1-2*beta)
                caps.append(residual*s)
                residual *= 1-s
                positions.append(x)
            inner = (residual, *reversed(caps))
            assert capacity_path(inner, w)[0] == total
            for other in (F(2), w, w+1):
                _, path = capacity_path(inner, other, positions=positions)
                assert evaluate_path(inner, w, path) == total


def test_exact_unit_radius():
    assert w_bounds(F(1)) == (F(2), F(2))
