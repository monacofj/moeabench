# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-check implicit certificates against the independent expanded oracle."""
from fractions import Fraction as F

import pytest

from scripts.audit.dtlz56_general_interval_cover import (
    endpoint_bounds, original_squared_caps, classify_general,
)
from scripts.audit.dtlz56_implicit_radial_cover import (
    classify_implicit, replay_implicit, evaluate_path, w_bounds,
)


@pytest.mark.parametrize("problem", ["DTLZ5", "DTLZ6"])
@pytest.mark.parametrize("m", [3, 4, 5, 6])
def test_implicit_original_image_crosscheck(problem, m):
    zero_tail = F(1, 2) if problem == "DTLZ5" else F(0)
    positive_tail = F(1)
    kwargs = dict(problem=problem, m=m, k=1, depth=3, pi_terms=8,
                  root_bits=32)
    for positions, tail in [
        ((F(1, 3),) + (F(1, 2),)*(m-2), zero_tail),
        ((F(1),) + (F(0),)*(m-2), positive_tail),
        ((F(1, 3),) + (F(1, 2),)*(m-2), positive_tail),
        ((F(0),) + (F(0),)*(m-2), positive_tail),
        ((F(0),) + (F(1),)*(m-2), positive_tail),
    ]:
        decision = positions + (tail,)
        implicit = classify_implicit(decision, **kwargs)
        expanded = classify_general(decision, **kwargs)
        ic, ec = implicit["conclusion"], expanded["conclusion"]
        assert ic in ("globally_pf", "dominated", "unverified")
        assert not ({ic, ec} == {"globally_pf", "dominated"})
        assert replay_implicit(decision, implicit, **kwargs) == (ic != "unverified")
        assert not replay_implicit(decision, dict(implicit, basis="forged"), **kwargs)
        if implicit["basis"] == "certified_feasible_radius":
            radii, caps = original_squared_caps(
                decision, problem=problem, m=m, k=1, pi_terms=8, root_bits=32)
            r = implicit["radius"]
            assert 1 <= r < radii[0]
            assert all(hi <= 0 for _, hi in endpoint_bounds(r, caps, pi_terms=8))
        if implicit["basis"] == "implicit_radial_cover":
            _, caps = original_squared_caps(
                decision, problem=problem, m=m, k=1, pi_terms=8, root_bits=32)
            upper = tuple(b for _, b in caps[:-1])
            for a, b, path, va, vb in implicit["excluded"]:
                for r, claimed in ((a, va), (b, vb)):
                    _, w = w_bounds(r, pi_terms=8)
                    assert claimed == r*r-caps[-1][1]-evaluate_path(upper, w, path)
                    assert claimed > 0
                    assert max(lo for lo, _ in endpoint_bounds(r, caps, pi_terms=8)) >= claimed
