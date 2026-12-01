# SPDX-License-Identifier: GPL-3.0-or-later
"""Research audit of original DTLZ5/6 decisions using implicit radial capacity.

No sampling or production acceptance is performed here. Unverified rows
remain explicit; a certificate is bound to the original decision.
"""
from collections import Counter
from fractions import Fraction
from time import perf_counter

from .dtlz56_implicit_radial_cover import classify_implicit, replay_implicit
from .dtlz56_rational_interval import _as_exact_fraction


def audit_decisions(decisions, *, problem, m, k, depth=12,
                    root_bits=56, pi_terms=16):
    """Audit every row, preserving order, exact inputs and unresolved outcomes."""
    kwargs = dict(problem=problem, m=m, k=k, depth=depth,
                  root_bits=root_bits, pi_terms=pi_terms)
    rows = []
    counts = Counter()
    start = perf_counter()
    for i, decision in enumerate(decisions):
        x = tuple(_as_exact_fraction(v, name="decision") for v in decision)
        record = classify_implicit(x, **kwargs)
        conclusion = record["conclusion"]
        replayed = replay_implicit(x, record, **kwargs)
        if conclusion != "unverified" and not replayed:
            raise ArithmeticError(f"Certificate replay failed at row {i}")
        counts[conclusion] += 1
        rows.append(dict(index=i, decision=x, certificate=record,
                         replayed=replayed))
    return dict(configuration=kwargs, rows=rows,
                counts={key: counts[key] for key in
                        ("globally_pf", "dominated", "unverified")},
                all_rows_pf=bool(rows) and counts["globally_pf"] == len(rows),
                elapsed_seconds=perf_counter()-start)


def synthetic_dimension_audit(dimensions=(3, 4, 5, 6, 10, 20, 40)):
    """Small deterministic exact-input audit, not a front coverage study."""
    results = []
    for problem, zero in (("DTLZ5", Fraction(1, 2)), ("DTLZ6", Fraction(0))):
        for m in dimensions:
            interior = (Fraction(0),) + (Fraction(1, 2),)*(m-2)
            boundary = (Fraction(0),) + (Fraction(1),)*(m-2)
            axis = (Fraction(1),) + (Fraction(0),)*(m-2)
            result = audit_decisions(
                (interior+(zero,), interior+(Fraction(1),),
                 axis+(Fraction(1),), boundary+(Fraction(1),)),
                problem=problem, m=m, k=1, depth=4, pi_terms=8,
                root_bits=32)
            assert [r["certificate"]["conclusion"] for r in result["rows"][:3]] == [
                "globally_pf", "dominated", "dominated"]
            results.append(result)
    return results


if __name__ == "__main__":
    for result in synthetic_dimension_audit():
        config = result["configuration"]
        print(config["problem"], "M=", config["m"], result["counts"],
              f'{result["elapsed_seconds"]:.3f}s', flush=True)
