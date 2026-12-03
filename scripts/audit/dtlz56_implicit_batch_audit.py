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
                    root_bits=56, pi_terms=16, dyadic_bits=None):
    """Audit every row, preserving order, exact inputs and unresolved outcomes."""
    kwargs = dict(problem=problem, m=m, k=k, depth=depth,
                  root_bits=root_bits, pi_terms=pi_terms)
    if dyadic_bits is not None:
        kwargs["dyadic_bits"]=dyadic_bits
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


def audit_production_sample(*, problem, m, k, n_points, depth=4,
                            root_bits=32, pi_terms=8, tolerance=1e-9):
    """Capture one public PS sample and audit its original decision images.

    Numerical PS/F alignment is independent of exact membership. Neither
    a successful alignment nor all_rows_pf certifies continuous coverage.
    """
    import hashlib
    import subprocess
    import sys
    import platform
    import numpy as np
    import scipy
    from moeabench.mops import DTLZ5, DTLZ6
    from .dtlz56_paired_gt_evidence import audit_paired_candidate

    if problem not in ("DTLZ5", "DTLZ6"):
        raise ValueError("Invalid original problem")
    if any(type(v) is not int or v < lo for v, lo in
           ((m, 3), (k, 1), (n_points, 2))):
        raise ValueError("Invalid sample dimensions")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid alignment tolerance")
    mop = (DTLZ5 if problem == "DTLZ5" else DTLZ6)(M=m, K=k)
    x = np.asarray(mop.ps(n_points=n_points), dtype=np.float64)
    if x.shape != (n_points, m+k-1):
        raise ArithmeticError("Unexpected production PS shape")
    f = np.asarray(mop.evaluation(x)["F"], dtype=np.float64)
    if f.shape != (n_points, m):
        raise ArithmeticError("Unexpected production objective shape")
    alignment = audit_paired_candidate(x, f, problem=problem, m=m, k=k,
                                       tolerance=tolerance)
    if alignment["independent_objective_alignment"] != "pass":
        raise ArithmeticError("Independent original equation alignment failed")
    result = audit_decisions(x, problem=problem, m=m, k=k, depth=depth,
                             root_bits=root_bits, pi_terms=pi_terms)
    # Escalate only unresolved rows, on the exact same captured decisions.
    # Never replace a conclusive result or promote an exhausted search.
    refinement_attempts = []
    for row in result["rows"]:
        if row["certificate"]["conclusion"] != "unverified":
            continue
        for d, bits, terms in ((8, 48, 12), (12, 64, 16)):
            refined = audit_decisions(
                [row["decision"]], problem=problem, m=m, k=k,
                depth=d, root_bits=bits, pi_terms=terms)
            entry = refined["rows"][0]
            refinement_attempts.append(dict(
                index=row["index"], configuration=refined["configuration"],
                certificate=entry["certificate"], replayed=entry["replayed"],
                elapsed_seconds=refined["elapsed_seconds"]))
            if entry["certificate"]["conclusion"] != "unverified":
                break
    final_counts = dict(result["counts"])
    for i in {a["index"] for a in refinement_attempts}:
        last = [a for a in refinement_attempts if a["index"] == i][-1]
        conclusion = last["certificate"]["conclusion"]
        if conclusion != "unverified":
            final_counts["unverified"] -= 1
            final_counts[conclusion] += 1
    result["refinement_attempts"] = refinement_attempts
    result["refined_counts"] = final_counts
    result["all_rows_pf_after_refinement"] = final_counts["globally_pf"] == n_points
    result.update(
        source_sha=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                          text=True, timeout=5).strip(),
        python=sys.version.split()[0], platform=platform.platform(),
        numpy=np.__version__, scipy=scipy.__version__,
        decision_matrix_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        objective_matrix_sha256=hashlib.sha256(f.tobytes()).hexdigest(),
        objectives=f.tolist(), alignment=alignment,
        continuous_front_coverage="unverified",
        scientific_certification="unverified",
    )
    return result


if __name__ == "__main__":
    for result in synthetic_dimension_audit():
        config = result["configuration"]
        print(config["problem"], "M=", config["m"], result["counts"],
              f'{result["elapsed_seconds"]:.3f}s', flush=True)
