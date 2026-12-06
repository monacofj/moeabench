# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded qualification of the chosen higher-M candidate at default budget.

No production dispatch, baseline, or acceptance tolerance is changed.
"""
import argparse
from time import perf_counter

import numpy as np

from moeabench.mops import DTLZ5, DTLZ6
from .compare_external_gt import digest, nearest
from .dtlz56_constructive_coverage import challenge_set, evaluate_challenge
from .dtlz56_diversification import select, write_json, spacing
from .dtlz56_fast_sufficient import sufficient_pool
from .dtlz56_implicit_batch_audit import audit_decisions
from .dtlz56_paired_gt_evidence import audit_paired_candidate
from .dtlz56_selection import refine, remove_overlap


def candidate(mop, n):
    problem, m = type(mop).__name__, mop.M
    k = mop.N-m+1
    count = min(n, max(2, int(2*np.sqrt(n))))
    anchors = np.full((count, mop.N), .5 if problem == "DTLZ5" else 0.)
    anchors[:, 0] = np.linspace(0, 1, count)
    anchors[:, 1:m-1] = .5
    if count == n:
        return anchors, []
    pool = np.vstack((sufficient_pool(mop, n, batch_factor=8),
                      sufficient_pool(mop, n, batch_factor=64)))
    x = select(mop, anchors, pool, n)
    history = []
    if problem == "DTLZ6" and m == 10:
        steering = challenge_set(problem=problem, m=m, k=k, budget=192,
                                 seed=17711, dyadic_bits=64)
        rows = [r["decision"] for r in steering["rows"]
                if r["label"] == "positive_radius" and
                r["certificate"]["conclusion"] == "globally_pf"]
        if len(rows) >= 16:
            t = mop.evaluation(np.asarray(rows, dtype=float))["F"]
            x, history = refine(mop, x, pool, t, count)
    return x, history


def experiment(problem, m):
    # K=1 at default budget; K=5 and K=10 at bounded witness budget.
    # This is not a claim about arbitrary dimensions or full component support.
    cls = {"DTLZ5": DTLZ5, "DTLZ6": DTLZ6}[problem]
    reports = {}
    for k, n in ((1, 2000), (5, 128), (10, 128)):
        mop = cls(M=m, K=k)
        stem = f"gt175-qualification-{problem}-M{m}-K{k}-n{n}"
        start = perf_counter()
        x, history = candidate(mop, n)
        seconds = perf_counter()-start
        f = np.asarray(mop.evaluation(x)["F"], dtype=float)
        np.savez_compressed(stem+".npz", decisions=x, objectives=f)
        if x.shape != (n, mop.N) or f.shape != (n, m):
            raise ArithmeticError("Unexpected shape")
        if not np.isfinite(x).all() or not ((0 <= x) & (x <= 1)).all():
            raise ArithmeticError("Invalid decision")
        if len(np.unique(f, axis=0)) != n:
            raise ArithmeticError("Duplicate objective rows")
        align = audit_paired_candidate(x, f, problem=problem, m=m, k=k, tolerance=1e-9)
        if align["independent_objective_alignment"] != "pass":
            raise ArithmeticError("Independent objective alignment failed")
        counts = dict(globally_pf=0, dominated=0, unverified=0)
        for first in range(0, n, 32):
            a = audit_decisions(x[first:first+32], problem=problem, m=m, k=k,
                                depth=4, root_bits=40, pi_terms=8, dyadic_bits=64)
            write_json(stem+f"-proof-{first:04d}.json", a)
            for key in counts:
                counts[key] += a["counts"][key]
        excluded = set()
        if problem == "DTLZ6" and m == 10:
            steering = challenge_set(problem=problem, m=m, k=k, budget=192,
                                     seed=17711, dyadic_bits=64)
            excluded.update(tuple(r["decision"]) for r in steering["rows"]
                            if r["label"] == "positive_radius")
        challenges = {}
        for seed in (17831, 17903):
            challenges[str(seed)] = remove_overlap(challenge_set(
                problem=problem, m=m, k=k, budget=128, seed=seed,
                dyadic_bits=64), excluded)
        write_json(stem+"-targets.json", challenges)
        replay, _ = candidate(mop, n)
        replay_equal = np.array_equal(x, replay)
        # IGD/IGD+ sensitivity for two deterministic independent target halves:
        # compare exact same probes against full and half-density references.
        # Observational diagnostics; no invented pass threshold.
        target = np.asarray([r["decision"] for v in challenges.values()
                             for r in v["rows"]
                             if r["certificate"]["conclusion"] == "globally_pf"],
                            dtype=float)
        tf = mop.evaluation(target)["F"]
        indicator = {}
        for label, ref in (("full", f), ("half", f[::2])):
            indicator[label] = dict(igd=float(nearest(tf, ref).mean()),
                                    igdplus=float(nearest(tf, ref, plus=True).mean()))
        report = dict(problem=problem, m=m, k=k, n=n, counts=counts,
                      alignment=align, seconds=seconds, replay_equal=replay_equal,
                      decision_digest=digest(x), objective_digest=digest(f),
                      history=history, spacing=spacing(f, x, problem, m),
                      coverage={s: evaluate_challenge(f, mop, v)
                                for s, v in challenges.items()},
                      indicator_sensitivity=indicator,
                      complete_component_support="unverified",
                      absolute_quality_acceptance="unverified")
        write_json(stem+"-summary.json", report)
        reports[str(k)] = report
        print(problem, m, k, n, counts, "replay", replay_equal, flush=True)
    write_json(f"gt175-qualification-{problem}-M{m}-summary.json", reports)
    if any(r["counts"]["globally_pf"] != r["n"] or not r["replay_equal"]
           for r in reports.values()):
        raise ArithmeticError("Membership or replay failed; evidence retained")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=("DTLZ5", "DTLZ6"), required=True)
    p.add_argument("--m", type=int, choices=(5, 6, 10, 20, 40), required=True)
    a = p.parse_args()
    experiment(a.problem, a.m)


if __name__ == "__main__":
    main()
