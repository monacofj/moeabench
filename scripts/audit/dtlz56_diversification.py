# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded 2x2 research experiment; not a production sampler or certificate."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from moeabench.mops import DTLZ5, DTLZ6
from .compare_external_gt import digest
from .dtlz56_constructive_coverage import challenge_set, evaluate_challenge
from .dtlz56_fast_sufficient import sufficient_pool, select_proposals
from .dtlz56_implicit_batch_audit import audit_decisions
from .dtlz56_outer_survey import encode
from .dtlz56_paired_gt_evidence import audit_paired_candidate


def select(mop, anchors, pool, n):
    """Original raw-distance maximin policy with fixed unit-curve anchors."""
    f = np.asarray(mop.evaluation(pool)["F"], dtype=float)
    af = np.asarray(mop.evaluation(anchors)["F"], dtype=float)
    _, idx = np.unique(f, axis=0, return_index=True)
    pool, f = pool[idx], f[idx]
    near = np.full(len(f), np.inf)
    for a in af:
        near = np.minimum(near, np.sum((f-a)**2, axis=1))
    near[near == 0] = -1
    selected = []
    for _ in range(n-len(anchors)):
        j = int(np.argmax(near))
        if near[j] <= 0:
            raise ArithmeticError("Insufficient distinct candidate images")
        selected.append(j)
        near = np.minimum(near, np.sum((f-f[j])**2, axis=1))
        near[selected] = -1
    return np.vstack((anchors, pool[selected]))


def proof(x, problem, m):
    return audit_decisions(x, problem=problem, m=m, k=1, depth=4,
                           root_bits=40, pi_terms=8, dyadic_bits=64)


def certified_indices(report):
    return [i for i, r in enumerate(report["rows"])
            if r["certificate"]["conclusion"] == "globally_pf" and r["replayed"]]


def angular_proposals(mop, pool, budget):
    """Cross the numerical sufficient-angle boundary at fixed inner shape.

    This estimated boundary is a proposal device, not an exact proof of
    exclusion from the sufficient domain. No validation target is used.
    """
    if budget < 1 or not len(pool):
        return pool[:0]
    m = mop.M
    count = min(budget, len(pool))
    shape = pool[np.linspace(0, len(pool)-1, count, dtype=int)].copy()
    shape[:, 0] = 0.
    f = np.asarray(mop.evaluation(shape)["F"], dtype=float)
    caps = f[:, :-1]**2
    u = np.sum(caps, axis=1)
    c = caps[:, 0].copy()
    for j in range(1, m-1):
        a = caps[:, j]
        pos = shape[:, m-1-j]
        c = np.minimum(c+a, np.where(pos == 1, 2*c, np.inf))
        c = np.minimum(c, np.where(pos == 0, 2*a, np.inf))
    with np.errstate(divide="ignore", invalid="ignore"):
        threshold = (u-1)/(u-c)
    valid = np.isfinite(threshold) & (threshold > 0) & (threshold < 1)
    shape, threshold, u = shape[valid], threshold[valid], u[valid]
    lower = 2/np.pi*np.arccos(np.sqrt(threshold))
    upper = 2/np.pi*np.arcsin(np.minimum(1, 1/np.sqrt(u)))
    valid = upper > lower + 1e-8
    shape, lower, upper = shape[valid], lower[valid], upper[valid]
    proposals = []
    for frac in (.2, .6):
        x = shape.copy()
        x[:, 0] = lower + frac*(upper-lower)
        proposals.append(x)
    return np.unique(np.vstack(proposals), axis=0)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, default=encode, allow_nan=False),
                          encoding="utf-8")


def spacing(f, x, problem, m):
    unit = np.all(x[:, m-1:] == (.5 if problem == "DTLZ5" else 0.), axis=1)
    out = {}
    for name, subset in (("unit_curve", f[unit]), ("positive_radius", f[~unit])):
        d = cKDTree(subset).query(subset, k=2)[0][:, 1] if len(subset)>1 else np.array([])
        out[name] = dict(count=len(subset), mean=float(d.mean()) if len(d) else None,
                         cv=float(d.std()/d.mean()) if len(d) and d.mean()>0 else None)
    return out


def experiment(problem, m, n=128, factor=64, extension_budget=32):
    mop = {"DTLZ5": DTLZ5, "DTLZ6": DTLZ6}[problem](M=m, K=1)
    stem = f"gt175-diversification-{problem}-M{m}-n{n}"
    start = perf_counter()
    baseline = select_proposals(mop, n)
    anchors = baseline[:max(2, int(2*np.sqrt(n)))].copy()
    small = sufficient_pool(mop, n, batch_factor=8)
    large = np.vstack((small, sufficient_pool(mop, n, batch_factor=factor)))
    if not np.array_equal(select(mop, anchors, small, n), baseline):
        raise ArithmeticError("Original control does not match selection policy")
    proposals = angular_proposals(mop, small, extension_budget)
    extension = proof(proposals, problem, m)
    accepted = proposals[certified_indices(extension)]
    write_json(stem+"-extension.json", extension)
    np.savez_compressed(stem+"-extension.npz", proposals=proposals, accepted=accepted)
    refs = {"A": baseline, "B": select(mop, anchors, large, n),
            "C": select(mop, anchors, np.vstack((small, accepted)), n),
            "D": select(mop, anchors, np.vstack((large, accepted)), n)}
    construction_seconds = perf_counter()-start

    # Freeze all references before generating external targets. Preserve the
    # exact binary64 reference matrices and membership mapping for replay.
    union, inverse = np.unique(np.vstack(list(refs.values())), axis=0, return_inverse=True)
    inverse = inverse.reshape(4, n)
    conclusions = []
    for first in range(0, len(union), 16):
        part = proof(union[first:first+16], problem, m)
        write_json(stem+f"-proof-{first:04d}.json", part)
        conclusions.extend(r["certificate"]["conclusion"] if r["replayed"]
                           else "unverified" for r in part["rows"])
    np.savez_compressed(stem+"-union.npz", decisions=union, reference_indices=inverse)
    challenges = {str(seed): challenge_set(problem=problem, m=m, k=1, budget=64,
                  seed=seed, dyadic_bits=64) for seed in (17581, 17603)}
    # Unit targets are intentionally shared; remove positive-radius overlaps.
    original = {tuple(r["decision"]) for r in challenges["17581"]["rows"]
                if r["label"] == "positive_radius"}
    heldout = challenges["17603"]
    raw = heldout["rows"]
    heldout["rows"] = [r for r in raw if r["label"] != "positive_radius"
                       or tuple(r["decision"]) not in original]
    heldout["excluded_overlap"] = len(raw)-len(heldout["rows"])
    heldout["counts_before_exclusion"] = heldout.pop("counts")
    heldout["counts"] = {c: sum(r["certificate"]["conclusion"] == c for r in heldout["rows"])
                         for c in ("globally_pf", "dominated", "unverified")}
    write_json(stem+"-targets.json", challenges)

    reports = {}
    accepted_set = set(map(tuple, accepted))
    for index, (label, x) in enumerate(refs.items()):
        f = np.asarray(mop.evaluation(x)["F"], dtype=float)
        if x.shape != (n, mop.N) or f.shape != (n, m) or len(np.unique(f, axis=0)) != n:
            raise ArithmeticError("Reference cardinality or uniqueness failed")
        alignment = audit_paired_candidate(x, f, problem=problem, m=m, k=1, tolerance=1e-9)
        counts = {c: sum(conclusions[i] == c for i in inverse[index])
                  for c in ("globally_pf", "dominated", "unverified")}
        metrics = {s: evaluate_challenge(f, mop, v) for s, v in challenges.items()}
        reports[label] = dict(counts=counts, alignment=alignment, coverage=metrics,
                              spacing=spacing(f, x, problem, m),
                              decision_digest=digest(x), objective_digest=digest(f),
                              extension_rows_selected=sum(tuple(row) in accepted_set for row in x))
        np.savez_compressed(stem+f"-{label}.npz", decisions=x, objectives=f)
        print("Diversification", problem, m, label, counts,
              {s: v["positive_radius"].get("max") for s, v in metrics.items()}, flush=True)
    report = dict(problem=problem, m=m, k=1, n=n, factor=factor,
                  extension_budget=extension_budget, extension_counts=extension["counts"],
                  extension_accepted=len(accepted), unique_audited_rows=len(union),
                  construction_seconds=construction_seconds, references=reports,
                  coverage_kind="finite numerical observation, not continuous certificate")
    write_json(stem+"-summary.json", report)
    if any(r["counts"]["globally_pf"] != n or
           r["alignment"]["independent_objective_alignment"] != "pass"
           for r in reports.values()):
        raise ArithmeticError("Reference membership/alignment failure; inspect evidence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--problem", choices=("DTLZ5", "DTLZ6"), required=True)
    p.add_argument("--m", type=int, choices=(10, 20, 40), required=True)
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--factor", type=int, default=64)
    p.add_argument("--extension-budget", type=int, default=32)
    a = p.parse_args()
    if a.n < 16 or a.factor < 8 or a.extension_budget < 0:
        p.error("Require n>=16, factor>=8, extension-budget>=0")
    experiment(a.problem, a.m, a.n, a.factor, a.extension_budget)


if __name__ == "__main__":
    main()
