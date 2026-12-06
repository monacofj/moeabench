# SPDX-License-Identifier: GPL-3.0-or-later
"""One bounded comparison of maximin and coverage-directed GT selection."""
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

from moeabench.mops import DTLZ5, DTLZ6
from .compare_external_gt import digest
from .dtlz56_constructive_coverage import challenge_set, evaluate_challenge
from .dtlz56_diversification import select, proof, write_json, spacing
from .dtlz56_fast_sufficient import sufficient_pool, select_proposals
from .dtlz56_paired_gt_evidence import audit_paired_candidate

# Prior B references, source 8bf6933 and published attempt on issue 216.
# These hashes establish exact reuse of decisions, not quality tolerances.
PREVIOUS = {
    ("DTLZ5", 10): "5df04230ecfff122a9c4207a251d9002b01bd4a023624c6f8bcad3c3d03ac02a",
    ("DTLZ5", 20): "1d1a421bbdfddb20dacd4737835a29053a2bd5ecfc13bcf43f00c2ae53c49784",
    ("DTLZ5", 40): "0e4eeadb23a61f56ef386798356d54d29a16c4d1b9480ca1bff7e298c6dfd239",
    ("DTLZ6", 10): "a9cc6898d095bbf81a8afff3ab46234535beeb5da6169e4f9bea0189b9bbe074",
    ("DTLZ6", 20): "3f9118e3bf0dd9eeb321202c1ddb53f88b92b474b7bc22f5019f3b011af075cc",
    ("DTLZ6", 40): "53294e224c35fea7661800acc77e0165d024416280c19fa9d27f4e576f94fb2b",
}


def refine(mop, initial, pool, targets, n_anchors, steps=16):
    """Improve both finite steering metrics by bounded deterministic swaps.

    No target can enter the reference unless it is already in the same
    proposal pool. The unit anchors and reference cardinality are fixed.
    """
    if len(targets) == 0:
        raise ValueError("Nonempty steering targets required")
    x = initial.copy()
    f = np.asarray(mop.evaluation(x)["F"], dtype=float)
    pf = np.asarray(mop.evaluation(pool)["F"], dtype=float)
    _, idx = np.unique(pf, axis=0, return_index=True)
    pool, pf = pool[idx], pf[idx]
    tree = cKDTree(pf)
    history = []
    for _ in range(steps):
        d = cdist(targets, f)
        order = np.argsort(d, axis=1, kind="stable")[:, :2]
        nearest = d[np.arange(len(d)), order[:, 0]]
        second = d[np.arange(len(d)), order[:, 1]]
        old = (float(nearest.max()), float(nearest.mean()))
        without = np.where(order[:, 0, None] == np.arange(len(x))[None, :],
                           second[:, None], nearest[:, None])
        worst = np.argsort(-nearest, kind="stable")[:8]
        candidates = np.unique(tree.query(targets[worst], k=min(4, len(pool)))[1])
        occupied = set(map(tuple, f))
        best = old
        pair = None
        for j in candidates:
            if tuple(pf[j]) in occupied:
                continue
            trial = np.minimum(without, cdist(targets, pf[j:j+1]))
            mx, mn = trial.max(axis=0), trial.mean(axis=0)
            for i in range(n_anchors, len(x)):
                score = (float(mx[i]), float(mn[i]))
                # Strict lexicographic improvement, neither measure worsens.
                if score < best and score[0] <= old[0] and score[1] <= old[1]:
                    best, pair = score, (i, int(j))
        if pair is None:
            break
        i, j = pair
        x[i], f[i] = pool[j], pf[j]
        history.append(dict(replaced=i, proposal=j, before=old, after=best))
    return x, history


def remove_overlap(challenge, excluded):
    rows = challenge["rows"]
    keep = [r for r in rows if r["label"] != "positive_radius"
            or tuple(r["decision"]) not in excluded]
    challenge["rows"] = keep
    challenge["excluded_overlap"] = len(rows)-len(keep)
    challenge["counts_before_exclusion"] = challenge.pop("counts")
    challenge["counts"] = {c: sum(r["certificate"]["conclusion"] == c for r in keep)
                           for c in ("globally_pf", "dominated", "unverified")}
    excluded.update(tuple(r["decision"]) for r in keep
                    if r["label"] == "positive_radius")
    return challenge


def experiment(problem, m):
    n = 128
    mop = {"DTLZ5": DTLZ5, "DTLZ6": DTLZ6}[problem](M=m, K=1)
    stem = f"gt175-selection-{problem}-M{m}-n{n}"
    anchors = select_proposals(mop, n)[:22]
    pool = np.vstack((sufficient_pool(mop, n, batch_factor=8),
                      sufficient_pool(mop, n, batch_factor=64)))
    b = select(mop, anchors, pool, n)
    prior_digest = PREVIOUS[problem, m]
    reuse = digest(b) == prior_digest
    # Reuse only an exactly identical B decision matrix. If the environment
    # changes its bits, audit the regenerated reference rather than inherit.
    steering = challenge_set(problem=problem, m=m, k=1, budget=192,
                             seed=17711, dyadic_bits=64)
    steering_rows = [r["decision"] for r in steering["rows"]
                     if r["label"] == "positive_radius"
                     and r["certificate"]["conclusion"] == "globally_pf"]
    if len(steering_rows) < 16:
        raise ArithmeticError("Insufficient certified steering targets")
    t = mop.evaluation(np.asarray(steering_rows, dtype=float))["F"]
    e, history = refine(mop, b, pool, t, len(anchors))
    if not np.array_equal(e[:len(anchors)], anchors):
        raise ArithmeticError("Anchor contract failed")
    # B membership was already audited at the same exact decision digest.
    # New E decisions (or all union rows if B differs) require exact replay.
    union = np.unique(np.vstack((b, e)), axis=0)
    known = set(map(tuple, b)) if reuse else set()
    new_rows = np.asarray([row for row in union if tuple(row) not in known],
                          dtype=float).reshape(-1, mop.N)
    audit = proof(new_rows, problem, m)
    for row in audit["rows"]:
        if row["certificate"]["conclusion"] != "globally_pf" or not row["replayed"]:
            write_json(stem+"-new-proof.json", audit)
            raise ArithmeticError("New selected row failed independent membership")
    write_json(stem+"-new-proof.json", audit)
    excluded = {tuple(r["decision"]) for r in steering["rows"]
                if r["label"] == "positive_radius"}
    # Freeze E before drawing held-out targets. Distinct positive decisions
    # between steering and both validation sets; unit targets may coincide.
    validation = {}
    for seed in (17831, 17903):
        validation[str(seed)] = remove_overlap(challenge_set(
            problem=problem, m=m, k=1, budget=128, seed=seed, dyadic_bits=64), excluded)
    write_json(stem+"-targets.json", dict(steering=steering, validation=validation))
    reports = {}
    for label, x in (("B", b), ("E", e)):
        f = np.asarray(mop.evaluation(x)["F"], dtype=float)
        if x.shape != (n, mop.N) or f.shape != (n, m) or len(np.unique(f, axis=0)) != n:
            raise ArithmeticError("Cardinality/uniqueness failed")
        alignment = audit_paired_candidate(x, f, problem=problem, m=m, k=1, tolerance=1e-9)
        if alignment["independent_objective_alignment"] != "pass":
            raise ArithmeticError("Independent objective alignment failed")
        reports[label] = dict(coverage={s: evaluate_challenge(f, mop, v)
                                         for s, v in validation.items()},
                              steering=evaluate_challenge(f, mop, steering),
                              spacing=spacing(f, x, problem, m), alignment=alignment,
                              decision_digest=digest(x), objective_digest=digest(f))
        np.savez_compressed(stem+f"-{label}.npz", decisions=x, objectives=f)
    # A predeclared selection rule, not an ADR0059 acceptance threshold.
    # If the optional refinement is not consistently beneficial, retain B.
    comparisons = []
    for seed in validation:
        a = reports["B"]["coverage"][seed]["positive_radius"]
        z = reports["E"]["coverage"][seed]["positive_radius"]
        if a["n_targets"] < 16 or z["n_targets"] != a["n_targets"]:
            raise ArithmeticError("Insufficient/mismatched validation targets")
        comparisons.append((z["max"] <= a["max"] and z["mean"] <= a["mean"],
                            z["max"] < a["max"] or z["mean"] < a["mean"]))
    regular = reports["E"]["spacing"]["positive_radius"]["cv"] <= reports["B"]["spacing"]["positive_radius"]["cv"]
    preferred = "E" if all(a for a,b in comparisons) and any(b for a,b in comparisons) and regular else "B"
    result = dict(problem=problem, m=m, k=1, n=n,
                  prior_source="8bf6933a3a544a9ff1b2496be299991ce993eb30",
                  prior_attempt="gt-8bf6933a3a54-L1UPFZQL-attempt-eAFUF4KJ",
                  prior_decision_digest=prior_digest, prior_B_reused=reuse,
                  reused_selected_rows=len(union)-len(new_rows),
                  newly_audited_rows=len(new_rows), new_counts=audit["counts"],
                  history=history, references=reports, preferred=preferred,
                  acceptance="unverified; finite comparison, not a quality certificate")
    write_json(stem+"-summary.json", result)
    print(problem, m, "preferred", preferred, "swaps", len(history),
          "prior_B_reused", reuse, "new rows", len(new_rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=("DTLZ5", "DTLZ6"), required=True)
    parser.add_argument("--m", type=int, choices=(10, 20, 40), required=True)
    a = parser.parse_args()
    experiment(a.problem, a.m)


if __name__ == "__main__":
    main()
