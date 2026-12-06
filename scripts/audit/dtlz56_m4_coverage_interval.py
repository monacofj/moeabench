# SPDX-License-Identifier: GPL-3.0-or-later
"""Research-only conservative squared coverage bounds for M4 objective boxes."""
from fractions import Fraction as F
from math import isqrt
from .dtlz56_rational_interval import _pi_rational_bounds
from .dtlz5_row10_exact_dominance import _trig_bounds


def sqrt_bounds(x, bits=48):
    """Enclose sqrt of a nonnegative rational by dyadic rationals."""
    x = F(x)
    if x < 0 or type(bits) is not int or bits < 1:
        raise ValueError("Invalid square-root enclosure")
    scale = 1 << bits
    n = isqrt((x.numerator * scale**2) // x.denominator)
    lo = F(n, scale)
    return lo, lo if lo*lo == x else F(n+1, scale)


def _mul(a, b):
    if min(*a, *b) < 0:
        raise ValueError("Expected nonnegative intervals")
    return a[0]*b[0], a[1]*b[1]


def _trig(lo, hi, sine, pi):
    # Inputs are exact multiples of pi in [0, 1/2].
    a = _trig_bounds(lo, pi, sine=sine)
    b = _trig_bounds(hi, pi, sine=sine)
    return (max(F(0), a[0] if sine else b[0]),
            min(F(1), b[1] if sine else a[1]))


def branch_box(r, c, side, *, bits=48, pi_terms=16):
    """Enclose a positive-g branch on a rectangle, including its closure."""
    rl, rh = map(F, r)
    cl, ch = map(F, c)
    if not (1 <= rl <= rh and 0 <= cl <= ch <= 1 and side in (0, 1)):
        raise ValueError("Invalid branch cell")
    pi = _pi_rational_bounds(pi_terms)
    tl, th = 1/(4*rh), 1/(4*rl)
    st = _trig(tl, th, True, pi)
    ct = _trig(tl, th, False, pi)
    q = (sqrt_bounds(max(F(0), rl**2-ch**2), bits)[0],
         sqrt_bounds(rh**2-cl**2, bits)[1])
    inner = _mul(q, st)
    a, b = _mul(inner, ct), _mul(inner, st)
    return (a, b, _mul(q, ct), (cl, ch)) if side == 0 else (b, a, _mul(q, ct), (cl, ch))


def curve_box(a, *, bits=48, pi_terms=16):
    """Enclose the g=0 curve for angle a*pi, 0<=a<=1/2."""
    lo, hi = map(F, a)
    if not 0 <= lo <= hi <= F(1, 2):
        raise ValueError("Invalid curve cell")
    pi = _pi_rational_bounds(pi_terms)
    co = _trig(lo, hi, False, pi)
    si = _trig(lo, hi, True, pi)
    half = _mul(co, (F(1, 2), F(1, 2)))
    return half, half, _mul(co, sqrt_bounds(F(1, 2), bits)), si


def distance_squared_bounds(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Incompatible boxes")
    lower = upper = F(0)
    for (al, ah), (bl, bh) in zip(a, b):
        al, ah, bl, bh = map(F, (al, ah, bl, bh))
        if al > ah or bl > bh:
            raise ValueError("Reversed interval")
        lower += max(F(0), al-bh, bl-ah)**2
        upper += max(abs(al-bh), abs(ah-bl))**2
    return lower, upper


def coverage_upper_squared(cells, selected):
    """Upper bound for a domain covered by cells, with enclosed GT vectors."""
    cells, selected = tuple(cells), tuple(selected)
    if not cells or not selected:
        raise ValueError("Empty domain or reference set")
    return max(min(distance_squared_bounds(b, a)[1] for a in selected) for b in cells)


def exclude_branch_cell(r, c, *, pi_terms=16):
    """Strict interval exclusion; retain ambiguous cells, including r=1."""
    rl, rh = map(F, r)
    cl, ch = map(F, c)
    if not (1 <= rl <= rh and 0 <= cl <= ch <= 1):
        raise ValueError("Invalid branch cell")
    pi = _pi_rational_bounds(pi_terms)
    sl, sh = _trig(1/(4*rh), 1/(4*rl), True, pi)
    # Domain requires c^2 + 4 sin(t)^4 (r^2-c^2) <= 1.
    # Both terms are nonnegative, so independent lower bounds are safe.
    return cl**2 + 4*sl**4*max(F(0), rl**2-ch**2) > 1


def uniform_cells(problem, k, grid, *, bits=48, pi_terms=16):
    """Cover the entire PF closure, conservatively retaining ambiguous cells."""
    if problem not in ("DTLZ5", "DTLZ6") or type(k) is not int or k < 1:
        raise ValueError("Invalid problem")
    if type(grid) is not int or grid < 1:
        raise ValueError("Invalid grid")
    cap = F(k, 4) if problem == "DTLZ5" else F(k)
    for i in range(grid):
        yield curve_box((F(i, 2*grid), F(i+1, 2*grid)), bits=bits, pi_terms=pi_terms)
        r = (1+cap*i/grid, 1+cap*(i+1)/grid)
        for j in range(grid):
            c = (F(j, grid), F(j+1, grid))
            if not exclude_branch_cell(r, c, pi_terms=pi_terms):
                for side in (0, 1):
                    yield branch_box(r, c, side, bits=bits, pi_terms=pi_terms)


def decision_box(decision, *, problem, k, pi_terms=16, root_bits=56):
    """Enclose the original objective image of a certified PF decision."""
    from .dtlz56_m4_exact_pf import classify_m4_decision
    from .dtlz56_dtlz6_radial_enclosure import rational_tenth_root_enclosure
    from .dtlz56_rational_interval import _as_exact_fraction
    x = tuple(_as_exact_fraction(v, name="decision") for v in decision)
    cert = classify_m4_decision(x, problem=problem, k=k,
                                pi_terms=pi_terms, root_bits=root_bits)
    if cert["conclusion"] != "globally_pf":
        raise ValueError("Decision not certified globally Pareto-optimal")
    if problem == "DTLZ5":
        gl = gh = sum(((v-F(1,2))**2 for v in x[3:]), F(0))
    else:
        roots = [rational_tenth_root_enclosure(v, bits=root_bits) for v in x[3:]]
        gl, gh = (sum((v[i] for v in roots), F(0)) for i in (0,1))
    pi = _pi_rational_bounds(pi_terms)
    a = (x[0]/2, x[0]/2)
    def angular(v):
        endpoints = [(1+2*g*v)/(4*(1+g)) for g in (gl,gh)]
        return min(endpoints), max(endpoints)
    b, c = angular(x[1]), angular(x[2])
    radial = (1+gl, 1+gh)
    ca = _mul(radial, _trig(*a, False, pi))
    cab = _mul(ca, _trig(*b, False, pi))
    return (_mul(cab, _trig(*c, False, pi)),
            _mul(cab, _trig(*c, True, pi)),
            _mul(ca, _trig(*b, True, pi)),
            _mul(radial, _trig(*a, True, pi)))


def certify_uniform_upper(decisions, *, problem, k, grid, bits=48, pi_terms=16):
    """Conservative squared coverage upper bound; no adequacy threshold."""
    selected = [decision_box(x, problem=problem, k=k, pi_terms=pi_terms)
                for x in decisions]
    return coverage_upper_squared(
        uniform_cells(problem, k, grid, bits=bits, pi_terms=pi_terms), selected)


def certify_adaptive_upper(decisions, *, problem, k, splits, bits=48, pi_terms=16):
    """Refine the worst certified cell; return squared upper bound and work count."""
    from heapq import heappush, heappop
    from itertools import count
    if problem not in ("DTLZ5", "DTLZ6") or type(k) is not int or k < 1:
        raise ValueError("Invalid problem")
    if type(splits) is not int or splits < 0:
        raise ValueError("Invalid split budget")
    selected = [decision_box(x, problem=problem, k=k, pi_terms=pi_terms)
                for x in decisions]
    if not selected:
        raise ValueError("Empty reference set")
    cap = F(k, 4) if problem == "DTLZ5" else F(k)
    heap, serial = [], count()
    def add(side, r, c=None, parent=None):
        if side is None:
            box = curve_box(r, bits=bits, pi_terms=pi_terms)
        else:
            if exclude_branch_cell(r, c, pi_terms=pi_terms):
                return
            box = branch_box(r, c, side, bits=bits, pi_terms=pi_terms)
        upper = min(distance_squared_bounds(box, a)[1] for a in selected)
        if parent is not None:
            upper = min(upper, parent)
        heappush(heap, (-upper, next(serial), side, r, c))
    add(None, (F(0), F(1,2)))
    for side in (0, 1):
        add(side, (F(1), 1+cap), (F(0), F(1)))
    for _ in range(splits):
        neg, _, side, r, c = heappop(heap)
        if side is None or (r[1]-r[0])/cap >= c[1]-c[0]:
            mid = (r[0]+r[1])/2
            add(side, (r[0], mid), c, -neg)
            add(side, (mid, r[1]), c, -neg)
        else:
            mid = (c[0]+c[1])/2
            add(side, r, (c[0], mid), -neg)
            add(side, r, (mid, c[1]), -neg)
    return {"upper_squared": -heap[0][0], "retained_cells": len(heap),
            "splits": splits}


def certify_witness_lower(decisions, witnesses, *, problem, k, pi_terms=16):
    """Lower bound on squared continuous covering radius from certified PF witnesses.

    Every witness is independently classified by decision_box. For each witness,
    the minimum of pairwise interval distance lower bounds is a lower bound
    on its distance to the finite reference; the maximum remains conservative.
    """
    selected = [decision_box(x, problem=problem, k=k, pi_terms=pi_terms)
                for x in decisions]
    if not selected:
        raise ValueError("Empty reference set")
    best = None
    for index, x in enumerate(witnesses):
        box = decision_box(x, problem=problem, k=k, pi_terms=pi_terms)
        lower = min(distance_squared_bounds(box, a)[0] for a in selected)
        if best is None or lower > best["lower_squared"]:
            best = {"lower_squared": lower, "witness_index": index,
                    "witness_decision": tuple(x)}
    if best is None:
        raise ValueError("Empty witness set")
    return best


def certify_packing_lower(witnesses, *, problem, k, n, pi_terms=16):
    """Return a squared lower bound on optimal n-center covering radius."""
    if n < 1:
        raise ValueError("n must be positive")
    boxes = [decision_box(x, problem=problem, k=k, pi_terms=pi_terms)
             for x in witnesses]
    if len(boxes) < n + 1:
        raise ValueError("Need at least n+1 witnesses")
    chosen = [0]
    remaining = set(range(1, len(boxes)))
    nearest = {}
    separation = None
    while len(chosen) < n + 1:
        last = chosen[-1]
        for j in remaining:
            d = distance_squared_bounds(boxes[last], boxes[j])[0]
            nearest[j] = min(nearest.get(j, d), d)
        j = max(remaining, key=lambda i: (nearest[i], -i))
        d = nearest[j]
        if d <= 0:
            raise ValueError("Insufficient provably distinct witnesses")
        separation = d if separation is None else min(separation, d)
        chosen.append(j)
        remaining.remove(j)
    return {"optimal_lower_squared": separation / 4,
            "separation_squared": separation, "witness_indices": chosen}


def certify_multistart_packing(witnesses, *, problem, k, n, pi_terms=16):
    """Maximize the certified greedy packing bound over every initial witness."""
    boxes = [decision_box(x, problem=problem, k=k, pi_terms=pi_terms)
             for x in witnesses]
    m = len(boxes)
    if n < 1 or m < n + 1:
        raise ValueError("Need positive n and at least n+1 witnesses")
    distances = [[0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i):
            distances[i][j] = distances[j][i] = distance_squared_bounds(boxes[i], boxes[j])[0]
    best = None
    for start in range(m):
        chosen = [start]
        remaining = set(range(m)) - {start}
        nearest = distances[start].copy()
        separation = None
        while len(chosen) < n + 1:
            j = max(remaining, key=lambda i: (nearest[i], -i))
            d = nearest[j]
            if d <= 0:
                break
            separation = d if separation is None else min(separation, d)
            chosen.append(j)
            remaining.remove(j)
            for i in remaining:
                nearest[i] = min(nearest[i], distances[j][i])
        if len(chosen) == n + 1 and (best is None or separation > best["separation_squared"]):
            best = {"optimal_lower_squared": separation / 4,
                    "separation_squared": separation, "witness_indices": chosen,
                    "start": start, "starts_evaluated": m}
    if best is None:
        raise ValueError("Insufficient provably distinct witnesses")
    return best


def certify_shortlist_packing(witnesses, *, problem, k, n, shortlist=8, pi_terms=16):
    """Heuristic multistart search; only exact replay contributes to certificate."""
    if n < 1 or len(witnesses) < n+1 or shortlist < 1:
        raise ValueError("Invalid packing budget")
    boxes = [decision_box(x, problem=problem, k=k, pi_terms=pi_terms)
             for x in witnesses]
    m = len(boxes)
    points = [tuple(float((lo+hi)/2) for lo,hi in b) for b in boxes]
    distances = [[sum((a-b)**2 for a,b in zip(p,q)) for q in points]
                 for p in points]
    candidates = []
    for start in range(m):
        chosen = [start]
        remaining = set(range(m)) - {start}
        nearest = distances[start].copy()
        score = float("inf")
        while len(chosen) < n+1:
            j = max(remaining, key=lambda i: (nearest[i], -i))
            score = min(score, nearest[j])
            chosen.append(j)
            remaining.remove(j)
            for i in remaining:
                nearest[i] = min(nearest[i], distances[j][i])
        candidates.append((score, start, tuple(chosen)))
    baseline = certify_packing_lower(witnesses, problem=problem,k=k,n=n,pi_terms=pi_terms)
    best = dict(baseline, start=0, starts_evaluated=m, shortlist=shortlist)
    seen = set()
    for _, start, ids in sorted(candidates, key=lambda c: (-c[0], c[1])):
        key = tuple(sorted(ids))
        if key in seen:
            continue
        seen.add(key)
        sep = min(distance_squared_bounds(boxes[i],boxes[j])[0]
                  for pos,i in enumerate(ids) for j in ids[pos+1:])
        if sep > best["separation_squared"]:
            best.update(optimal_lower_squared=sep/4,separation_squared=sep,
                        witness_indices=list(ids),start=start)
        if len(seen) >= shortlist:
            break
    best["shortlist_replayed"] = len(seen)
    return best
