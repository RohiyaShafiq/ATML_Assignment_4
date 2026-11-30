"""Constrained allocation solvers (pure numpy).

Sparsity (P3)
-------------
Loss model per allocation unit l (an individual projection):  Delta_l(s) ~= a_l * s^p   (p > 1, convex).
Minimise  sum_l a_l s_l^p   s.t.  sum_l n_l s_l = Z (exact zero budget),  s_min <= s_l <= s_max.
KKT: s_l = clip( (lambda n_l / (p a_l))^(1/(p-1)), s_min, s_max ); lambda found by bisection.
Heavy-weight, low-sensitivity units (big MLP matrices) are pruned harder; p -> infinity recovers uniform sparsity.
The continuous solution is converted to integers: z_l = floor(n_l s_l), the missing weights go to the largest
fractional remainders, so that sum z_l == Z *exactly*.  Inside a matrix z_l zeros are distributed per output row:
every row gets q = z_l // d_out zeros and r = z_l % d_out rows get one more.

Bits (Q3)
---------
Multiple-choice knapsack: pick one bit width per unit minimising sum of Delta_l(b_l) s.t. sum bytes_l(b_l) <= budget.
Solved by Lagrangian/convex-hull greedy followed by a feasible single-upgrade fill (exact optimum is NP-hard in
general but the greedy is within one item of the LP bound).
"""
from __future__ import annotations

import heapq
import math

import numpy as np


# ---------------------------------------------------------------------------------------------
def uniform_zero_count(d_out, d_in, s):
    """Zeros produced by the P1/P2 convention: round(s * d_in) per output row."""
    return d_out * int(round(s * d_in))


def zero_budget(shapes, s):
    return sum(uniform_zero_count(do, di, s) for do, di in shapes)


def _solve_lambda(a, n, p, lo, hi, Z):
    def total(lam):
        s = np.clip((lam * n / (p * a)) ** (1.0 / (p - 1.0)), lo, hi)
        return float((n * s).sum()), s
    lo_l, hi_l = -80.0, 80.0           # log10(lambda)
    for _ in range(200):
        mid = 0.5 * (lo_l + hi_l)
        t, _ = total(10.0 ** mid)
        if t < Z:
            lo_l = mid
        else:
            hi_l = mid
    return total(10.0 ** (0.5 * (lo_l + hi_l)))[1]


def allocate_sparsity(a, shapes, Z, p, lo=0.10, hi=0.85):
    """a: sensitivity per unit (>0). shapes: [(d_out, d_in)]. Z: exact total number of zeros.

    Returns dict(z=int array, q=int array, r=int array, s_cont=float array, s_eff=float array).
    """
    a = np.asarray(a, dtype=np.float64)
    assert (a > 0).all() and p > 1
    a = a / a.mean()
    d_out = np.array([s[0] for s in shapes], dtype=np.int64)
    d_in = np.array([s[1] for s in shapes], dtype=np.int64)
    n = (d_out * d_in).astype(np.float64)
    if not (lo * n.sum() - 1 <= Z <= hi * n.sum() + 1):
        raise ValueError("infeasible sparsity budget for given bounds")
    s = _solve_lambda(a, n, p, lo, hi, Z)
    z_cont = n * s
    # rescale tiny residual so that sum == Z in the continuous domain (bisection tolerance)
    z_cont *= Z / z_cont.sum()
    z_lo = np.ceil(lo * n - 1e-9).astype(np.int64)
    z_hi = np.floor(hi * n + 1e-9).astype(np.int64)
    z = np.clip(np.floor(z_cont).astype(np.int64), z_lo, z_hi)
    # integer repair: hit the budget exactly while respecting integer bounds; largest fractional remainder first
    diff = int(Z - z.sum())
    guard = 0
    while diff != 0:
        guard += 1
        assert guard < 10000, "could not satisfy exact zero budget within bounds"
        if diff > 0:
            cand = [i for i in np.argsort(-(z_cont - z)) if z[i] < z_hi[i]]
            step = 1
        else:
            cand = [i for i in np.argsort(z_cont - z) if z[i] > z_lo[i]]
            step = -1
        for i in cand[:abs(diff)]:
            z[i] += step
        diff = int(Z - z.sum())
    assert z.sum() == Z and (z >= z_lo).all() and (z <= z_hi).all()
    q = z // d_out
    r = z % d_out
    return {"z": z, "q": q, "r": r, "s_cont": s, "s_eff": z / n}


# ---------------------------------------------------------------------------------------------
def _hull(points):
    """Lower convex envelope of (bytes, delta) points sorted by bytes. Returns list of indices."""
    idx = sorted(range(len(points)), key=lambda i: points[i][0])
    h = []
    for i in idx:
        while len(h) >= 2:
            (x1, y1), (x2, y2), (x3, y3) = points[h[-2]], points[h[-1]], points[i]
            if (y2 - y1) * (x3 - x2) >= (y3 - y2) * (x2 - x1):   # h[-1] lies on/above the chord -> drop
                h.pop()
            else:
                break
        h.append(i)
    return h


def make_monotone(delta_row):
    """delta_row ordered by increasing bits; enforce non-increasing (more bits never hurts)."""
    out = list(delta_row)
    for j in range(len(out) - 2, -1, -1):
        out[j] = max(out[j], out[j + 1])
    return out


def allocate_bits(delta, nbytes, budget, bits):
    """delta[l][j] and nbytes[l][j] for bit option j (bits[j] ascending). Returns chosen index per unit."""
    L = len(delta)
    delta = [make_monotone(d) for d in delta]
    choice = [0] * L
    used = sum(nbytes[l][0] for l in range(L))
    if used > budget:
        raise ValueError(f"even all-{bits[0]}-bit exceeds the budget ({used} > {budget})")
    # phase 1: convex-hull greedy
    hulls = [_hull([(nbytes[l][j], delta[l][j]) for j in range(len(bits))]) for l in range(L)]
    pos = [0] * L
    heap = []

    def push(l):
        if pos[l] + 1 < len(hulls[l]):
            a, b = hulls[l][pos[l]], hulls[l][pos[l] + 1]
            db = nbytes[l][b] - nbytes[l][a]
            gain = delta[l][a] - delta[l][b]
            heapq.heappush(heap, (-gain / db, l, b, db))

    for l in range(L):
        push(l)
    while heap:
        negrate, l, b, db = heapq.heappop(heap)
        if used + db <= budget:
            used += db
            choice[l] = b
            pos[l] += 1
            push(l)
    # phase 2: best feasible single upgrade, repeated
    while True:
        best = None
        for l in range(L):
            for j in range(choice[l] + 1, len(bits)):
                db = nbytes[l][j] - nbytes[l][choice[l]]
                gain = delta[l][choice[l]] - delta[l][j]
                if gain > 0 and used + db <= budget:
                    rate = gain / max(db, 1)
                    if best is None or rate > best[0]:
                        best = (rate, l, j, db)
        if best is None:
            break
        _, l, j, db = best
        used += db
        choice[l] = j
    return choice, used
