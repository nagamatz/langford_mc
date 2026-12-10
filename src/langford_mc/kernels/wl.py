"""Chained windowed Wang-Landau estimator for the Langford count L(n).

Each walker chains seeds from high energy to low energy to enter every window.
The density of states g(E) is reconstructed window by window and stitched
low -> high, anchored by sum_E g(E) = (2n)!/2^n, giving ln L(n) = g[0] - ln 2.

A walker is rejected (returns NaN, dropped by the aggregator) when:
  (i)   any window hits max_steps without converging,
  (ii)  any stitch has overlap < 2 bins,
  (iii) the physical bound ell(n) is outside [0.4, 1.0].
"""

import math

import numpy as np
from numba import njit

from ..langford import ell_of  # noqa: F401 — re-exported for callers


@njit(cache=True)
def _viol(v, p, q):
    d = p - q
    if d < 0:
        d = -d
    return 0 if d == (v + 2) else 1


@njit(cache=True)
def _energy(val, n):
    seen = np.zeros(n, np.int64)
    p0 = np.full(n, -1, np.int64)
    p1 = np.full(n, -1, np.int64)
    for p in range(2 * n):
        v = val[p]
        if seen[v] == 0:
            p0[v] = p
            seen[v] = 1
        else:
            p1[v] = p
    E = 0
    for v in range(n):
        E += _viol(v, p0[v], p1[v])
    return E


@njit(cache=True)
def _init_config(n, seed):
    np.random.seed(seed)
    L2 = 2 * n
    val = np.empty(L2, np.int64)
    for v in range(n):
        val[2 * v] = v
        val[2 * v + 1] = v
    for i in range(L2 - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        t = val[i]
        val[i] = val[j]
        val[j] = t
    other = np.empty(L2, np.int64)
    fp = np.full(n, -1, np.int64)
    for p in range(L2):
        v = val[p]
        if fp[v] == -1:
            fp[v] = p
        else:
            other[p] = fp[v]
            other[fp[v]] = p
    return val, other


@njit(cache=True)
def _swap(val, other, i, j):
    vi = val[i]
    vj = val[j]
    oi = other[i]
    oj = other[j]
    val[i] = vj
    val[j] = vi
    other[j] = oi
    other[oi] = j
    other[i] = oj
    other[oj] = i


@njit(cache=True)
def _descend(val, other, n, E, hi, budget):
    L2 = 2 * n
    for s in range(budget):
        if E <= hi:
            break
        beta = 1.0 + 8.0 * s / (budget if budget > 0 else 1)
        i = np.random.randint(0, L2)
        j = np.random.randint(0, L2)
        vi = val[i]
        vj = val[j]
        if vi == vj:
            continue
        oi = other[i]
        oj = other[j]
        dE = (_viol(vi, j, oi) + _viol(vj, i, oj)) - (
            _viol(vi, i, oi) + _viol(vj, j, oj)
        )
        if dE <= 0 or np.random.random() < math.exp(-beta * dE):
            _swap(val, other, i, j)
            E += dE
    return E


@njit(cache=True)
def _chained(
    n, seed, wlo, whi, nwin, flat_frac, check_sweeps, lnf_final, dbudget, max_steps
):
    """High-to-low chained-seed reflective WL. Returns (lng_all, vis_all, visits0, enter_fail, incomplete)."""
    np.random.seed(seed)
    L2 = 2 * n
    nbins = n + 1
    val, other = _init_config(n, seed + 1)
    E = _energy(val, n)
    lng_all = np.zeros((nwin, nbins))
    vis_all = np.zeros((nwin, nbins), np.int64)
    visits0 = 0
    enter_fail = 0
    incomplete = 0
    for wk in range(nwin - 1, -1, -1):
        lo = wlo[wk]
        hi = whi[wk]
        E = _descend(val, other, n, E, hi, dbudget)
        tr = 0
        while E > hi and tr < 6:
            E = _descend(val, other, n, E, hi, dbudget)
            tr += 1
        if E > hi:
            enter_fail += 1
            continue
        lng = lng_all[wk]
        H = np.zeros(nbins)
        vis = vis_all[wk]
        lnf = 1.0
        steps = 0
        converged = 0
        while True:
            for _ in range(check_sweeps * L2):
                steps += 1
                i = np.random.randint(0, L2)
                j = np.random.randint(0, L2)
                vi = val[i]
                vj = val[j]
                if vi != vj:
                    oi = other[i]
                    oj = other[j]
                    Enew = E + (
                        (_viol(vi, j, oi) + _viol(vj, i, oj))
                        - (_viol(vi, i, oi) + _viol(vj, j, oj))
                    )
                    if Enew < lo or Enew > hi:
                        pass
                    else:
                        acc = False
                        if lng[E] >= lng[Enew]:
                            acc = True
                        elif np.random.random() < math.exp(lng[E] - lng[Enew]):
                            acc = True
                        if acc:
                            _swap(val, other, i, j)
                            E = Enew
                lng[E] += lnf
                H[E] += 1.0
                vis[E] = 1
                if E == 0:
                    visits0 += 1
            s = 0.0
            cnt = 0
            hmin = 1e300
            for b in range(lo, hi + 1):
                if vis[b] == 1:
                    s += H[b]
                    cnt += 1
                    if H[b] < hmin:
                        hmin = H[b]
            if cnt > 0 and hmin >= flat_frac * (s / cnt):
                lnf *= 0.5
                for b in range(nbins):
                    H[b] = 0.0
                if lnf <= lnf_final:
                    converged = 1
                    break
            if steps >= max_steps:
                break
        if converged == 0:
            incomplete += 1
    return lng_all, vis_all, visits0, enter_fail, incomplete


def make_windows(n, width=12, overlap=4):
    step = width - overlap
    wins = []
    lo = 0
    while True:
        hi = min(lo + width - 1, n)
        wins.append((lo, hi))
        if hi >= n:
            break
        lo += step
    return wins


def walker_lnL(
    n,
    seed,
    width=12,
    overlap=4,
    flat_frac=0.90,
    check_sweeps=300,
    lnf_final=1e-7,
    descend_budget=None,
    max_steps=4_000_000_000,
):
    """One walker (chained windows + validity checks). ln_L=nan if invalid. Returns (ln_L, visits0, windows)."""
    if descend_budget is None:
        descend_budget = 500 * (2 * n)
    wins = make_windows(n, width, overlap)
    nwin = len(wins)
    nbins = n + 1
    wlo = np.array([w[0] for w in wins], np.int64)
    whi = np.array([w[1] for w in wins], np.int64)
    lng_all, vis_all, v0, enter_fail, incomplete = _chained(
        n,
        seed,
        wlo,
        whi,
        nwin,
        flat_frac,
        check_sweeps,
        lnf_final,
        descend_budget,
        max_steps,
    )
    if (
        enter_fail > 0 or incomplete > 0
    ):  # (i) window entry failure / non-convergence -> invalid
        return float("nan"), v0, wins
    # stitch low -> high (anchored on the lowest window scale)
    g = np.full(nbins, -np.inf)
    lo0, hi0 = wins[0]
    for b in range(lo0, hi0 + 1):
        if vis_all[0, b] == 1:
            g[b] = lng_all[0, b]
    min_overlap = 10**9
    for k in range(1, nwin):
        lo, hi = wins[k]
        ov = [b for b in range(lo, hi + 1) if vis_all[k, b] == 1 and np.isfinite(g[b])]
        if len(ov) < min_overlap:
            min_overlap = len(ov)
        c = (
            float(np.mean(np.array([g[b] - lng_all[k, b] for b in ov])))
            if len(ov) > 0
            else 0.0
        )
        for b in range(lo, hi + 1):
            if vis_all[k, b] == 1 and not np.isfinite(g[b]):
                g[b] = lng_all[k, b] + c
    if min_overlap < 2 or not np.isfinite(g[0]):  # (ii) weak stitch -> invalid
        return float("nan"), v0, wins
    mask = np.isfinite(g)
    m = np.max(g[mask])
    lse = m + math.log(float(np.sum(np.exp(g[mask] - m))))
    ln_total = math.lgamma(2 * n + 1) - n * math.log(2.0)
    g = g + (ln_total - lse)
    ln_L = g[0] - math.log(2.0)
    ell = (math.lgamma(n + 1) - ln_L) / n
    if not (0.4 <= ell <= 1.0):  # (iii) outside the physical bound -> invalid
        return float("nan"), v0, wins
    return ln_L, v0, wins
