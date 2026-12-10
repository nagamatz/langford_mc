"""Parallel-tempering MCMC core for Langford counting (thermodynamic integration).

State C is a length-2n multiset permutation; the energy E is the number of
distance-constraint violations. One run drives K+1 replicas on a power-law
temperature ladder, accumulates the post-burn-in mean energy per replica, and
estimates ln L(n) by integrating <E> over beta (Simpson, with trapezoidal kept
for cross-validation).

The njit RNG is seeded from inside an njit function (_seed_numba_rng): numba's
nopython np.random state is independent of the Python-level NumPy state, so a
plain np.random.seed() from Python does not fix the kernel RNG. Seeding inside
njit makes a fixed seed reproducible.

Dependencies: numpy, numba.
"""

from __future__ import annotations

import math
import os
import random as pyrand

import numpy as np
from numba import njit

from ..langford import make_beta_ladder

# ============================================================
# Numba JIT kernels
# ============================================================


@njit(cache=True)
def _seed_numba_rng(seed):
    """Seed numba's internal njit RNG.

    numba's nopython np.random is independent of the Python-level NumPy state,
    so calling np.random.seed() from pure Python does not fix the kernel RNG.
    Seeding from inside njit does. The MCMC algorithm is unchanged; only the
    seed path is made deterministic.
    """
    np.random.seed(seed)


@njit(cache=True)
def mcmc_local_nb(seq, positions, E, beta, n, n_steps):
    """Run local MCMC for n_steps. seq, positions are mutated in place; returns final E."""
    L = 2 * n
    for _ in range(n_steps):
        i = np.random.randint(L)
        j = np.random.randint(L)
        if i == j:
            continue
        a = seq[i]
        b = seq[j]
        if a == b:
            continue
        pa0 = positions[a, 0]
        pa1 = positions[a, 1]
        pb0 = positions[b, 0]
        pb1 = positions[b, 1]
        gap_a_old = pa1 - pa0
        gap_b_old = pb1 - pb0
        e_a_old = 0 if gap_a_old == a + 1 else 1
        e_b_old = 0 if gap_b_old == b + 1 else 1
        if pa0 == i:
            na0 = pa1
            na1 = j
        else:
            na0 = pa0
            na1 = j
        if na0 > na1:
            tmp = na0
            na0 = na1
            na1 = tmp
        if pb0 == j:
            nb0 = pb1
            nb1 = i
        else:
            nb0 = pb0
            nb1 = i
        if nb0 > nb1:
            tmp = nb0
            nb0 = nb1
            nb1 = tmp
        e_a_new = 0 if (na1 - na0) == a + 1 else 1
        e_b_new = 0 if (nb1 - nb0) == b + 1 else 1
        dE = (e_a_new + e_b_new) - (e_a_old + e_b_old)
        if dE <= 0 or np.random.random() < math.exp(-beta * dE):
            seq[i] = b
            seq[j] = a
            positions[a, 0] = na0
            positions[a, 1] = na1
            positions[b, 0] = nb0
            positions[b, 1] = nb1
            E += dE
    return E


@njit(cache=True)
def pt_sweep_nb(
    seqs,
    positions_all,
    E_arr,
    betas,
    n,
    n_local,
    sample_flag,
    sum_E,
    sum_E2,
    swap_accept,
    swap_attempt,
):
    """One sweep: local MCMC on every replica + adjacent swaps + sample accumulation."""
    n_replicas = len(betas)
    K = n_replicas - 1
    for k in range(n_replicas):
        E_arr[k] = mcmc_local_nb(
            seqs[k], positions_all[k], E_arr[k], betas[k], n, n_local
        )
    for k in range(K):
        Ek = E_arr[k]
        Ekp = E_arr[k + 1]
        dU = (betas[k + 1] - betas[k]) * (Ek - Ekp)
        swap_attempt[k] += 1
        do_swap = False
        if dU <= 0:
            do_swap = True
        elif np.random.random() < math.exp(-dU):
            do_swap = True
        if do_swap:
            swap_accept[k] += 1
            for p in range(2 * n):
                tmp = seqs[k, p]
                seqs[k, p] = seqs[k + 1, p]
                seqs[k + 1, p] = tmp
            for v in range(n + 1):
                tmp = positions_all[k, v, 0]
                positions_all[k, v, 0] = positions_all[k + 1, v, 0]
                positions_all[k + 1, v, 0] = tmp
                tmp = positions_all[k, v, 1]
                positions_all[k, v, 1] = positions_all[k + 1, v, 1]
                positions_all[k + 1, v, 1] = tmp
            tmp_E = E_arr[k]
            E_arr[k] = E_arr[k + 1]
            E_arr[k + 1] = tmp_E
    if sample_flag:
        for k in range(n_replicas):
            ek = float(E_arr[k])
            sum_E[k] += ek
            sum_E2[k] += ek * ek


# ============================================================
# Initialization / ladder
# ============================================================


def initial_state_np(n, rng):
    """Generate a random initial state."""
    arr = []
    for v in range(1, n + 1):
        arr.append(v)
        arr.append(v)
    rng.shuffle(arr)
    seq = np.array(arr, dtype=np.int32)
    positions = np.zeros((n + 1, 2), dtype=np.int32)
    pos_seen = [None] * (n + 1)
    for idx in range(2 * n):
        v = int(seq[idx])
        if pos_seen[v] is None:
            pos_seen[v] = idx
        else:
            positions[v, 0] = pos_seen[v]
            positions[v, 1] = idx
    E = 0
    for v in range(1, n + 1):
        if positions[v, 1] - positions[v, 0] != v + 1:
            E += 1
    return seq, positions, E


def make_temperature_ladder(K, beta_max, power=1.5):
    return make_beta_ladder(K + 1, beta_max, power)


# ============================================================
# Thermodynamic integration / known log Z
# ============================================================


def thermodynamic_integration(betas, avg_E):
    """Trapezoidal integral of <E>_beta over beta in [0, beta_max].

    Kept for cross-validation; the trapezoidal rule under-resolves the
    low-temperature curvature and biases the estimate downward, so Simpson is
    the primary estimator.
    """
    integral = 0.0
    for k in range(len(betas) - 1):
        integral += 0.5 * (betas[k + 1] - betas[k]) * (avg_E[k] + avg_E[k + 1])
    return integral


def log_Z0(n):
    return math.lgamma(2 * n + 1) - n * math.log(2)


def estimate_log_L_trapezoidal(n, betas, avg_E):
    """log L(n) = log Z(0) - integral of <E> dbeta - log 2 (trapezoidal)."""
    integral = thermodynamic_integration(betas, avg_E)
    log_2L = log_Z0(n) - integral
    return log_2L - math.log(2)


def simpson_integration(betas, avg_E):
    """Uneven-spacing Simpson (piecewise quadratic) integral of <E>_beta over beta.

    Each adjacent triple (b_i, b_{i+1}, b_{i+2}) is interpolated by a quadratic
    whose closed-form integral is added. With an odd number of intervals the
    final segment is handled by the trapezoidal rule.

    Error order: trapezoidal is O(h^2), Simpson O(h^4) for even spacing; even
    with uneven spacing the low-order error is one to two orders of magnitude
    smaller than trapezoidal.
    """
    betas = np.asarray(betas, dtype=np.float64)
    vals = np.asarray(avg_E, dtype=np.float64)
    n_pts = len(betas)
    if n_pts < 3:
        return thermodynamic_integration(betas, vals)
    s = 0.0
    i = 0
    while i + 2 < n_pts:
        b0, b1, b2 = betas[i], betas[i + 1], betas[i + 2]
        f0, f1, f2 = vals[i], vals[i + 1], vals[i + 2]
        h1 = b1 - b0
        h2 = b2 - b1
        h = h1 + h2
        s += (h / 6.0) * (
            (2.0 - h2 / h1) * f0 + (h * h / (h1 * h2)) * f1 + (2.0 - h1 / h2) * f2
        )
        i += 2
    # leftover trapezoidal segment (one segment remains for an odd interval count)
    if i + 1 < n_pts:
        s += 0.5 * (betas[i + 1] - betas[i]) * (vals[i] + vals[i + 1])
    return float(s)


def estimate_log_L_simpson(n, betas, avg_E):
    """log L(n) = log Z(0) - Simpson integral of <E> dbeta - log 2 (primary estimator)."""
    integral = simpson_integration(betas, avg_E)
    log_2L = log_Z0(n) - integral
    return log_2L - math.log(2)


# ============================================================
# Single PT run (with optional raw E-sample saving)
# ============================================================


def pt_run_with_samples(
    n,
    K,
    n_sweeps,
    beta_max,
    n_local_per_sweep,
    burn_in_frac,
    seed,
    ladder_power=1.5,
    thinning=10,
    save_samples=True,
):
    """Run PT once; optionally return the raw E samples.

    Returns a dict with:
        betas:         (K+1,) ndarray
        avg_E:         (K+1,) ndarray         post-burn-in mean energy
        var_E:         (K+1,) ndarray
        accept_rate:   (K,)   ndarray
        E_samples:     (K+1, n_thinned) int32 ndarray (None if save_samples=False)
        log_L_trap:    float                  trapezoidal estimate
        log_L_simp:    float                  Simpson estimate (primary)
        n_thinned:     int
        n_avg_samples: int                    number of sweeps used for avg_E
        thinning:      int
        burn_in:       int

    Notes:
        n_thinned = floor((n_sweeps - burn_in) / thinning).
        E_samples[k, i] is the i-th post-burn-in thinned sample at temperature k.
    """
    pyrng = pyrand.Random(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    _seed_numba_rng(seed & 0xFFFFFFFF)  # seed the njit RNG deterministically too

    betas = make_temperature_ladder(K, beta_max, ladder_power)
    n_replicas = K + 1

    seqs = np.zeros((n_replicas, 2 * n), dtype=np.int32)
    positions_all = np.zeros((n_replicas, n + 1, 2), dtype=np.int32)
    E_arr = np.zeros(n_replicas, dtype=np.int32)
    for k in range(n_replicas):
        sub_rng = pyrand.Random(pyrng.randrange(2**31))
        seq, pos, E = initial_state_np(n, sub_rng)
        seqs[k] = seq
        positions_all[k] = pos
        E_arr[k] = E

    sum_E = np.zeros(n_replicas, dtype=np.float64)
    sum_E2 = np.zeros(n_replicas, dtype=np.float64)
    swap_accept = np.zeros(K, dtype=np.int64)
    swap_attempt = np.zeros(K, dtype=np.int64)
    burn_in = int(n_sweeps * burn_in_frac)

    n_post_burn = n_sweeps - burn_in
    n_thinned = n_post_burn // thinning if save_samples else 0
    if save_samples and n_thinned > 0:
        E_samples = np.zeros((n_replicas, n_thinned), dtype=np.int32)
    else:
        E_samples = None

    sample_idx = 0
    n_avg_samples = 0
    for sweep in range(n_sweeps):
        sample_flag = 1 if sweep >= burn_in else 0
        pt_sweep_nb(
            seqs,
            positions_all,
            E_arr,
            betas,
            n,
            n_local_per_sweep,
            sample_flag,
            sum_E,
            sum_E2,
            swap_accept,
            swap_attempt,
        )
        if sample_flag:
            n_avg_samples += 1
            if (
                save_samples
                and (sweep - burn_in) % thinning == 0
                and sample_idx < n_thinned
            ):
                for k in range(n_replicas):
                    E_samples[k, sample_idx] = E_arr[k]
                sample_idx += 1

    if n_avg_samples == 0:
        avg_E = np.full(n_replicas, np.nan)
        var_E = np.full(n_replicas, np.nan)
    else:
        avg_E = sum_E / n_avg_samples
        var_E = sum_E2 / n_avg_samples - avg_E**2
    accept_rate = swap_accept.astype(np.float64) / np.maximum(
        swap_attempt.astype(np.float64), 1.0
    )

    log_L_trap = estimate_log_L_trapezoidal(n, betas.tolist(), avg_E.tolist())
    log_L_simp = estimate_log_L_simpson(n, betas, avg_E)

    return {
        "betas": betas,
        "avg_E": avg_E,
        "var_E": var_E,
        "accept_rate": accept_rate,
        "E_samples": E_samples,
        "log_L_trap": log_L_trap,
        "log_L_simp": log_L_simp,
        "n_thinned": int(sample_idx),
        "n_avg_samples": int(n_avg_samples),
        "thinning": int(thinning),
        "burn_in": int(burn_in),
    }


def save_raw_samples(out_path, result, meta):
    """Save the raw E samples and metadata to a compressed .npz file.

    Parameters
    ----------
    out_path : str   destination (.npz)
    result   : dict  return value of pt_run_with_samples
    meta     : dict  identifiers {n, K, n_sweeps, beta_max, seed, run_seed, ...}
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if result["E_samples"] is None:
        raise ValueError("E_samples is None. Re-run with save_samples=True.")
    np.savez_compressed(
        out_path,
        E_samples=result["E_samples"],
        betas=result["betas"],
        avg_E=result["avg_E"],
        var_E=result["var_E"],
        accept_rate=result["accept_rate"],
        log_L_trap=np.float64(result["log_L_trap"]),
        log_L_simp=np.float64(result["log_L_simp"]),
        thinning=np.int32(result["thinning"]),
        n_avg_samples=np.int32(result["n_avg_samples"]),
        n_thinned=np.int32(result["n_thinned"]),
        burn_in=np.int32(result["burn_in"]),
        n=np.int32(meta["n"]),
        K=np.int32(meta["K"]),
        n_sweeps=np.int32(meta["n_sweeps"]),
        seed=np.int64(meta["seed"]),
        run_seed=np.int64(meta.get("run_seed", meta["seed"])),
    )
