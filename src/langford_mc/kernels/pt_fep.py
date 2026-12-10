"""Numba MCMC + forward-exponential-perturbation (FEP) estimator for ln L(n).

State C holds the n pair start positions (pair k has separation k+2 for the
Langford problem); the energy E is the number of empty bins. One run drives M
replicas on a power-law temperature ladder and estimates ln L(n) by the FEP
product of adjacent-temperature ratios plus an implicit beta=inf factor
P(E=0) at the top temperature.

Estimator outline:
  for each sweep:
      for each replica k:
          local MCMC: pick a pair, propose a uniform new start, Metropolis on
          the empty-bin count
      if past burn-in:
          for each adjacent pair (k, k+1):
              fep_sum[k] += exp(-(beta_{k+1} - beta_k) * E_arr[k])
          if E_arr[M-1] == 0: p_zero_sum += 1     # implicit beta=inf factor
      adjacent replica swap (Metropolis)

  log L(n) = log Z(0) - log 2 + sum_k log(fep_sum[k] / N_post)
                                + log(p_zero_sum / N_post)

Notes:
  - The state space is Langford-specific (separation = k+2 for 0-indexed pair k).
  - The 1/2 factor is the reflection symmetry.
  - The ladder is power-law (default power 1.5).
  - Acceptance target is >= 0.5; raising M restores it.

The njit RNG is seeded from inside njit (_seed_numba_rng); init_state_langford
also uses the njit RNG, so seeding before the initialization loop makes both the
initial configuration and the MCMC reproducible.

Dependencies: numpy, numba.
"""

from __future__ import annotations

import math
import os

import numpy as np
from numba import njit

from ..langford import make_beta_ladder

# ============================================================
# Numba MCMC kernels
# ============================================================


@njit(cache=True)
def _seed_numba_rng(seed):
    """Seed numba's internal njit RNG.

    numba's nopython np.random is independent of the Python-level NumPy state,
    so calling np.random.seed() from pure Python does not fix the kernel or
    initialization RNG. Seeding from inside njit does. The MCMC algorithm is
    unchanged; only the seed path is made deterministic.
    """
    np.random.seed(seed)


@njit(cache=True)
def mcmc_local_assarpour(C, bin_cnt, sep, E, beta, n, n_steps):
    """Local Metropolis MCMC for Assarpour state.

    Pick pair k uniformly, propose new starting position uniformly in
    [0, 2n - sep_k - 1], accept with min(1, exp(-β ΔE)) where ΔE is the
    change in empty-bin count.

    In-place mutates C, bin_cnt; returns updated E.
    """
    L = 2 * n
    for _ in range(n_steps):
        k = np.random.randint(n)
        s = sep[k]
        new_start = np.random.randint(L - s)
        old_start = C[k]
        if new_start == old_start:
            continue
        old_p1 = old_start
        old_p2 = old_start + s
        new_p1 = new_start
        new_p2 = new_start + s

        # Apply change to bin_cnt step-by-step, accumulating dE in empty count.
        # Remove old (each placement: cnt -=1; if cnt was 1, bin becomes empty -> dE+=1)
        dE = 0
        c = bin_cnt[old_p1]
        bin_cnt[old_p1] = c - 1
        if c == 1:
            dE += 1
        c = bin_cnt[old_p2]
        bin_cnt[old_p2] = c - 1
        if c == 1:
            dE += 1
        # Add new (each placement: cnt += 1; if cnt was 0, bin becomes occupied -> dE-=1)
        c = bin_cnt[new_p1]
        bin_cnt[new_p1] = c + 1
        if c == 0:
            dE -= 1
        c = bin_cnt[new_p2]
        bin_cnt[new_p2] = c + 1
        if c == 0:
            dE -= 1

        accept = False
        if dE <= 0:
            accept = True
        elif np.random.random() < math.exp(-beta * dE):
            accept = True
        if accept:
            C[k] = new_start
            E += dE
        else:
            # Revert bin_cnt changes (any order; we use reverse).
            bin_cnt[new_p2] -= 1
            bin_cnt[new_p1] -= 1
            bin_cnt[old_p2] += 1
            bin_cnt[old_p1] += 1
    return E


@njit(cache=True)
def pt_sweep_assarpour(
    C_all,
    bin_cnt_all,
    E_arr,
    sep,
    betas,
    n,
    n_local,
    sample_flag,
    fep_sum,
    p_zero_sum,
    swap_accept,
    swap_attempt,
):
    """One PT sweep: local MCMC per replica + FEP accumulation + adjacent swap.

    Mutates: C_all, bin_cnt_all, E_arr, fep_sum, p_zero_sum, swap_accept/attempt.
    """
    M = len(betas)
    L = 2 * n
    # 1. Local MCMC at each temperature
    for k in range(M):
        E_arr[k] = mcmc_local_assarpour(
            C_all[k], bin_cnt_all[k], sep, E_arr[k], betas[k], n, n_local
        )
    # 2. FEP accumulation
    if sample_flag:
        for k in range(M - 1):
            db = betas[k + 1] - betas[k]
            fep_sum[k] += math.exp(-db * E_arr[k])
        # implicit β_M = ∞ ratio: count fraction of samples with E=0 at top T
        if E_arr[M - 1] == 0:
            p_zero_sum[0] += 1.0
    # 3. Adjacent replica swap (Metropolis)
    for k in range(M - 1):
        dU = (betas[k + 1] - betas[k]) * (E_arr[k] - E_arr[k + 1])
        swap_attempt[k] += 1
        do_swap = False
        if dU <= 0:
            do_swap = True
        elif np.random.random() < math.exp(-dU):
            do_swap = True
        if do_swap:
            swap_accept[k] += 1
            for ki in range(n):
                tmp = C_all[k, ki]
                C_all[k, ki] = C_all[k + 1, ki]
                C_all[k + 1, ki] = tmp
            for b in range(L):
                tmp = bin_cnt_all[k, b]
                bin_cnt_all[k, b] = bin_cnt_all[k + 1, b]
                bin_cnt_all[k + 1, b] = tmp
            tmp_E = E_arr[k]
            E_arr[k] = E_arr[k + 1]
            E_arr[k + 1] = tmp_E


# ============================================================
# Initialization
# ============================================================


@njit(cache=True)
def init_state_langford(n, sep_init=None):
    """Generate random configuration C, compute bin_cnt and E.

    Uses np.random (seed must be set externally via np.random.seed).
    """
    L = 2 * n
    C = np.zeros(n, dtype=np.int32)
    bin_cnt = np.zeros(L, dtype=np.int32)
    sep = np.zeros(n, dtype=np.int32)
    for k in range(n):
        sep[k] = k + 2  # Langford: pair k (0-indexed) has separation k+2
        C[k] = np.random.randint(L - sep[k])
        bin_cnt[C[k]] += 1
        bin_cnt[C[k] + sep[k]] += 1
    E = 0
    for b in range(L):
        if bin_cnt[b] == 0:
            E += 1
    return C, bin_cnt, sep, E


def make_ladder(M, beta_max, power=1.5):
    """M temperatures, beta[0] = 0, beta[M-1] = beta_max, power-law spacing.

    With an acceptance target of >= 0.5 one typically needs M = 16-20 for
    n <= 28 and M = 24-32 for n >= 31 with power-law ladders.
    """
    return make_beta_ladder(M, beta_max, power)


# ============================================================
# Reference partition function and L estimator
# ============================================================


def log_Z0_langford(n):
    """log of Z(0) = (2n-2)! / (n-2)! = number of unconstrained pair placements.

    Each pair k (1..n) has 2n - (k+1) choices of start position; product over k.
    """
    if n < 2:
        return 0.0
    return math.lgamma(2 * n - 1) - math.lgamma(n - 1)


def estimate_log_L_fep(n, fep_sum, p_zero_sum, n_post_burn):
    """Estimate log L(n) from FEP samples.

    log L = log Z(0) - log 2 + sum log(ratio[k]) + log(p_zero)

    Returns (log_L, ratios, p_zero). On failure (e.g. zero ratio) returns
    (-inf, ratios, p_zero).
    """
    ratios = fep_sum / n_post_burn
    p_zero = float(p_zero_sum[0] / n_post_burn)
    log_L = log_Z0_langford(n) - math.log(2.0)
    for r in ratios:
        if r <= 0:
            return float("-inf"), ratios, p_zero
        log_L += math.log(r)
    if p_zero <= 0:
        return float("-inf"), ratios, p_zero
    log_L += math.log(p_zero)
    return log_L, ratios, p_zero


# ============================================================
# Top-level PT run
# ============================================================


def assarpour_pt_run(
    n,
    M,
    n_sweeps,
    beta_max,
    n_local_per_sweep,
    burn_in_frac,
    seed,
    ladder_power=1.5,
    save_e_traces=False,
    thinning=10,
):
    """One PT run with FEP estimator.

    Returns dict with:
        log_L            : float    main estimate
        ratios           : (M-1,)   per-gap FEP ratio averages
        p_zero           : float    P(E=0) at top temperature
        betas            : (M,)
        accept_rate      : (M-1,)
        E_traces         : (M, n_thinned) or None  if save_e_traces
        n_post_burn      : int
        n_thinned        : int
        n_zero_samples   : int      raw count of E=0 at top T
    """
    np.random.seed(seed & 0xFFFFFFFF)
    _seed_numba_rng(
        seed & 0xFFFFFFFF
    )  # seed the njit RNG deterministically (init + MCMC)

    betas = make_ladder(M, beta_max, ladder_power)
    L = 2 * n
    C_all = np.zeros((M, n), dtype=np.int32)
    bin_cnt_all = np.zeros((M, L), dtype=np.int32)
    E_arr = np.zeros(M, dtype=np.int32)
    sep_master = None
    for k in range(M):
        C, bin_cnt, sep_k, E = init_state_langford(n)
        C_all[k] = C
        bin_cnt_all[k] = bin_cnt
        E_arr[k] = E
        sep_master = sep_k  # all replicas share the same separation array

    fep_sum = np.zeros(M - 1, dtype=np.float64)
    p_zero_sum = np.zeros(1, dtype=np.float64)
    swap_accept = np.zeros(M - 1, dtype=np.int64)
    swap_attempt = np.zeros(M - 1, dtype=np.int64)
    burn_in = int(n_sweeps * burn_in_frac)
    n_post_burn = n_sweeps - burn_in
    n_thinned = (n_post_burn // thinning) if save_e_traces else 0
    if save_e_traces and n_thinned > 0:
        E_traces = np.zeros((M, n_thinned), dtype=np.int32)
    else:
        E_traces = None

    sample_idx = 0
    n_avg = 0
    for sweep in range(n_sweeps):
        sample_flag = 1 if sweep >= burn_in else 0
        pt_sweep_assarpour(
            C_all,
            bin_cnt_all,
            E_arr,
            sep_master,
            betas,
            n,
            n_local_per_sweep,
            sample_flag,
            fep_sum,
            p_zero_sum,
            swap_accept,
            swap_attempt,
        )
        if sample_flag:
            n_avg += 1
            if (
                save_e_traces
                and ((sweep - burn_in) % thinning == 0)
                and sample_idx < n_thinned
            ):
                for k in range(M):
                    E_traces[k, sample_idx] = E_arr[k]
                sample_idx += 1

    log_L, ratios, p_zero = estimate_log_L_fep(n, fep_sum, p_zero_sum, n_avg)
    accept_rate = swap_accept.astype(np.float64) / np.maximum(
        swap_attempt.astype(np.float64), 1.0
    )

    return {
        "log_L": float(log_L),
        "ratios": ratios,
        "p_zero": float(p_zero),
        "betas": betas,
        "accept_rate": accept_rate,
        "E_traces": E_traces,
        "n_post_burn": int(n_avg),
        "n_thinned": int(sample_idx),
        "n_zero_samples": int(p_zero_sum[0]),
        "log_Z0": log_Z0_langford(n),
    }


def save_run_npz(out_path, result, meta):
    """Save raw arrays + metadata to .npz."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    payload = dict(
        log_L=np.float64(result["log_L"]),
        ratios=result["ratios"],
        p_zero=np.float64(result["p_zero"]),
        betas=result["betas"],
        accept_rate=result["accept_rate"],
        n_post_burn=np.int64(result["n_post_burn"]),
        n_zero_samples=np.int64(result["n_zero_samples"]),
        n=np.int32(meta["n"]),
        M=np.int32(meta["M"]),
        n_sweeps=np.int32(meta["n_sweeps"]),
        beta_max=np.float64(meta["beta_max"]),
        ladder_power=np.float64(meta["ladder_power"]),
        seed=np.int64(meta["seed"]),
        run_seed=np.int64(meta.get("run_seed", meta["seed"])),
    )
    if result["E_traces"] is not None:
        payload["E_traces"] = result["E_traces"]
    np.savez_compressed(out_path, **payload)
