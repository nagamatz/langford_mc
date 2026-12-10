"""Pure helpers for the Langford counting problem.

Holds the exact known counts, parity rules, the per-n coefficient ell(n), and
the small numeric utilities shared by the MCMC kernels (temperature ladder,
sweep-budget resolution). No MCMC or RNG lives here.
"""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

# Exact Langford counts L(n) for the orders where L(n) > 0 and n <= 28.
# Used purely for validation (|z| against the ground truth).
OEIS_A014552: Dict[int, int] = {
    3: 1,
    4: 1,
    7: 26,
    8: 150,
    11: 17792,
    12: 108144,
    15: 39809640,
    16: 326721800,
    19: 256814891280,
    20: 2636337861200,
    23: 3799455942515488,
    24: 46845158056515936,
    27: 111683611098764903232,
    28: 1607383260609382393152,
}


def valid_langford_ns(n_min: int, n_max: int) -> List[int]:
    """Orders n in [n_min, n_max] with L(n) > 0, i.e. n % 4 in {0, 3}."""
    return [n for n in range(n_min, n_max + 1) if n % 4 in (0, 3)]


def validate_langford_parity(n_list: List[int]) -> None:
    """Raise ValueError if any n in n_list has n % 4 not in {0, 3}."""
    bad = [n for n in n_list if n % 4 not in (0, 3)]
    if bad:
        raise ValueError(
            f"n = {bad} have n % 4 not in {{0, 3}}, so L(n) = 0; out of scope."
        )


def ell_of(n: int, ln_L: float) -> float:
    """Per-n Langford coefficient ell(n) = (ln Gamma(n+1) - ln L(n)) / n."""
    return (math.lgamma(n + 1) - ln_L) / n


def resolve_n_local(spec, n: int) -> int:
    """Resolve a local-sweep spec: '10n' -> 10*n, '1n' -> n, int -> int."""
    if isinstance(spec, str) and spec.endswith("n"):
        return int(spec[:-1]) * n
    return int(spec)


def make_beta_ladder(n_temps: int, beta_max: float, power: float = 1.5) -> np.ndarray:
    """n_temps temperatures, beta[0]=0, beta[-1]=beta_max, power-law spacing."""
    return np.array(
        [beta_max * (k / (n_temps - 1)) ** power for k in range(n_temps)],
        dtype=np.float64,
    )
