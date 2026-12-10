"""The single aggregation shared by all methods.

Every method produces one scalar ln_L per unit, so collapsing per-run estimates
into a cell estimate is identical across methods. Non-finite units are dropped,
the rest are summed in a fixed sorted order (so the mean is deterministic
regardless of completion order), and the standard error / coefficient are
derived the same way for every method.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

from .langford import ell_of
from .types import CellResult, UnitResult


def _sort_key(u: UnitResult):
    # PT/FEP: (seed, run_idx); WL: walker seed then unit_index. unit_index is a
    # stable tiebreaker so the order is fully determined.
    return (u.seed, u.run_idx, u.unit_index)


def aggregate(
    n: int,
    method: str,
    units: Sequence[UnitResult],
    diagnostics: Dict[str, float] | None = None,
) -> CellResult:
    """Aggregate the finite units of one (n, method) cell into a CellResult.

    mean = sum / N (fixed sorted order), sd = sqrt(sum (x-mean)^2 / (N-1))
    (ddof=1; sd = se = 0 when N == 1), se = sd / sqrt(N),
    ell = (ln Gamma(n+1) - mean) / n, ell_se = se / n, n_samples = #finite.
    """
    ordered = sorted(units, key=_sort_key)
    vals: List[float] = [u.ln_L for u in ordered if math.isfinite(u.ln_L)]
    N = len(vals)
    if N == 0:
        nan = float("nan")
        return CellResult(n, method, nan, nan, nan, nan, nan, 0, diagnostics or {})

    mean = math.fsum(vals) / N
    if N > 1:
        var = math.fsum((x - mean) ** 2 for x in vals) / (N - 1)
        sd = math.sqrt(var)
        se = sd / math.sqrt(N)
    else:
        sd = 0.0
        se = 0.0
    ell = ell_of(n, mean)
    ell_se = se / n if se > 0 else 0.0
    return CellResult(n, method, mean, se, sd, ell, ell_se, N, diagnostics or {})
