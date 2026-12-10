"""Typed value objects shared across the package.

These dataclasses replace the loosely-typed dicts that previously carried
parameters and results between layers. All of them are frozen and built from
plain scalars (plus tuples / small dicts), so they are immutable and picklable
across the process pool.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple, Union

DEFAULT_SEEDS: Tuple[int, ...] = (42, 12345, 67890, 11111, 33333)


# --------------------------------------------------------------------------
# Per-method parameters
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PtTiParams:
    """Parameters for the parallel-tempering + thermodynamic-integration run."""

    K: int  # number of replicas = K + 1
    n_sweeps: int
    beta_max: float = 25.0
    ladder_power: float = 1.5
    n_local_per_sweep: Union[str, int] = "10n"
    burn_in_frac: float = 0.3
    thinning: int = 50
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    runs_per_seed: int = 4
    save_samples: bool = False


@dataclass(frozen=True)
class PtFepParams:
    """Parameters for the parallel-tempering + FEP run."""

    M: int  # number of temperatures = number of replicas
    n_sweeps: int
    beta_max: float = 12.0
    ladder_power: float = 1.5
    n_local_per_sweep: Union[str, int] = "10n"
    burn_in_frac: float = 0.3
    thinning: int = 50
    seeds: Tuple[int, ...] = DEFAULT_SEEDS
    runs_per_seed: int = 4
    save_samples: bool = False


@dataclass(frozen=True)
class WlParams:
    """Parameters for the chained windowed Wang-Landau run."""

    width: int = 12
    overlap: int = 4
    flat_frac: float = 0.90
    check_sweeps: int = 300
    lnf_final: float = 1e-7
    descend_budget: int = 0  # 0 -> auto 500 * (2n) inside the kernel
    max_steps: int = 4_000_000_000
    walkers: int = 32
    base_seed: int = 20260523
    seed_stride: int = 1009
    save_samples: bool = False  # WL has no raw E traces; kept for a uniform API


Params = Union[PtTiParams, PtFepParams, WlParams]


# --------------------------------------------------------------------------
# Work unit and results
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkUnit:
    """One atomic, independent run: a single PT/FEP run or a single WL walker.

    run_seed is fully derived at build time (in the main process), so a unit is
    self-describing and order-independent. For PT/FEP, (seed, run_idx) identify
    the run; for WL, seed is the walker seed and run_idx is 0.
    """

    method: str
    n: int
    unit_index: int  # ordinal within the cell, used as a sort key
    seed: int
    run_idx: int
    run_seed: int
    params: Params


@dataclass(frozen=True)
class UnitResult:
    """The outcome of one WorkUnit.

    ln_L is the single unifying scalar across methods (PT-TI Simpson estimate,
    PT-FEP estimate, or a WL walker's ln_L; NaN/-inf marks an invalid unit).
    """

    method: str
    n: int
    unit_index: int
    seed: int
    run_idx: int
    run_seed: int
    ln_L: float
    diagnostics: Dict[str, float]
    time_sec: float
    raw_path: Optional[str] = None


@dataclass(frozen=True)
class CellResult:
    """Aggregated estimate for one (n, method) cell."""

    n: int
    method: str
    lnL_mean: float
    lnL_se: float
    lnL_sd: float
    ell: float
    ell_se: float
    n_samples: int
    diagnostics: Dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------
# Schedule
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ScheduleRange:
    """One inclusive upper-bound range of a per-method schedule."""

    n_max: int
    overrides: Dict[str, object]
