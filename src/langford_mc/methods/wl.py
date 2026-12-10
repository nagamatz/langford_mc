"""Chained windowed Wang-Landau method."""

from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, cast

from ..kernels import wl as kernel
from ..rng import wl_walker_seed
from ..types import UnitResult, WlParams, WorkUnit

NAME = "wl"
LABEL = "WL"
PARAMS = WlParams


def make_params(base: Dict, overrides: Dict) -> WlParams:
    cfg = {**base, **overrides}
    return WlParams(
        width=int(cfg.get("width", 12)),
        overlap=int(cfg.get("overlap", 4)),
        flat_frac=float(cfg.get("flat_frac", 0.90)),
        check_sweeps=int(cfg.get("check_sweeps", 300)),
        lnf_final=float(cfg.get("lnf_final", 1e-7)),
        descend_budget=int(cfg.get("descend_budget", 0)),
        max_steps=int(cfg.get("max_steps", 4_000_000_000)),
        walkers=int(cfg.get("walkers", 32)),
        base_seed=int(cfg.get("base_seed", 20260523)),
        seed_stride=int(cfg.get("seed_stride", 1009)),
        save_samples=bool(cfg.get("save_samples", False)),
    )


def build_units(n: int, params: WlParams) -> List[WorkUnit]:
    units: List[WorkUnit] = []
    for w in range(params.walkers):
        seed = wl_walker_seed(params.base_seed, params.seed_stride, w)
        units.append(WorkUnit(NAME, n, w, seed, 0, seed, params))
    return units


def run_unit(unit: WorkUnit) -> UnitResult:
    p = cast(WlParams, unit.params)
    n = unit.n
    descend_budget = p.descend_budget if p.descend_budget > 0 else 500 * (2 * n)
    t0 = time.time()
    ln_L, visits0, wins = kernel.walker_lnL(
        n,
        unit.run_seed,
        width=p.width,
        overlap=p.overlap,
        flat_frac=p.flat_frac,
        check_sweeps=p.check_sweeps,
        lnf_final=p.lnf_final,
        descend_budget=descend_budget,
        max_steps=p.max_steps,
    )
    dt = time.time() - t0
    diagnostics = {"visits0": float(visits0), "nwin": float(len(wins))}
    return UnitResult(
        NAME,
        n,
        unit.unit_index,
        unit.seed,
        unit.run_idx,
        unit.run_seed,
        float(ln_L),
        diagnostics,
        dt,
        None,
    )


def reduce_diagnostics(
    units: Sequence[UnitResult], params: WlParams
) -> Dict[str, float]:
    used = sum(1 for u in units if math.isfinite(u.ln_L))
    return {
        "walkers_requested": params.walkers,
        "walkers_used": used,
        "width": params.width,
        "overlap": params.overlap,
        "flat_frac": params.flat_frac,
    }
