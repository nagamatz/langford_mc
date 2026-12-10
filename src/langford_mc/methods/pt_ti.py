"""Parallel tempering + thermodynamic integration (Simpson) method."""

from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Sequence, cast

import numpy as np

from ..kernels import pt_ti as kernel
from ..langford import resolve_n_local
from ..rng import pt_run_seed
from ..runtime import get_raw_dir
from ..types import PtTiParams, UnitResult, WorkUnit

NAME = "pt_ti"
LABEL = "PT_TI"
PARAMS = PtTiParams


def make_params(base: Dict, overrides: Dict) -> PtTiParams:
    cfg = {**base, **overrides}
    return PtTiParams(
        K=int(cfg["K"]),
        n_sweeps=int(cfg["n_sweeps"]),
        beta_max=float(cfg.get("beta_max", 25.0)),
        ladder_power=float(cfg.get("ladder_power", 1.5)),
        n_local_per_sweep=cfg.get("n_local_per_sweep", "10n"),
        burn_in_frac=float(cfg.get("burn_in_frac", 0.3)),
        thinning=int(cfg.get("thinning", 50)),
        seeds=tuple(int(s) for s in cfg.get("seeds", PtTiParams.seeds)),
        runs_per_seed=int(cfg.get("runs_per_seed", 4)),
        save_samples=bool(cfg.get("save_samples", False)),
    )


def build_units(n: int, params: PtTiParams) -> List[WorkUnit]:
    units: List[WorkUnit] = []
    idx = 0
    for seed in params.seeds:
        for run_idx in range(params.runs_per_seed):
            run_seed = pt_run_seed(seed, run_idx)
            units.append(WorkUnit(NAME, n, idx, seed, run_idx, run_seed, params))
            idx += 1
    return units


def run_unit(unit: WorkUnit) -> UnitResult:
    p = cast(PtTiParams, unit.params)
    n = unit.n
    n_local = resolve_n_local(p.n_local_per_sweep, n)
    t0 = time.time()
    out = kernel.pt_run_with_samples(
        n=n,
        K=p.K,
        n_sweeps=p.n_sweeps,
        beta_max=p.beta_max,
        n_local_per_sweep=n_local,
        burn_in_frac=p.burn_in_frac,
        seed=unit.run_seed,
        ladder_power=p.ladder_power,
        thinning=p.thinning,
        save_samples=p.save_samples,
    )
    dt = time.time() - t0
    diagnostics = {
        "accept_rate_min": float(np.min(out["accept_rate"])),
        "accept_rate_mean": float(np.mean(out["accept_rate"])),
        "avg_E_top": float(out["avg_E"][-1]),
    }
    raw_path = _maybe_save_raw(unit, out)
    return UnitResult(
        NAME,
        n,
        unit.unit_index,
        unit.seed,
        unit.run_idx,
        unit.run_seed,
        float(out["log_L_simp"]),
        diagnostics,
        dt,
        raw_path,
    )


def _maybe_save_raw(unit: WorkUnit, out) -> str | None:
    p = cast(PtTiParams, unit.params)
    raw_dir = get_raw_dir()
    if not p.save_samples or raw_dir is None or out["E_samples"] is None:
        return None
    rel = os.path.join(NAME, f"{NAME}_n{unit.n}_seed{unit.seed}_run{unit.run_idx}.npz")
    kernel.save_raw_samples(
        os.path.join(raw_dir, rel),
        out,
        {
            "n": unit.n,
            "K": p.K,
            "n_sweeps": p.n_sweeps,
            "beta_max": p.beta_max,
            "seed": unit.seed,
            "run_seed": unit.run_seed,
        },
    )
    return rel


def reduce_diagnostics(
    units: Sequence[UnitResult], params: PtTiParams
) -> Dict[str, float]:
    finite = [u for u in units if math.isfinite(u.ln_L)]
    amins = [u.diagnostics["accept_rate_min"] for u in finite]
    etops = [u.diagnostics["avg_E_top"] for u in finite]
    return {
        "accept_min": min(amins) if amins else float("nan"),
        "E_top_max": max(etops) if etops else float("nan"),
        "K": params.K,
        "n_sweeps": params.n_sweeps,
        "beta_max": params.beta_max,
    }
