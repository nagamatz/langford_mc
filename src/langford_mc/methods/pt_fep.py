"""Parallel tempering + forward exponential perturbation (FEP) method."""

from __future__ import annotations

import math
import os
import time
from typing import Dict, List, Sequence, cast

import numpy as np

from ..kernels import pt_fep as kernel
from ..langford import resolve_n_local
from ..rng import pt_run_seed
from ..runtime import get_raw_dir
from ..types import PtFepParams, UnitResult, WorkUnit

NAME = "pt_fep"
LABEL = "PT_FEP"
PARAMS = PtFepParams


def make_params(base: Dict, overrides: Dict) -> PtFepParams:
    cfg = {**base, **overrides}
    return PtFepParams(
        M=int(cfg["M"]),
        n_sweeps=int(cfg["n_sweeps"]),
        beta_max=float(cfg.get("beta_max", 12.0)),
        ladder_power=float(cfg.get("ladder_power", 1.5)),
        n_local_per_sweep=cfg.get("n_local_per_sweep", "10n"),
        burn_in_frac=float(cfg.get("burn_in_frac", 0.3)),
        thinning=int(cfg.get("thinning", 50)),
        seeds=tuple(int(s) for s in cfg.get("seeds", PtFepParams.seeds)),
        runs_per_seed=int(cfg.get("runs_per_seed", 4)),
        save_samples=bool(cfg.get("save_samples", False)),
    )


def build_units(n: int, params: PtFepParams) -> List[WorkUnit]:
    units: List[WorkUnit] = []
    idx = 0
    for seed in params.seeds:
        for run_idx in range(params.runs_per_seed):
            run_seed = pt_run_seed(seed, run_idx)
            units.append(WorkUnit(NAME, n, idx, seed, run_idx, run_seed, params))
            idx += 1
    return units


def run_unit(unit: WorkUnit) -> UnitResult:
    p = cast(PtFepParams, unit.params)
    n = unit.n
    n_local = resolve_n_local(p.n_local_per_sweep, n)
    t0 = time.time()
    out = kernel.assarpour_pt_run(
        n=n,
        M=p.M,
        n_sweeps=p.n_sweeps,
        beta_max=p.beta_max,
        n_local_per_sweep=n_local,
        burn_in_frac=p.burn_in_frac,
        seed=unit.run_seed,
        ladder_power=p.ladder_power,
        save_e_traces=p.save_samples,
        thinning=p.thinning,
    )
    dt = time.time() - t0
    diagnostics = {
        "accept_rate_min": float(np.min(out["accept_rate"])),
        "accept_rate_mean": float(np.mean(out["accept_rate"])),
        "p_zero": float(out["p_zero"]),
    }
    raw_path = _maybe_save_raw(unit, out)
    return UnitResult(
        NAME,
        n,
        unit.unit_index,
        unit.seed,
        unit.run_idx,
        unit.run_seed,
        float(out["log_L"]),
        diagnostics,
        dt,
        raw_path,
    )


def _maybe_save_raw(unit: WorkUnit, out) -> str | None:
    p = cast(PtFepParams, unit.params)
    raw_dir = get_raw_dir()
    if not p.save_samples or raw_dir is None:
        return None
    rel = os.path.join(NAME, f"{NAME}_n{unit.n}_seed{unit.seed}_run{unit.run_idx}.npz")
    kernel.save_run_npz(
        os.path.join(raw_dir, rel),
        out,
        {
            "n": unit.n,
            "M": p.M,
            "n_sweeps": p.n_sweeps,
            "beta_max": p.beta_max,
            "ladder_power": p.ladder_power,
            "seed": unit.seed,
            "run_seed": unit.run_seed,
        },
    )
    return rel


def reduce_diagnostics(
    units: Sequence[UnitResult], params: PtFepParams
) -> Dict[str, float]:
    finite = [u for u in units if math.isfinite(u.ln_L)]
    amins = [u.diagnostics["accept_rate_min"] for u in finite]
    pzeros = [u.diagnostics["p_zero"] for u in finite]
    return {
        "accept_min": min(amins) if amins else float("nan"),
        "p_zero_mean": (math.fsum(pzeros) / len(pzeros)) if pzeros else float("nan"),
        "M": params.M,
        "n_sweeps": params.n_sweeps,
        "beta_max": params.beta_max,
    }
