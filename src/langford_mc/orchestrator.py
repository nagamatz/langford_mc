"""The n-outer estimation driver.

For each valid n (ascending), every enabled method's atomic units are built with
the schedule's per-n parameters; all units across all n are run through one pool
at unit granularity. A cell (n, method) is aggregated and written as soon as its
last unit completes, so results stream out per n and the run is resumable and
stoppable at any time.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List

from . import executor
from .checkpoint import Checkpoint
from .langford import OEIS_A014552, valid_langford_ns
from .methods import METHODS
from .schedule import MethodSchedule, partition
from .stats import aggregate
from .types import CellResult


def run_schedule(
    schedule_raw: Dict,
    n_min: int,
    n_max: int,
    method_names: List[str],
    out_dir: str,
    workers: int,
    save_samples: bool,
    progress: bool = True,
) -> Dict[str, Dict[int, CellResult]]:
    """Run the schedule over [n_min, n_max] for the given methods; write outputs."""
    ns = valid_langford_ns(n_min, n_max)
    schedules = {
        name: MethodSchedule(name, schedule_raw[name]) for name in method_names
    }

    # Resolve per-(method, n) parameters and build the flat n-ascending unit list.
    params_by: Dict = {}
    all_units = []
    for n in ns:
        for name in method_names:
            overrides = dict(schedules[name].overrides_for(n))
            overrides["save_samples"] = save_samples
            params = METHODS[name].make_params(schedules[name].base, overrides)
            params_by[(name, n)] = params
            all_units.extend(METHODS[name].build_units(n, params))

    # Pre-format the schedule-driven structural parameters per (method, n) once,
    # so every progress line can show which parameters that run used.
    param_str_by = {
        key: _param_str(key[0], dataclasses.asdict(p)) for key, p in params_by.items()
    }

    os.makedirs(out_dir, exist_ok=True)
    raw_dir = os.path.join(out_dir, "raw_samples") if save_samples else None
    ckpt = Checkpoint.load(os.path.join(out_dir, "state.json"))

    total: Dict = defaultdict(int)
    done_units: Dict = defaultdict(list)
    for u in all_units:
        total[(u.method, u.n)] += 1
    for u in all_units:
        if ckpt.is_done(u):
            done_units[(u.method, u.n)].append(ckpt.unit_result(u))
    remaining = {cell: total[cell] - len(done_units[cell]) for cell in total}
    todo = [u for u in all_units if not ckpt.is_done(u)]

    results: Dict[str, Dict[int, CellResult]] = {name: {} for name in method_names}

    methods_done_per_n: Dict[int, int] = defaultdict(int)

    def emit(name: str, n: int) -> None:
        params = params_by[(name, n)]
        units = done_units[(name, n)]
        diag = METHODS[name].reduce_diagnostics(units, params)
        results[name][n] = aggregate(n, name, units, diag)
        _write_results(out_dir, name, results[name])
        _write_summary(out_dir, ns, method_names, results)

    def report_cell(name: str, n: int) -> None:
        c = results[name][n]
        print(
            f"  -> {name:>6} n={n:<3}  {param_str_by[(name, n)]} |  "
            f"lnL={c.lnL_mean:.4f} +/- {c.lnL_se:.4f}  "
            f"ell={c.ell:.5f} +/- {c.ell_se:.5f}  N={c.n_samples}"
            f"{_z_suffix(c)}  [{_diag_str(name, c)}]",
            flush=True,
        )

    def report_n(n: int) -> None:
        print(f"  ===== n={n}: all {len(method_names)} method(s) complete =====")
        if n in OEIS_A014552:
            print(f"        OEIS ln L({n}) = {math.log(OEIS_A014552[n]):.4f} (exact)")
        for name in method_names:
            c = results[name].get(n)
            if c is None:
                continue
            print(
                f"        {name:>6}  ell={c.ell:.5f} +/- {c.ell_se:.5f}   "
                f"lnL={c.lnL_mean:.4f} +/- {c.lnL_se:.4f}   N={c.n_samples}{_z_suffix(c)}",
                flush=True,
            )

    def finish_cell(name: str, n: int) -> None:
        emit(name, n)
        methods_done_per_n[n] += 1
        if progress:
            report_cell(name, n)
            if methods_done_per_n[n] == len(method_names):
                report_n(n)

    _write_schedule_used(out_dir, ns, method_names, schedules, params_by)

    print("=" * 70)
    print(f"n in [{n_min}, {n_max}] -> {len(ns)} valid orders; methods={method_names}")
    print(f"out_dir={out_dir}  workers={workers}  save_samples={save_samples}")
    print(
        f"units: {len(all_units)} total, {len(all_units) - len(todo)} done, "
        f"{len(todo)} to run"
    )
    _print_param_schedule(method_names, schedules, ns, params_by)
    print("=" * 70, flush=True)

    # Emit cells already complete from a previous run (n-outer order).
    for n in ns:
        for name in method_names:
            if (name, n) in total and remaining[(name, n)] == 0:
                finish_cell(name, n)

    t_start = time.time()
    n_done = [0]

    def on_result(ur) -> None:
        ckpt.record(ur)
        ckpt.save_atomic()
        cell = (ur.method, ur.n)
        done_units[cell].append(ur)
        remaining[cell] -= 1
        n_done[0] += 1
        if progress:
            elapsed = time.time() - t_start
            eta = elapsed / n_done[0] * (len(todo) - n_done[0])
            print(
                f"[{n_done[0]:>4}/{len(todo)}] {ur.method:>6} n={ur.n:<3} "
                f"[{param_str_by[(ur.method, ur.n)]}] "
                f"seed={ur.seed} run={ur.run_idx} lnL={ur.ln_L:.4f} "
                f"t={ur.time_sec:.1f}s (ETA {eta:.0f}s)",
                flush=True,
            )
        if remaining[cell] == 0:
            finish_cell(ur.method, ur.n)

    interrupted = False
    try:
        executor.run_units(todo, workers, raw_dir, on_result)
    except KeyboardInterrupt:
        interrupted = True
    _write_summary(out_dir, ns, method_names, results)
    if interrupted:
        print(
            f"\n[interrupted] stopped after {n_done[0]} unit(s) this session; "
            f"{len(ckpt.units)} unit(s) completed and checkpointed in total.\n"
            f"  state:  {os.path.join(out_dir, 'state.json')}\n"
            f"  resume: re-run the same command (completed units are skipped).",
            flush=True,
        )
    else:
        print(f"\nDone in {time.time() - t_start:.1f}s. Outputs under {out_dir}")
    return results


# --------------------------------------------------------------------------
# Output serialization
# --------------------------------------------------------------------------


def _atomic_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _cell_to_dict(c: CellResult) -> Dict:
    return {
        "n": c.n,
        "method": c.method,
        "lnL_mean": c.lnL_mean,
        "lnL_se": c.lnL_se,
        "lnL_sd": c.lnL_sd,
        "ell": c.ell,
        "ell_se": c.ell_se,
        "n_samples": c.n_samples,
        "diagnostics": c.diagnostics,
    }


def _write_results(out_dir: str, name: str, cells_by_n: Dict[int, CellResult]) -> None:
    path = os.path.join(out_dir, name, f"results_{name}.json")
    obj = {str(n): _cell_to_dict(c) for n, c in sorted(cells_by_n.items())}
    _atomic_json(path, obj)


def _oeis_abs_z(n: int, lnL_mean: float, lnL_se: float):
    if n not in OEIS_A014552 or not math.isfinite(lnL_mean):
        return None
    exact = math.log(OEIS_A014552[n])
    if lnL_se and lnL_se > 0 and math.isfinite(lnL_se):
        return abs(lnL_mean - exact) / lnL_se
    return float("nan")


def _z_suffix(c: CellResult) -> str:
    """' |z|=..' against the exact OEIS count, or '' when not applicable."""
    z = _oeis_abs_z(c.n, c.lnL_mean, c.lnL_se)
    if z is None or not math.isfinite(z):
        return ""
    return f"  |z|={z:.1f}"


def _diag_str(name: str, c: CellResult) -> str:
    """A compact, method-relevant diagnostic string for the progress lines."""
    d = c.diagnostics
    if name == "wl":
        return (
            f"walkers={int(d.get('walkers_used', 0))}/"
            f"{int(d.get('walkers_requested', 0))}"
        )
    parts = []
    if math.isfinite(d.get("accept_min", float("nan"))):
        parts.append(f"accept_min={d['accept_min']:.2f}")
    if math.isfinite(d.get("p_zero_mean", float("nan"))):
        parts.append(f"p_zero={d['p_zero_mean']:.3f}")
    if math.isfinite(d.get("E_top_max", float("nan"))):
        parts.append(f"E_top_max={d['E_top_max']:.3g}")
    return " ".join(parts) if parts else "-"


def _param_str(name: str, src) -> str:
    """The schedule-driven structural parameters for a cell (from a params/diag mapping)."""
    if name == "pt_ti":
        return f"K={src['K']} n_sweeps={src['n_sweeps']} beta_max={src['beta_max']:g}"
    if name == "pt_fep":
        return f"M={src['M']} beta_max={src['beta_max']:g} n_sweeps={src['n_sweeps']}"
    if name == "wl":
        return f"width={src['width']} overlap={src['overlap']}"
    return ""


def _print_param_schedule(method_names, schedules, ns, params_by) -> None:
    """Print the resolved per-n-range parameters, to confirm the schedule mapping."""
    print("Resolved parameter schedule (per n-range):")
    for name in method_names:
        for i, (rng, ns_in) in enumerate(partition(schedules[name], ns)):
            p = params_by[(name, ns_in[0])]
            units_per_n = (
                len(p.seeds) * p.runs_per_seed
                if name in ("pt_ti", "pt_fep")
                else p.walkers
            )
            head = f"{name}:" if i == 0 else ""
            print(
                f"  {head:>7} n<={rng.n_max:<4} [{ns_in[0]}..{ns_in[-1]}]  "
                f"{_param_str(name, dataclasses.asdict(p))}   ({units_per_n} units/n)"
            )


def _write_summary(
    out_dir: str,
    ns: List[int],
    method_names: List[str],
    results: Dict[str, Dict[int, CellResult]],
) -> None:
    rows = []
    for n in ns:
        row: Dict = {"n": n, "n_mod_4": n % 4}
        for name in method_names:
            c = results[name].get(n)
            if c is None:
                row[name] = None
                continue
            entry = {
                "lnL_mean": c.lnL_mean,
                "lnL_se": c.lnL_se,
                "ell": c.ell,
                "ell_se": c.ell_se,
                "n_samples": c.n_samples,
            }
            z = _oeis_abs_z(n, c.lnL_mean, c.lnL_se)
            if z is not None:
                entry["oeis_abs_z"] = z
            row[name] = entry
        if n in OEIS_A014552:
            row["oeis_lnL"] = math.log(OEIS_A014552[n])
        rows.append(row)
    _atomic_json(
        os.path.join(out_dir, "summary.json"),
        {"n_list": ns, "methods": method_names, "rows": rows},
    )


def _write_schedule_used(
    out_dir: str,
    ns: List[int],
    method_names: List[str],
    schedules: Dict[str, MethodSchedule],
    params_by: Dict,
) -> None:
    part: Dict = {}
    for name in method_names:
        entries = []
        for rng, ns_in in partition(schedules[name], ns):
            params = params_by[(name, ns_in[0])]
            entries.append(
                {
                    "n_max": rng.n_max,
                    "ns": ns_in,
                    "params": dataclasses.asdict(params),
                }
            )
        part[name] = entries
    _atomic_json(
        os.path.join(out_dir, "schedule_used.json"),
        {"n_list": ns, "methods": method_names, "partition": part},
    )


def dry_run_text(
    schedule_raw: Dict,
    n_min: int,
    n_max: int,
    method_names: List[str],
    save_samples: bool = False,
) -> str:
    """Return the per-n -> effective-params partition without running anything."""
    ns = valid_langford_ns(n_min, n_max)
    lines = [f"n in [{n_min}, {n_max}] -> {len(ns)} valid orders: {ns}", ""]
    for name in method_names:
        ms = MethodSchedule(name, schedule_raw[name])
        lines.append(f"## {name}")
        for rng, ns_in in partition(ms, ns):
            overrides = dict(rng.overrides)
            overrides["save_samples"] = save_samples
            params = METHODS[name].make_params(ms.base, overrides)
            lines.append(f"  n<= {rng.n_max}: n={ns_in}")
            lines.append(f"      {params}")
        lines.append("")
    return "\n".join(lines)
