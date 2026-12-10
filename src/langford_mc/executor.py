"""Parallel execution of work units over a persistent process pool.

A single pool processes the flat, n-ascending unit list with imap_unordered, so
work from later n fills cores while the long large-n runs drain. Results stream
back to a callback in the main process (which checkpoints and aggregates). The
worker entry point is the top-level methods.run_unit, required for spawn.
"""

from __future__ import annotations

import multiprocessing as mp
import signal
from typing import Callable, List, Optional

from . import runtime
from .methods import run_unit
from .types import UnitResult, WorkUnit


def _init_worker(raw_dir: Optional[str]) -> None:
    """Pool initializer.

    Workers ignore SIGINT so that a Ctrl-C is handled once, by the main process,
    instead of every worker dumping its own traceback. Also set the raw-output
    dir and warm the JIT once per worker.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    runtime.set_raw_dir(raw_dir)
    _warmup()


def _warmup() -> None:
    """Trigger numba compilation so the first real unit is not penalised."""
    from .kernels import pt_fep, pt_ti, wl

    pt_ti.pt_run_with_samples(3, 2, 5, 5.0, 2, 0.3, 1, thinning=10, save_samples=False)
    pt_fep.assarpour_pt_run(3, 4, 5, 5.0, 2, 0.3, 1)
    wl.walker_lnL(
        3,
        1,
        width=4,
        overlap=2,
        check_sweeps=2,
        lnf_final=0.5,
        descend_budget=10,
        max_steps=100_000,
    )


def run_units(
    todo: List[WorkUnit],
    workers: int,
    raw_dir: Optional[str],
    on_result: Callable[[UnitResult], None],
) -> None:
    """Run every unit in `todo`, calling `on_result` (in this process) for each."""
    if not todo:
        return
    if workers == 1:
        runtime.set_raw_dir(raw_dir)
        for unit in todo:
            on_result(run_unit(unit))
        return
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(workers, initializer=_init_worker, initargs=(raw_dir,))
    try:
        for ur in pool.imap_unordered(run_unit, todo, chunksize=1):
            on_result(ur)
    finally:
        # Stop workers promptly on Ctrl-C (or any error) without a per-worker
        # traceback; completed units are already checkpointed.
        pool.terminate()
        pool.join()
