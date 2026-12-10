"""Seed derivation for the work units.

This is the only place seeds are derived, which keeps the kernels free of
seeding policy. The two parallel-tempering methods derive a per-run seed from a
base seed and a run index; Wang-Landau derives a per-walker seed from a base
seed and a stride.
"""

from __future__ import annotations

import random


def pt_run_seed(seed: int, run_idx: int) -> int:
    """Per-run seed for the parallel-tempering methods.

    A fresh Random(seed) is advanced run_idx times, then drawn once. This
    "advance-then-draw" form depends only on (seed, run_idx) and is identical to
    consuming a single Random(seed) sequentially for run_idx = 0, 1, 2, ...,
    which is what makes per-run units safe to schedule independently.
    """
    r = random.Random(seed)
    for _ in range(run_idx):
        r.randrange(2**31)
    return r.randrange(2**31)


def wl_walker_seed(base_seed: int, stride: int, walker: int) -> int:
    """Per-walker seed for Wang-Landau: base_seed + stride * walker."""
    return base_seed + stride * walker
