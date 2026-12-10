"""End-to-end: the n-outer driver reproduces the production estimates.

Bit-identity to the stored data is impossible (different machine / numba), so
this checks that each cell's ell agrees with data/summary.json within combined SE,
that the OEIS |z| is sane where the exact count is known, and that aggregation
is deterministic (two runs give identical means).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from langford_mc.schedule import load_schedule

REPO = Path(__file__).resolve().parents[1]
SCHEDULE = REPO / "data" / "production_schedule_v1.json"
SUMMARY = REPO / "data" / "summary.json"
METHODS = ["pt_ti", "pt_fep", "wl"]


def _run(out_dir, n_max, workers=4):
    from langford_mc.orchestrator import run_schedule

    raw = load_schedule(str(SCHEDULE))
    return run_schedule(
        raw, 3, n_max, METHODS, str(out_dir), workers, False, progress=False
    )


def _v18_rows():
    data = json.loads(SUMMARY.read_text())
    return {row["n"]: row for row in data["rows"]}


@pytest.mark.skipif(
    not SCHEDULE.exists() or not SUMMARY.exists(),
    reason="production schedule / summary not available",
)
def test_within_se_of_v18(tmp_path):
    results = _run(tmp_path / "run", n_max=8)
    v18 = _v18_rows()
    for name in METHODS:
        for n, cell in results[name].items():
            ref = v18[n][name]
            comb = math.sqrt(cell.ell_se**2 + ref["ell_se"] ** 2)
            tol = 5 * comb if comb > 0 else 1e-6
            assert abs(cell.ell - ref["ell"]) <= tol, (
                f"{name} n={n}: ell {cell.ell} vs v18 {ref['ell']} (tol {tol})"
            )
            # Ground-truth check where the exact count is known.
            if "oeis_lnL" in v18[n]:
                z = abs(cell.lnL_mean - v18[n]["oeis_lnL"]) / max(cell.lnL_se, 1e-12)
                assert z < 5, f"{name} n={n}: |z|={z}"


@pytest.mark.skipif(not SCHEDULE.exists(), reason="production schedule not available")
def test_deterministic_aggregation(tmp_path):
    r1 = _run(tmp_path / "a", n_max=4)
    r2 = _run(tmp_path / "b", n_max=4)
    for name in METHODS:
        for n in r1[name]:
            assert r1[name][n].lnL_mean == r2[name][n].lnL_mean
