"""Method registry and the unit dispatcher.

Each method module exposes the same small surface (NAME, LABEL, PARAMS,
make_params, build_units, run_unit, reduce_diagnostics), so the orchestrator and
executor treat the three methods uniformly.
"""

from __future__ import annotations

from ..types import UnitResult, WorkUnit
from . import pt_fep, pt_ti, wl

METHODS = {m.NAME: m for m in (pt_ti, pt_fep, wl)}


def run_unit(unit: WorkUnit) -> UnitResult:
    """Dispatch a unit to its method's run_unit. Top-level for pool picklability."""
    return METHODS[unit.method].run_unit(unit)
