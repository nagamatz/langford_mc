"""Single unified checkpoint file keyed at work-unit granularity.

Replaces the previous three resume mechanisms (two JSON state files plus a
per-walker cache) with one ``state.json`` that records every completed unit. A
resume skips units already present. The environment (numba / numpy / python
versions) is recorded; a mismatch is warned about, because per-run values are
only bit-comparable within the same environment.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from typing import Dict

from .types import UnitResult, WorkUnit

SCHEMA = "langford_mc/state-v1"


def unit_key(u) -> str:
    """Stable key for a WorkUnit or UnitResult. Unique across all methods."""
    return f"{u.method}|n{u.n}|seed{u.seed}|run{u.run_idx}"


def _current_env() -> Dict[str, str]:
    env = {"python": platform.python_version()}
    try:
        import numpy

        env["numpy"] = numpy.__version__
    except Exception:
        pass
    try:
        import numba

        env["numba"] = numba.__version__
    except Exception:
        pass
    return env


def _result_to_dict(ur: UnitResult) -> Dict:
    return {
        "method": ur.method,
        "n": ur.n,
        "unit_index": ur.unit_index,
        "seed": ur.seed,
        "run_idx": ur.run_idx,
        "run_seed": ur.run_seed,
        "ln_L": ur.ln_L,
        "diagnostics": ur.diagnostics,
        "time_sec": ur.time_sec,
        "raw_path": ur.raw_path,
    }


def _result_from_dict(d: Dict) -> UnitResult:
    return UnitResult(
        d["method"],
        d["n"],
        d["unit_index"],
        d["seed"],
        d["run_idx"],
        d["run_seed"],
        d["ln_L"],
        d["diagnostics"],
        d["time_sec"],
        d.get("raw_path"),
    )


class Checkpoint:
    """In-memory map of completed units, atomically persisted to disk."""

    def __init__(self, path: str):
        self.path = path
        self.env = _current_env()
        self.units: Dict[str, Dict] = {}

    @classmethod
    def load(cls, path: str) -> "Checkpoint":
        c = cls(path)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            c.units = data.get("units", {})
            saved = data.get("env", {})
            if saved and saved != c.env:
                print(
                    f"[checkpoint] WARNING: environment changed since this state was "
                    f"written ({saved} -> {c.env}); resumed and new units are not "
                    f"bit-comparable.",
                    file=sys.stderr,
                )
        return c

    def is_done(self, unit: WorkUnit) -> bool:
        return unit_key(unit) in self.units

    def unit_result(self, unit: WorkUnit) -> UnitResult:
        return _result_from_dict(self.units[unit_key(unit)])

    def record(self, ur: UnitResult) -> None:
        self.units[unit_key(ur)] = _result_to_dict(ur)

    def save_atomic(self) -> None:
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"schema": SCHEMA, "env": self.env, "units": self.units}, f)
        os.replace(tmp, self.path)
