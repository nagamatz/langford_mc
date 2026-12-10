"""Per-n-range schedule parsing and parameter resolution.

A schedule maps each method to a ``base`` config plus a list of inclusive
upper-bound ``ranges``. A given n uses the first range with n <= n_max; the
resolved parameters are ``base`` overlaid with that range's overrides. Keys
starting with ``_`` are metadata and ignored.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

from .types import ScheduleRange


def _strip_meta(d: Dict) -> Dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def load_schedule(path: str) -> Dict:
    """Load the raw schedule JSON (method -> {base, ranges})."""
    with open(path) as f:
        return json.load(f)


class MethodSchedule:
    """The base config and ordered ranges for one method."""

    def __init__(self, name: str, raw: Dict):
        self.name = name
        self.base: Dict = _strip_meta(raw.get("base", {}))
        self.ranges: List[ScheduleRange] = []
        for r in raw.get("ranges", []):
            r = _strip_meta(r)
            if "n_max" not in r:
                raise ValueError(f"{name}: every range needs an 'n_max' key")
            overrides = {k: v for k, v in r.items() if k != "n_max"}
            self.ranges.append(ScheduleRange(int(r["n_max"]), overrides))
        self._validate()

    def _validate(self) -> None:
        n_maxes = [r.n_max for r in self.ranges]
        if not n_maxes:
            raise ValueError(f"{self.name}: schedule has no ranges")
        if n_maxes != sorted(n_maxes):
            raise ValueError(f"{self.name}: ranges must be sorted ascending by n_max")
        if len(set(n_maxes)) != len(n_maxes):
            raise ValueError(f"{self.name}: duplicate n_max in ranges")

    def range_for(self, n: int) -> ScheduleRange:
        for r in self.ranges:
            if n <= r.n_max:
                return r
        raise ValueError(
            f"{self.name}: no schedule range covers n={n} (max n_max={self.ranges[-1].n_max})"
        )

    def overrides_for(self, n: int) -> Dict:
        return self.range_for(n).overrides


def partition(
    ms: MethodSchedule, ns: List[int]
) -> List[Tuple[ScheduleRange, List[int]]]:
    """Group ns by the range they fall in, preserving range order (for display)."""
    buckets: Dict[int, List[int]] = {}
    for n in ns:
        r = ms.range_for(n)
        buckets.setdefault(r.n_max, []).append(n)
    return [(r, buckets[r.n_max]) for r in ms.ranges if r.n_max in buckets]
