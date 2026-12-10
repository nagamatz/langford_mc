"""Per-process runtime configuration set by the pool initializer.

A worker process reads the raw-sample output directory from here. The value is
set once per worker by the executor's initializer; it is None when raw-sample
saving is disabled (the default).
"""

from __future__ import annotations

from typing import Optional

_RAW_DIR: Optional[str] = None


def set_raw_dir(path: Optional[str]) -> None:
    global _RAW_DIR
    _RAW_DIR = path


def get_raw_dir() -> Optional[str]:
    return _RAW_DIR
