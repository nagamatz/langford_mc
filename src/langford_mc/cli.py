"""Command-line entry point.

Sets numba environment before any kernel import (so spawned workers inherit a
shared JIT cache and single-threaded kernels), then runs the schedule-driven
n-outer estimation.
"""

from __future__ import annotations

import os
import signal

import click

DEFAULT_OUT = "runs/latest"

# A directory holding this file is reference data and must not be written to.
REFERENCE_MARKER = ".langford-reference"


def _protected_root(out_dir: str) -> str | None:
    """Return the reference directory that ``out_dir`` is (inside), if any."""
    path = os.path.abspath(out_dir)
    while True:
        if os.path.isfile(os.path.join(path, REFERENCE_MARKER)):
            return path
        parent = os.path.dirname(path)
        if parent == path:
            return None
        path = parent


def _on_term(signum, frame):
    """Treat SIGTERM like Ctrl-C so the run shuts down gracefully.

    Some launchers (e.g. ``uv run``) intercept the terminal SIGINT and forward
    it to the child as SIGTERM; mapping it to KeyboardInterrupt keeps the clean
    checkpoint-and-exit path in either case.
    """
    raise KeyboardInterrupt


def _prepare_numba_env(out_dir: str) -> None:
    # Process-level parallelism: keep each kernel single-threaded to avoid
    # oversubscription. Share one on-disk JIT cache across workers.
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    cache = os.path.join(os.path.abspath(out_dir), ".numba_cache")
    os.makedirs(cache, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", cache)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--schedule",
    "schedule_path",
    required=True,
    type=click.Path(exists=True),
    help="Path to the schedule JSON (method -> {base, ranges}).",
)
@click.option(
    "--n-max", type=int, default=100, show_default=True, help="Maximum Langford order."
)
@click.option(
    "--n-min", type=int, default=3, show_default=True, help="Minimum Langford order."
)
@click.option(
    "--methods",
    "method_names",
    multiple=True,
    type=click.Choice(["pt_ti", "pt_fep", "wl"]),
    help="Methods to run (default: all three).",
)
@click.option(
    "--out-dir",
    default=DEFAULT_OUT,
    show_default=True,
    help="Output directory (must not be inside reference data such as data/).",
)
@click.option(
    "--workers", type=int, default=None, help="Process pool size (default: cpu count)."
)
@click.option(
    "--save-samples",
    is_flag=True,
    default=False,
    help="Also write raw E-sample .npz files (not needed for ln L).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Print the per-n -> params partition and exit.",
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Allow writing into a reference-data directory (e.g. to re-aggregate it).",
)
def main(
    schedule_path,
    n_max,
    n_min,
    method_names,
    out_dir,
    workers,
    save_samples,
    dry_run,
    force,
):
    """Estimate ln L(n) for the Langford count, n-outer over three methods."""
    from .schedule import load_schedule

    methods = list(method_names) if method_names else ["pt_ti", "pt_fep", "wl"]
    schedule_raw = load_schedule(schedule_path)

    if dry_run:
        from .orchestrator import dry_run_text

        click.echo(dry_run_text(schedule_raw, n_min, n_max, methods, save_samples))
        return

    protected = _protected_root(out_dir)
    if protected is not None and not force:
        raise click.ClickException(
            f"Refusing to write into reference data ({protected}). "
            f"Choose another --out-dir, or pass --force to override."
        )

    if workers is None:
        workers = os.cpu_count() or 4

    signal.signal(signal.SIGTERM, _on_term)
    _prepare_numba_env(out_dir)
    from .orchestrator import run_schedule

    run_schedule(schedule_raw, n_min, n_max, methods, out_dir, workers, save_samples)


if __name__ == "__main__":
    main()
