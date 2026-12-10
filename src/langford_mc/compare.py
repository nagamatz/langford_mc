"""Compare two output directories unit by unit and cell by cell.

Usage::

    langford_mc_compare data runs/repro

Units are matched on (method, n, seed, run_idx) from each ``state.json``; cells
on (method, n) from each ``summary.json``. Only units / cells present in both
directories are compared, so a partial run can be checked against the full
reference data.
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict

import click


def _load(path: str):
    with open(path) as f:
        return json.load(f)


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def _diff(a: float, b: float) -> float:
    if math.isnan(a) or math.isnan(b):
        return math.inf
    return abs(a - b)


def _env(state) -> str:
    return ", ".join(f"{k} {v}" for k, v in state.get("env", {}).items())


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("ref_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("new_dir", type=click.Path(exists=True, file_okay=False))
def main(ref_dir: str, new_dir: str) -> None:
    """Compare NEW_DIR against REF_DIR (e.g. data/)."""
    ref = _load(os.path.join(ref_dir, "state.json"))
    new = _load(os.path.join(new_dir, "state.json"))
    click.echo(f"ref env: {_env(ref)}")
    click.echo(f"new env: {_env(new)}")

    click.echo("\nPer-unit ln L (state.json)")
    click.echo(f"{'method':<8}{'compared':>10}{'identical':>11}{'max |diff|':>13}")
    stats = defaultdict(lambda: [0, 0, 0.0])
    for key, u in new["units"].items():
        r = ref["units"].get(key)
        if r is None:
            continue
        s = stats[u["method"]]
        s[0] += 1
        if _same(u["ln_L"], r["ln_L"]):
            s[1] += 1
        else:
            s[2] = max(s[2], _diff(u["ln_L"], r["ln_L"]))
    for method in sorted(stats):
        n, same, worst = stats[method]
        click.echo(f"{method:<8}{n:>10}{same:>11}{worst:>13.3g}")
    if not stats:
        click.echo("  (no common units)")

    ref_sum = os.path.join(ref_dir, "summary.json")
    new_sum = os.path.join(new_dir, "summary.json")
    if os.path.exists(ref_sum) and os.path.exists(new_sum):
        click.echo("\nPer-cell ell (summary.json)")
        click.echo(f"{'method':<8}{'cells':>10}{'max |diff|':>13}{'max |diff|/se':>15}")
        ref_rows = {row["n"]: row for row in _load(ref_sum)["rows"]}
        cells = defaultdict(lambda: [0, 0.0, 0.0])
        for row in _load(new_sum)["rows"]:
            r_row = ref_rows.get(row["n"])
            if r_row is None:
                continue
            for method, c in row.items():
                if not isinstance(c, dict) or method not in r_row:
                    continue
                r = r_row[method]
                if c.get("n_samples") != r.get("n_samples"):
                    continue  # cell incomplete in one of the runs
                d = _diff(c["ell"], r["ell"])
                se = max(r.get("ell_se") or 0.0, 1e-300)
                s = cells[method]
                s[0] += 1
                s[1] = max(s[1], d)
                s[2] = max(s[2], d / se)
        for method in sorted(cells):
            n, worst, worst_z = cells[method]
            click.echo(f"{method:<8}{n:>10}{worst:>13.3g}{worst_z:>15.3g}")
        if not cells:
            click.echo("  (no common complete cells)")


if __name__ == "__main__":
    main()
