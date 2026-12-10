# langford_mc

Monte Carlo estimators for the logarithm of the Langford count **L(n)**, with
three independent methods run side by side and combined into a per-n estimate of

```
ell(n) = (ln Gamma(n+1) - ln L(n)) / n
```

L(n) is non-zero only for `n % 4 in {0, 3}`; all other orders are skipped
automatically.

The package estimates `ln L(n)` (and `ell(n)`) with three methods that agree to
within their statistical error:

| key      | method                                            | per-unit scalar          |
|----------|---------------------------------------------------|--------------------------|
| `pt_ti`  | Parallel tempering + thermodynamic integration    | Simpson estimate of `ln L` |
| `pt_fep` | Parallel tempering + forward exponential perturbation | FEP estimate of `ln L` |
| `wl`     | Chained windowed Wang–Landau                      | one walker's `ln L`      |

For each order `n`, every method produces many independent **units** (one PT/FEP
run, or one WL walker). The units are aggregated into a single `(n, method)`
estimate with a shared formula.

---

## Results: estimated Langford numbers L(n)

Estimates of `L(n)` for every valid order `n = 3..100` from the bundled production
run (`data/`). `L̂(n) = exp(mean ln L)`, where the mean is the inverse-variance
(1/SE²) weighted mean of the three methods; the error is `L̂ · SE(mean ln L)`, and
`z = (mean ln L − ln L_exact) / SE`. Exact values for `n ≤ 28` are from
[OEIS A014552](https://oeis.org/A014552).

† Reference value for `n = 31` from [Jourdelune/langford31](https://github.com/Jourdelune/langford31)
(reported in 2026, not peer reviewed); it is used only for comparison, not in any fit.

| n | exact L(n) | estimate L̂(n) | L̂ / exact | z |
|---:|---:|---:|---:|---:|
| 3 | 1 | 1.0004 ± 0.0007 | 1.0004 ± 0.0007 | +0.61 |
| 4 | 1 | 1.0003 ± 0.0014 | 1.0003 ± 0.0014 | +0.19 |
| 7 | 26 | (2.612 ± 0.005) × 10<sup>1</sup> | 1.0047 ± 0.0021 | +2.25 |
| 8 | 150 | (1.495 ± 0.005) × 10<sup>2</sup> | 0.9965 ± 0.0032 | -1.09 |
| 11 | 17,792 | (1.766 ± 0.005) × 10<sup>4</sup> | 0.9924 ± 0.0030 | -2.56 |
| 12 | 108,144 | (1.084 ± 0.005) × 10<sup>5</sup> | 1.0021 ± 0.0043 | +0.49 |
| 15 | 39,809,640 | (3.977 ± 0.023) × 10<sup>7</sup> | 0.9990 ± 0.0058 | -0.17 |
| 16 | 326,721,800 | (3.275 ± 0.016) × 10<sup>8</sup> | 1.0024 ± 0.0050 | +0.48 |
| 19 | 256,814,891,280 | (2.568 ± 0.018) × 10<sup>11</sup> | 1.0000 ± 0.0068 | +0.01 |
| 20 | 2,636,337,861,200 | (2.630 ± 0.019) × 10<sup>12</sup> | 0.9975 ± 0.0073 | -0.34 |
| 23 | 3,799,455,942,515,488 | (3.782 ± 0.036) × 10<sup>15</sup> | 0.9954 ± 0.0096 | -0.48 |
| 24 | 46,845,158,056,515,936 | (4.653 ± 0.037) × 10<sup>16</sup> | 0.9933 ± 0.0079 | -0.84 |
| 27 | 111,683,611,098,764,903,232 | (1.106 ± 0.010) × 10<sup>20</sup> | 0.9899 ± 0.0088 | -1.14 |
| 28 | 1,607,383,260,609,382,393,152 | (1.609 ± 0.015) × 10<sup>21</sup> | 1.0012 ± 0.0094 | +0.13 |
| 31 | 5,894,683,902,597,484,486,903,808 † | (5.875 ± 0.054) × 10<sup>24</sup> | 0.9966 ± 0.0092 | -0.37 |
| 32 | — | (9.797 ± 0.112) × 10<sup>25</sup> | — | — |
| 35 | — | (5.203 ± 0.064) × 10<sup>29</sup> | — | — |
| 36 | — | (9.594 ± 0.117) × 10<sup>30</sup> | — | — |
| 39 | — | (7.272 ± 0.105) × 10<sup>34</sup> | — | — |
| 40 | — | (1.490 ± 0.019) × 10<sup>36</sup> | — | — |
| 43 | — | (1.520 ± 0.027) × 10<sup>40</sup> | — | — |
| 44 | — | (3.398 ± 0.047) × 10<sup>41</sup> | — | — |
| 47 | — | (4.445 ± 0.087) × 10<sup>45</sup> | — | — |
| 48 | — | (1.155 ± 0.017) × 10<sup>47</sup> | — | — |
| 51 | — | (1.904 ± 0.030) × 10<sup>51</sup> | — | — |
| 52 | — | (5.094 ± 0.106) × 10<sup>52</sup> | — | — |
| 55 | — | (1.061 ± 0.019) × 10<sup>57</sup> | — | — |
| 56 | — | (3.197 ± 0.067) × 10<sup>58</sup> | — | — |
| 59 | — | (8.389 ± 0.153) × 10<sup>62</sup> | — | — |
| 60 | — | (2.614 ± 0.054) × 10<sup>64</sup> | — | — |
| 63 | — | (8.202 ± 0.098) × 10<sup>68</sup> | — | — |
| 64 | — | (2.683 ± 0.029) × 10<sup>70</sup> | — | — |
| 67 | — | (1.079 ± 0.012) × 10<sup>75</sup> | — | — |
| 68 | — | (3.729 ± 0.051) × 10<sup>76</sup> | — | — |
| 71 | — | (1.751 ± 0.022) × 10<sup>81</sup> | — | — |
| 72 | — | (6.413 ± 0.082) × 10<sup>82</sup> | — | — |
| 75 | — | (3.505 ± 0.062) × 10<sup>87</sup> | — | — |
| 76 | — | (1.388 ± 0.020) × 10<sup>89</sup> | — | — |
| 79 | — | (8.943 ± 0.130) × 10<sup>93</sup> | — | — |
| 80 | — | (3.808 ± 0.062) × 10<sup>95</sup> | — | — |
| 83 | — | (2.812 ± 0.019) × 10<sup>100</sup> | — | — |
| 84 | — | (1.187 ± 0.008) × 10<sup>102</sup> | — | — |
| 87 | — | (1.043 ± 0.008) × 10<sup>107</sup> | — | — |
| 88 | — | (4.717 ± 0.043) × 10<sup>108</sup> | — | — |
| 91 | — | (4.649 ± 0.039) × 10<sup>113</sup> | — | — |
| 92 | — | (2.200 ± 0.017) × 10<sup>115</sup> | — | — |
| 95 | — | (2.542 ± 0.018) × 10<sup>120</sup> | — | — |
| 96 | — | (1.236 ± 0.011) × 10<sup>122</sup> | — | — |
| 99 | — | (1.601 ± 0.016) × 10<sup>127</sup> | — | — |
| 100 | — | (8.235 ± 0.072) × 10<sup>128</sup> | — | — |

Per-method values of `ln L(n)` and `ell(n)` are in `data/summary.json`; the full
analysis is in `reports/langford_mc.pdf`.

---

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/). From this
directory:

```bash
uv sync          # create/refresh the .venv and install the package + dev deps
```

This installs two console commands into `.venv/bin`: `langford_mc` (run
the estimators) and `langford_mc_compare` (compare two output directories).

Dependencies: `numpy`, `numba`, `click` (runtime); `pytest` (dev). Python `>=3.11`.

---

## Quick start

```bash
# Run the production schedule up to n=12 (a few minutes) and compare it with
# the bundled reference data:
uv run langford_mc \
    --schedule data/production_schedule_v1.json \
    --n-max 12 \
    --out-dir runs/demo \
    --workers 8
uv run langford_mc_compare data runs/demo

# Preview the per-n -> parameter partition without running anything:
uv run langford_mc --schedule <schedule.json> --n-max 100 --dry-run
```

Results stream to stdout per unit, and each `(n, method)` cell is written to disk
the moment its last unit finishes — so partial results are always available and
the run can be stopped (Ctrl-C) and resumed.

To reproduce the full `data/` directory (n = 3..100), see
[Reproducing `data/`](#reproducing-data).

---

## CLI

```
langford_mc --schedule PATH [options]
```

| option            | default          | meaning                                                        |
|-------------------|------------------|----------------------------------------------------------------|
| `--schedule PATH` | (required)       | Schedule JSON (per-method `base` + `ranges`). See below.        |
| `--n-min N`       | `3`              | Lowest Langford order.                                          |
| `--n-max N`       | `100`            | Highest Langford order.                                         |
| `--methods M`     | all three        | Repeatable: `--methods pt_ti --methods wl`. Choices: `pt_ti`, `pt_fep`, `wl`. |
| `--out-dir DIR`   | `runs/latest`    | Output directory. Created if missing; re-using it resumes.     |
| `--workers N`     | CPU count        | Process-pool size.                                             |
| `--save-samples`  | off              | Also write raw E-sample `.npz` files (not needed for `ln L`).   |
| `--dry-run`       | off              | Print the per-n parameter partition and exit.                  |
| `--force`         | off              | Allow writing into reference data (see below).                  |

A directory containing a `.langford-reference` marker file is reference data:
the CLI refuses to write into it, or anywhere below it, unless `--force` is
given. The bundled `data/` carries this marker. (Pointing `--out-dir` at `data/`
with `--force` would only re-aggregate it: every unit is already in its
`state.json`, so nothing is recomputed, but the result files are rewritten.)

```
langford_mc_compare REF_DIR NEW_DIR
```

Compares two output directories: per-unit `ln L` from `state.json` (matched on
method, n, seed and run index), and per-cell `ell` from `summary.json` (cells
complete in both). Only what both directories contain is compared, so a partial
run can be checked against `data/`.

---

## The schedule file

The schedule assigns per-n-range hyper-parameters to each method. A given `n`
uses the **first range whose `n_max >= n`**; the resolved parameters are the
method's `base` overlaid with that range's overrides. Keys starting with `_` are
treated as comments.

```json
{
  "pt_ti": {
    "base": { "beta_max": 25.0, "ladder_power": 1.5, "n_local_per_sweep": "10n",
              "burn_in_frac": 0.3, "thinning": 50,
              "seeds": [42, 12345, 67890, 11111, 33333], "runs_per_seed": 4 },
    "ranges": [
      { "n_max": 28,  "K": 48, "n_sweeps": 50000 },
      { "n_max": 100, "K": 96, "n_sweeps": 1585000 }
    ]
  },
  "pt_fep": { "base": { ... }, "ranges": [ { "n_max": 100, "M": 48, "beta_max": 12.0, "n_sweeps": 690000 } ] },
  "wl":     { "base": { ... }, "ranges": [ { "n_max": 100, "width": 20, "overlap": 8 } ] }
}
```

The locked production schedule lives at
`data/production_schedule_v1.json`.

### Parameters per method

- **pt_ti** (`PtTiParams`): `K`, `n_sweeps`, `beta_max`, `ladder_power`,
  `n_local_per_sweep` (`"10n"` -> `10*n`), `burn_in_frac`, `thinning`, `seeds`,
  `runs_per_seed`. Units per n = `len(seeds) * runs_per_seed`.
- **pt_fep** (`PtFepParams`): same as pt_ti but `M` replaces `K`.
- **wl** (`WlParams`): `width`, `overlap`, `flat_frac`, `check_sweeps`,
  `lnf_final`, `descend_budget` (`0` -> auto `500*(2n)`), `max_steps`, `walkers`,
  `base_seed`, `seed_stride`. Units per n = `walkers`.

---

## Output layout

```
<out-dir>/
  state.json                 # unified checkpoint (every completed unit)
  summary.json               # combined per-n table across methods (+ OEIS |z|)
  schedule_used.json         # resolved per-range params actually run (provenance)
  pt_ti/results_pt_ti.json   # { n: CellResult } for this method
  pt_fep/results_pt_fep.json
  wl/results_wl.json
  raw_samples/               # only with --save-samples
```

A `CellResult` (one per `(n, method)`):

```json
{
  "n": 12, "method": "pt_ti",
  "lnL_mean": 11.5908, "lnL_se": 0.0087, "lnL_sd": 0.039,
  "ell": 0.6997, "ell_se": 0.00072, "n_samples": 20,
  "diagnostics": { "accept_min": 0.42, "K": 48, "n_sweeps": 50000, "beta_max": 25.0 }
}
```

`summary.json` rows carry each method's `lnL_mean/lnL_se/ell/ell_se/n_samples`,
plus `oeis_abs_z` and `oeis_lnL` where the exact count is known (`n <= 28`).

### Aggregation

For each `(n, method)`, the finite per-unit `ln L` values are combined (in a
fixed sorted order, so the mean is deterministic):

```
mean    = sum / N
sd      = sqrt( sum (x - mean)^2 / (N - 1) )      # ddof=1; sd = se = 0 if N == 1
se      = sd / sqrt(N)
ell     = (ln Gamma(n+1) - mean) / n
ell_se  = se / n
n_samples = number of finite units
```

Non-finite units (a NaN WL walker, or a `-inf` FEP run) are dropped before
aggregation.

---

## Reproducing `data/`

`data/` holds the reference production run: the three methods for every valid
order n = 3..100 under `data/production_schedule_v1.json`, without raw samples.

| file | content |
|---|---|
| `production_schedule_v1.json` | the input schedule |
| `state.json` | every unit's `ln L` (3600 units: 1000 PT-TI, 1000 PT-FEP, 1600 WL walkers) and the environment it ran in |
| `pt_ti/`, `pt_fep/`, `wl/results_*.json` | per-`(n, method)` cells |
| `summary.json` | all methods side by side, with OEIS `|z|` for n <= 28 |
| `schedule_used.json` | the parameters actually resolved for each n |

It was computed with Python 3.14, numpy 2.4.6 and numba 0.65.1 (recorded in
`state.json`). It is a re-run of the earlier v18 production run (numba 0.60.0)
with this package: the per-unit values agree with v18 exactly or to within
1e-13.

The `_README`, `_provenance` and `_notes` fields of `production_schedule_v1.json`
are kept exactly as written when the schedule was frozen. They refer to the reports
of the preliminary experiments (`data/calib/`, `data/probe/`, `data/tune/`) and to a
script (`schedule_orchestrator.py`) from the original development tree, none of which
are part of this repository, and the numba version they give (0.60.0) is that of the
original v18 run. Keys starting with `_` are comments and do not affect a run.

### Steps

```bash
uv sync
uv run langford_mc \
    --schedule data/production_schedule_v1.json \
    --n-min 3 --n-max 100 \
    --out-dir runs/repro \
    --workers 8
uv run langford_mc_compare data runs/repro
```

The run is resumable: if it stops, run the same command again and completed
units are skipped. `langford_mc_compare` can be run at any point to check the
units finished so far.

### Cost

The units recorded in `data/state.json` add up to about **560 CPU-hours**
(PT-TI 437 h, PT-FEP 104 h, WL 21 h). Almost all of it is at large n: a single
PT-TI unit at n = 99 or 100 takes about 1.9 hours, a PT-FEP unit about
0.45 hours. With 8 workers expect roughly three days of wall time; the exact
figure depends on the machine. Smaller `--n-max` values are far cheaper
(n <= 12 takes minutes).

### What to expect

The kernels are seeded deterministically, so every unit follows the same Markov
chain as in `data/`:

- WL walkers reproduce `ln L` exactly.
- PT-TI and PT-FEP units reproduce `ln L` exactly or differ in the last bits
  (|diff| around 1e-15 to 1e-13), depending on CPU and library build.
- Cell `ell` values therefore agree far below their standard error.

Example output of `langford_mc_compare data runs/repro` for `--n-max 8`:

```
Per-unit ln L (state.json)
method    compared  identical   max |diff|
pt_fep          80         41     1.78e-15
pt_ti           80         40     1.78e-15
wl             128        128            0

Per-cell ell (summary.json)
method       cells   max |diff|  max |diff|/se
pt_fep           4     3.33e-16       8.54e-13
pt_ti            4     5.55e-16       1.15e-12
wl               4     2.22e-16       8.14e-14
```

---

## Execution model

- **n-outer, method-inner.** Units are built for every `(n, method)` in
  ascending-n order. The most expensive order (`n_max`) is naturally last, so
  smaller n finish and stream out first.
- **Unit-grain parallelism.** All units across all n are submitted to a single
  persistent process pool (`spawn`) and pulled with `imap_unordered`. While the
  long large-n runs drain, units from other n / methods keep the remaining cores
  busy. Per n there are typically `20 + 20 + 32 = 72` units.
- **Streaming + resume.** Every completed unit is recorded in `state.json`
  (atomic write). A cell is aggregated and written as soon as its last unit
  finishes. Re-running with the same `--out-dir` skips already-completed units,
  so the run is fully resumable and stoppable.

`state.json` records the `numba` / `numpy` / `python` versions; resuming under a
different environment prints a warning (per-unit values are only bit-comparable
within the same environment).

---

## Reproducibility

Seeds are derived deterministically in the main process (see `rng.py`):

- PT/FEP: `run_seed(seed, run_idx)` advances a fresh `random.Random(seed)` by
  `run_idx` draws, then draws once. This depends only on `(seed, run_idx)` and is
  identical to consuming one `Random(seed)` sequentially.
- WL: `wl_walker_seed(base_seed, stride, w) = base_seed + stride * w`.

The numba kernels seed their internal RNG from these values, so a given
`(method, n, seed, run_idx)` always produces the same `ln L`.

---

## Package layout

```
src/langford_mc/
  kernels/            # numba @njit MCMC kernels (the reproducibility-critical core)
    pt_ti.py  pt_fep.py  wl.py
  methods/            # uniform Method surface per estimator + run_unit dispatcher
    pt_ti.py  pt_fep.py  wl.py  __init__.py
  types.py            # frozen dataclasses: *Params, WorkUnit, UnitResult, CellResult
  langford.py         # exact counts, valid orders, ell_of, ladder, helpers
  rng.py              # seed derivation
  stats.py            # the single aggregate()
  schedule.py         # schedule parsing + per-n parameter resolution
  checkpoint.py       # unified state.json (load / record / resume)
  executor.py         # process pool + top-level worker + JIT warmup
  orchestrator.py     # the n-outer streaming driver
  runtime.py          # per-worker config (raw-output dir)
  cli.py              # click entry point (langford_mc)
  compare.py          # click entry point (langford_mc_compare)
```

Each method module exposes the same surface — `NAME`, `LABEL`, `make_params`,
`build_units`, `run_unit`, `reduce_diagnostics` — so the orchestrator treats all
three uniformly. The `ln L` scalar (PT-TI Simpson, PT-FEP, or a WL walker) is the
single unifying value that makes aggregation method-agnostic.

### Library use

```python
from langford_mc.schedule import load_schedule
from langford_mc.orchestrator import run_schedule

raw = load_schedule("schedule.json")
results = run_schedule(raw, n_min=3, n_max=12,
                       method_names=["pt_ti", "pt_fep", "wl"],
                       out_dir="runs/lib", workers=8, save_samples=False)
# results[method][n] -> CellResult
```

---

## Development

```bash
uv sync
uv run pytest -q
```

Tests (`tests/test_orchestrator_repro.py`, a few minutes):

- a small end-to-end run (n <= 8) agrees with the production data
  (`data/summary.json`) within standard error, and with the exact OEIS counts;
- aggregation is deterministic (two runs give identical means).

The CLI sets `NUMBA_NUM_THREADS=1` (parallelism is at the process level) and a
shared `NUMBA_CACHE_DIR` under the output directory, so workers share one
on-disk JIT cache.
