# Review round `cfdb-npint-code-1` — 2026-12-08

Code review of the staged cfdb 0.12.2 change (integer-type bounds, step refusal, xarray steps; plan
`plans/numpy-int-bounds-plan-2026-12-08.md`). One arm: Fable 5.2 (effort high, 15 min). It built two environments
(Python 3.12 with numpy 2.3.2 and xarray 2026.2.0; Python 3.10 with numpy 2.2.6 and xarray 2025.6.1), added dask,
ran both suites, compared 4,870 key forms between 0.12.1 and the candidate, traced every off-fast-path call over the
unit and docs suites, and ran 11 mutants. Brief and raw output: `~/git/ai-review-harness/results/cfdb-npint-code-1/`.

**Verdict:** no caller raises where 0.12.1 was right, and no changed path still returns wrong data silently. The
trace found no internal caller (`combine`, `merge`, `interp`, `groupby`, the rechunkers, the forecast types, the
netCDF export, `open_store_dataset`) passing a non-int bound or a step.

| # | Finding | Verdict | Change |
|---|---|---|---|
| 1 | Five mutants survive: the origin dropped from a converted start or stop in `slice_slice`, a bool bound through `slice_slice`, a numpy step lost in `.loc`, xarray integer axes dropped with `squeeze()` | **verified** (all five `681 passed`) | tests for `get_chunk` on a prepended 2-D variable, `get_chunk` booleans, a numpy `.loc` step, error messages on axis 1, `IntEnum` bounds, and a length-1 xarray slice with an integer key; 27 of 27 mutants killed after |
| 2 | The changelog's "so `.load()` raised `ValueError`" does not hold in general: a 3-D `isel(t=0).load()` returns without raising on 0.12.1 | **verified** on 0.12.1 (a 2-D case did raise) | reworded |
| 3 | A stepped xarray result is a view that keeps the whole range read in memory | **verified** (result 4,800 bytes, buffer 48,000) | copied when smaller than its base array |
| 4 | `get_chunk` scalar keys still follow the old rules: `np.int64(5)` raises, `True` reads index 1 | **verified** | `index_combo_one` and `index_combo_all` convert scalars with `_as_index` |
| 5 | The groupby chunk override has the same defect | **verified** | already its own item |
| 6 | Now raise where 0.12.1 happened to be right: a step of `1.0`, `True` or `'1'`; `v[True]`; an over-long tuple's error type | accepted (Fable's run; matches the design) | none |
| 7a | The step message carries the ".loc" hint | **verified** | no hint for a step |
| 7b | Step 0 raises `NotImplementedError`, where numpy raises `ValueError` | **verified** | none |
| 7c | `select` messages say "axis 0" and never name the coordinate | **verified** | none |
| 7d | `indexing.md`: "This applies to `.loc` and `select_loc` too" | **disputed**: it follows the step sentence, not the `TypeError` one, but "This" had two possible referents | reworded |
| 7e | `xarray-backend.md`: empty selections raise, unlike numpy | accepted (pre-existing) | noted in the page |
| 7f | The cfdb skill notes still describe 0.12.1 | **verified** | updated after the release |

The performance of the fixes is in `npint-2026-12-08/RESULTS.md`, section 4.
