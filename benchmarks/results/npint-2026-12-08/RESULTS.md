# Benchmarks for cfdb 0.12.2: integer-type bounds, step refusal, xarray steps — 2026-12-08

These are the measurements behind the 0.12.2 indexing change (plan: `plans/numpy-int-bounds-plan-2026-12-08.md`).
Every run was on `sky` (128 cores, load about 6–8), pinned to one core with `taskset`. The local machine was too busy
to give stable numbers.

**Method.** Each build is a copy of the `cfdb` package selected with `PYTHONPATH`, on one environment (Python 3.12.3,
numpy 2.3.2, xarray 2026.2.0). `drive.py` runs `bench.py` once per build per round and rotates the build order each
round. `bench.py` takes the best of 7 `timeit` repeats. `report.py` gives each build's median over the rounds as a
ratio to 0.12.1. Beside it stands 0.12.1's own round-to-round spread (max/min), the noise floor. The fixtures come
from `setup_fixtures.py`. The builds were:

- `v0121`: the PyPI 0.12.1 wheel, identical to its git tag apart from tests;
- `cand`: the first candidate (the `type(x) is int` fast path inside `_as_index`);
- `cand_nofast`: `cand` without any fast path;
- `cand_inline`: the fast path inline at each call site (the shipped placement), still with fix A (`get_chunk`
  normalising its `sel`);
- `cand_inline_noA`: `cand_inline` without fix A;
- `cand_staged`: the code as staged before the code review `cfdb-npint-code-1` (fix A dropped);
- `cand_review`: the code as released (the code-review fixes included).

`drive.py` and `report.py` hold the build list of the last run (section 4). Edit `builds` and `cands` to repeat an
earlier one.

## 1. Fast-path placement (6 rounds; `cand`, `cand_nofast`, `cand_inline` against 0.12.1)

| item | 0.12.1 median | 0.12.1 spread | fast path in _as_index | no fast path | inline guards |
|---|---|---|---|---|---|
| normalize_user_key(int) | 140 ns | 1.019 | 1.167 (+23 ns) | 1.834 (+117 ns) | 1.022 (+3 ns) |
| normalize_user_key(slice) | 551 ns | 1.046 | 1.111 (+61 ns) | 1.476 (+263 ns) | 0.994 (-3 ns) |
| normalize_user_key(2-D tuple) | 899 ns | 1.020 | 1.096 (+86 ns) | 1.435 (+391 ns) | 1.015 (+14 ns) |
| index_combo_all(1-D slice) | 574 ns | 1.029 | 1.121 (+69 ns) | 1.473 (+271 ns) | 1.030 (+17 ns) |
| index_combo_all(2-D slices) | 781 ns | 1.045 | 1.170 (+132 ns) | 1.695 (+543 ns) | 1.054 (+42 ns) |
| loc_index_slice(int coord) | 1,892 ns | 1.032 | 1.000 (-0 ns) | 1.003 (+6 ns) | 1.004 (+7 ns) |
| op: v[i] view | 5,735 ns | 1.028 | 1.006 (+37 ns) | 1.027 (+157 ns) | 0.999 (-7 ns) |
| op: v[i].data | 52,412 ns | 1.014 | 1.010 (+550 ns) | 1.042 (+2,193 ns) | 1.003 (+183 ns) |
| op: v[10:20].data | 53,279 ns | 1.018 | 1.007 (+375 ns) | 1.043 (+2,268 ns) | 0.994 (-339 ns) |
| op: v.get_chunk(slice) | 21,503 ns | 1.020 | 1.054 (+1,159 ns) | 1.077 (+1,664 ns) | 1.051 (+1,101 ns) |
| op: ds.select(4 coords) | 33,311 ns | 1.011 | 1.015 (+515 ns) | 1.052 (+1,733 ns) | 0.998 (-83 ns) |
| op: xarray isel(slice).values | 0.11 ms | 1.017 | 1.020 (+2,228 ns) | 1.032 (+3,523 ns) | 1.009 (+1,022 ns) |
| op: combine contiguous 2x2000 (2 get_chunk calls) | 93.81 ms | 1.011 | 0.997 | 0.998 | 1.003 |
| op: combine interleaved 2x200 (400 get_chunk calls) | 25.63 ms | 1.013 | 1.010 | 1.016 | 1.010 |

A fast path inside `_as_index` still paid for the function call. The inline guards remove the cost at function level.
The contiguous `combine` calls `get_chunk` only twice: it groups its inputs into large target chunks. The
interleaved one calls it once per element (`_write_noncontiguous`).

## 2. Fix A bisected (`bench_getchunk.py`, 6 rounds)

| item | 0.12.1 median | 0.12.1 spread | cand_inline (with A) | cand_inline_noA |
|---|---|---|---|---|
| v.get_chunk(slice) | 21,227 ns | 1.015 | 1.044 | 1.006 |
| v.get_chunk((slice,)) | 21,392 ns | 1.015 | 1.056 | 1.005 |
| combine interleaved (400 get_chunk) | 25,584,750 ns | 1.018 | 1.009 | 1.001 |

Fix A cost +1.1 µs per `get_chunk` call (+4–6 %). It was dropped. With the type check in `slice_slice`, numpy
bounds, floats, and steps are already handled in `get_chunk`. What A would have added (negative and over-long bounds
there) is part of the open item "[cfdb] `get_chunk` on a view ignores the view's offset" (envlib `OPEN_WORK.md`).

## 3. The repo's `benchmarks/` suite (`std_ab.py`, 8 alternating rounds, `--backends cfdb`)

Ratio of the candidate before the code review (`cand_final`, identical to `cand_staged`) to 0.12.1, each pass's
`min`, median over rounds:

| operation | small: 0.12.1 median | small: ratio | small: spread | medium: 0.12.1 median | medium: ratio | medium: spread |
|---|---|---|---|---|---|---|
| write_full | 12.144 ms | 1.008 | 1.025 | 187.241 ms | 0.993 | 1.030 |
| write_append | 4.176 ms | 0.995 | 1.024 | 25.316 ms | 0.994 | 1.052 |
| read_full | 1.465 ms | 1.001 | 1.017 | 72.658 ms | 1.004 | 1.017 |
| read_slice_aligned | 0.326 ms | 1.008 | 1.028 | 0.403 ms | 0.990 | 1.110 |
| read_slice_unaligned | 0.463 ms | 1.002 | 1.023 | 0.676 ms | 0.995 | 1.047 |
| iterate_chunks | 1.335 ms | 1.004 | 1.025 | 50.690 ms | 1.005 | 1.013 |
| iterate_rechunked | 1.569 ms | 1.006 | 1.039 | 57.088 ms | 1.002 | 1.013 |
| groupby_7day | 2.590 ms | 1.004 | 1.021 | 71.156 ms | 1.001 | 1.016 |

## 4. The code-review fixes (6 rounds; `cand_staged` and `cand_review` against 0.12.1)

| item | 0.12.1 median | 0.12.1 spread | before review fixes | with review fixes |
|---|---|---|---|---|
| normalize_user_key(int) | 140 ns | 1.055 | 1.011 (+2 ns) | 1.020 (+3 ns) |
| normalize_user_key(slice) | 544 ns | 1.022 | 0.993 (-4 ns) | 1.008 (+5 ns) |
| normalize_user_key(2-D tuple) | 907 ns | 1.015 | 1.002 (+2 ns) | 0.993 (-6 ns) |
| index_combo_all(1-D slice) | 574 ns | 1.062 | 1.026 (+15 ns) | 0.993 (-4 ns) |
| index_combo_all(2-D slices) | 782 ns | 1.037 | 1.034 (+27 ns) | 1.032 (+25 ns) |
| loc_index_slice(int coord) | 1,886 ns | 1.017 | 1.004 (+8 ns) | 1.004 (+8 ns) |
| index_combo_all(int) | 331 ns | 1.032 | 1.016 (+5 ns) | 1.003 (+1 ns) |
| index_combo_all(2-D int, slice) | 721 ns | 1.020 | 1.022 (+16 ns) | 1.013 (+9 ns) |
| _get_raw_chunk(user sel) | 9,693 ns | 1.010 | 0.999 (-7 ns) | 1.004 (+38 ns) |
| _raw_indexing_method(slice) | 53,598 ns | 1.019 | 1.009 (+500 ns) | 1.008 (+445 ns) |
| op: v[i] view | 5,712 ns | 1.022 | 1.004 (+24 ns) | 1.003 (+16 ns) |
| op: v[i].data | 52,454 ns | 1.020 | 0.996 (-199 ns) | 0.997 (-154 ns) |
| op: v[10:20].data | 52,904 ns | 1.011 | 0.998 (-123 ns) | 0.999 (-57 ns) |
| op: v.get_chunk(slice) | 21,609 ns | 1.018 | 0.997 (-58 ns) | 0.994 (-134 ns) |
| op: v.get_chunk(int) | 21,405 ns | 1.011 | 1.000 (-3 ns) | 0.996 (-91 ns) |
| op: ds.select(4 coords) | 33,307 ns | 1.017 | 1.000 (-11 ns) | 0.998 (-69 ns) |
| op: xarray isel(slice).values | 0.11 ms | 1.021 | 1.010 (+1,163 ns) | 1.021 (+2,314 ns) |
| op: xarray isel(int).values | 0.11 ms | 1.038 | 1.003 (+358 ns) | 1.015 (+1,653 ns) |
| op: xarray isel(stepped slice).values | 0.26 ms | 1.012 | 1.006 (+1,693 ns) | 1.006 (+1,557 ns) |
| op: combine contiguous 2x2000 (2 get_chunk calls) | 93.71 ms | 1.019 | 0.996 | 0.997 |
| op: combine interleaved 2x200 (400 get_chunk calls) | 25.83 ms | 1.018 | 0.995 | 0.990 |

The backend method itself, `_raw_indexing_method`, costs the same before and after the review fixes (1.009 and 1.008).
The 1–2 µs moves in the end-to-end xarray rows sit inside 0.12.1's own spread for those rows. A first version of
the stepped-result copy tested the keys with `any(...)` on every read; the released version compares the result's
size with its base array's.
