<!-- Approved by Mike 2026-12-08 after plan review cfdb-npint-plan-1 (benchmarks/results/review-cfdb-npint-plan-1.md); implemented and released as cfdb 0.12.2 (PyPI, 2026-12-08). Rulings after approval, at the step-4 checkpoint: fix A (normalising `sel` in `get_chunk`) was dropped for its cost, +1.1 µs per call, and the fast path was moved inline to each call site (benchmarks/results/npint-2026-12-08/). Code review: benchmarks/results/review-cfdb-npint-code-1.md. -->

# Plan (draft 2): cfdb rejects or correctly applies every slice bound and step (cfdb 0.12.2)

## Core

**Purpose:** a cfdb selection with numpy-integer bounds must select exactly what Python ints select, and a bound or
step cfdb cannot honour must raise instead of being silently dropped, on every path that takes a user key.
Closes the OPEN_WORK item "[cfdb] numpy-integer slice bounds are ignored silently: the whole axis comes back".

**Mechanism (revised after review `cfdb-npint-plan-1`).** One helper, `_as_index`, turns a bound into a plain
`int`: `type(x) is int` returns at once (the healthy path pays one type check); `bool`/`np.bool_` raise; anything
else goes through `operator.index` or raises `TypeError`. It is applied at two layers:
- **the user-key entry**, `_normalize_user_key_one` (`cfdb/indexers.py:165`), for start, stop, step and scalar keys;
- **the shared point**, `slice_slice` (`indexers.py:231`), where every path meets, so a path that skips
  normalisation raises or works instead of reading "no bound" as the whole axis. `index_combo_*` refuse a step.

Three paths the draft missed are fixed too: `get_chunk(sel)` normalises its `sel` (A); `loc_index_slice` keeps the
step so the refusal sees it (B); the xarray backend reads the contiguous range and applies the step in numpy, and
drops the axis of an integer key (C, D: both wrong data today, and D2 alone would turn C into errors).

**Evidence before the plan.** Outside anchor (ran, numpy 2.3.2): numpy accepts any `__index__` integer as a bound
and raises `TypeError` for float or string bounds. Both review arms and I reproduced the defect and A–D on cfdb
0.12.1. No data profile: no data is touched.

**Top risks.** (1) Performance: these are hot paths. Every fix is benchmarked on its own and in the operations
where its cost is the largest share, and the result is weighed against the fix's benefit with Mike before tests
and docs are finished (steps 3–4). (2) Behaviour change: non-integer bounds, steps other than 1, and booleans now
raise. (3) `get_chunk` is called once per output chunk inside `combine` (`combine.py:374–406`), the one per-chunk
path these fixes touch.

## Decisions (ruled by Mike 2026-12-08, after the review synthesis)

- **D1** `TypeError` for a non-integer bound or key. The message names the axis and value; it points to `.loc` for
  a float or string, and says "advanced indexing is not supported" for a list, array or Ellipsis.
- **D2** Steps of `None` or `1` (any integer type) are accepted; any other step raises `NotImplementedError`, on
  `[]`, `set`, `select`, `.loc`, `select_loc` (B) and `get_chunk`. The xarray backend applies steps itself (C).
- **D3 (revised)** `bool` and `np.bool_` keys and bounds raise `TypeError` (both arms' lean; on numpy 2.0–2.2
  `operator.index(np.True_)` is 1, so "unchanged" was not true). *Strike at approval to keep Python `bool` as 1.*
- **D4** The groupby numpy-int override (`main.py:370`, `support_classes.py:1698`): its own OPEN_WORK item.
- **E** The type check also goes in `slice_slice`. **Fast path** `type(x) is int` is part of the design.
- **Performance acceptance:** no fixed threshold. The measured cost of each fix is weighed against its benefit,
  with Mike, at the checkpoint in step 4.
- **Out of scope, filed as items:** `get_chunk` on a view ignores the view's offset (L; A normalises against
  `self.shape`, which is right for a full variable and leaves the view case as it is today); the harness's
  `/staging` exposing a repo's `.venv`.

## Steps (all in `~/git/cfdb-repos/cfdb`, branch `dev`)

1. **Core tests first**, required to fail on the unmodified tree (`cfdb/tests/test_indexing_semantics.py`,
   reusing `ds1d` and `ds2d_prepended`; xarray cases in `cfdb/tests/test_xarray_backend.py`). Each compares
   against the same call with Python ints, requiring identical shapes and values:
   - numpy bounds (`np.int64`, `np.int32`, `np.uint16`, 0-d array) in start only, stop only and both, including
     negative and both-numpy over-long bounds, on DataVariable and Coordinate `[]`, a view of a view, the 2-D
     prepended variable with a numpy int in a non-first tuple position, `set` (tuple keys), `ds.select` and the
     **view-level `select`** (`main.py:1018`; a mutant removing it survives today's whole suite);
   - `get_chunk` with numpy bounds and a negative start (A);
   - stepped `.loc`, `select_loc` and `get_chunk` raise (B, D2);
   - xarray `isel` with a step, `thin`, and a scalar `isel` followed by `.load()` match numpy (C, D).
2. **Fix** in `cfdb/indexers.py` (`_as_index`, `_normalize_user_key_one`, `slice_slice`, `index_combo_*`,
   `loc_index_slice`), `cfdb/support_classes.py` (`_get_raw_chunk` normalises a user `sel`), and
   `cfdb/xarray_backend.py` (`_raw_indexing_method`). About 30 lines. Unit suite green.
3. **Benchmark**, in scratch copies outside the repo, on this machine, with nothing else heavy running. Three
   builds on one environment, swapped by `PYTHONPATH`: PyPI 0.12.1, the candidate, and the candidate without the
   fast path. `timeit`, best of 7, five alternating rounds per build; each ratio reported next to 0.12.1's own
   round-to-round spread.
   - **Per fix, in nanoseconds:** `normalize_user_key` (int, slice, 2-D tuple), `index_combo_all`,
     `loc_index_slice`, `_get_raw_chunk`, `_raw_indexing_method`.
   - **Operations where the cost is the largest share:** creating a `v[i]` view; `v[i].data` on a small cached
     chunk; `ds.select` on a dataset with several coordinates; `combine(overlap='first')` over 1-D inputs with
     many tiny chunks (the per-chunk `get_chunk` path); a loop of small xarray `isel` reads.
   - If an operation moves outside the noise, bisect it by fix (a copy with that fix reverted).
4. **Checkpoint with Mike:** the benchmark table per fix, next to what each fix buys (which wrong-data case it
   closes and how often it would bite). Mike rules which fixes ship. Nothing below starts before that.
5. **Finish the tests** for the fixes that ship: `pytest.raises(..., match=...)` on the new messages for float,
   `np.float64` and string bounds in start **and** stop, a float scalar key, steps, `bool` and `np.bool_`. Tests
   that cannot fail first (a float scalar already raises; `step=1` is dropped harmlessly today) are kept as
   regression guards and labelled as such.
6. **Mutants** (copies, `PYTHONDONTWRITEBYTECODE=1`, `__pycache__` purged): revert each conversion alone (start,
   stop, scalar, step), the refusal alone (pass-through and return-`None` variants), a silently ignored bad stop,
   the `slice_slice` check, the `get_chunk` normalisation, the `.loc` step pass-through, the view-level `select`
   normalisation, the xarray step and the xarray squeeze. Each must turn a test red.
7. **Docs and release prep.** `docs/guide/indexing.md`: bounds may be any integer type; non-integer bounds, steps
   other than 1 and booleans raise. `docs/guide/xarray-backend.md`: stepped and scalar `isel` now work (check its
   line-60 example runs). Changelog 0.12.2: Fixed (numpy bounds; `get_chunk`; xarray steps and scalar keys);
   Changed (what now raises; writes were also affected before, e.g. `v[2.0:5] = …` wrote cells 0–4). Version bump.
   Standard `benchmarks/` A/B against 0.12.1.
8. **File the out-of-scope items:** in `envlib/OPEN_WORK.md` "[cfdb] A numpy-integer groupby chunk override skips
   the mixed-period guard" and "[cfdb] `get_chunk` on a view ignores the view's offset"; in
   `ai-review-harness/OPEN_WORK.md` "[harness] `/staging` exposes the scope's `.venv`".
9. **Leave the source staged** for Mike's review with a guided walkthrough. The pre-existing `uv.lock` change in
   the cfdb tree is not touched. Release is Mike's manual publish; afterwards verify on PyPI, diff the wheel against
   the reviewed commit, and close the OPEN_WORK item. No dependency floors are raised.

## Verification

- Unit suite (`uv run pytest cfdb/tests --ignore=cfdb/tests/test_edataset.py`) before and after, runtime reported
  (baseline about 4.6 s); new tests add well under a second.
- Core tests fail on the unmodified tree (step 1); every mutant turns a test red (step 6).
- Docs tests pass. `ruff` and `black`: no new findings in the touched files (`indexers.py` already has 35).
- Benchmark table delivered at the checkpoint (step 4), and the standard A/B before release.

## Review

- Plan review `cfdb-npint-plan-1` done (Fable 5.2, Sonnet 5.5); this draft applies Mike's rulings on its synthesis.
- **Code review** to be nominated after implementation: triggers 1 and 3 (the refusals are the deliverable, and
  one author writes the tests and the fix). Launched only on Mike's go.
