# Review round `cfdb-npint-plan-1` — 2026-12-08

Plan review of the first draft of "cfdb accepts numpy-integer slice bounds and keys (cfdb 0.12.2)". The approved
plan is `plans/numpy-int-bounds-plan-2026-12-08.md`, and the first draft is preserved verbatim in the brief. Two
blind, parallel arms on the same brief; scope: the `cfdb` repo. Arms: Fable 5.2 (effort high, 30 commands, 11 min)
and Sonnet 5.5 (effort xhigh, 47 commands, 14 min), neither using subagents. Both built the environment, drove
cfdb's own API on 0.12.1 and on a copy with the draft fix applied, and ran the draft's tests and mutants. Brief and
raw output: `~/git/ai-review-harness/results/cfdb-npint-plan-1/`.

Verdicts: **verified** = reproduced by the author; **disputed** = argued, not settled by a run; **accepted** = not
independently re-run (the reason is given).

The draft put the whole fix in `_normalize_user_key_one`, on the claim that every user key enters there. Both arms
refuted that claim.

| # | Finding | Arms | Verdict | Change |
|---|---|---|---|---|
| A | `Variable.get_chunk(sel)` skips normalisation: numpy bounds return chunk 0, and a negative start returns NaN | F, S | **verified** (`get_chunk(slice(np.int64(20), np.int64(25)))` returned values 0–9) | numpy bounds there handled by E; the rest left for the item "[cfdb] `get_chunk` on a view ignores the view's offset" after A's cost was measured |
| B | `.loc` and `select_loc` drop the step before the step check sees it; a stepped `.loc` write fills the whole range | F, S | **verified** (`loc[10.0:20.0:2]` returned shape `(10,)`) | `loc_index_slice` passes the step on |
| C | The xarray backend drops steps: `isel(x=slice(0, 40, 2))` and `thin` return every value | F, S | **verified** | the backend reads the range, then applies the step in numpy |
| D | xarray: a scalar `isel` keeps a length-1 axis, so the result's shape disagrees with its dimensions | F, S | **verified** | the backend drops each integer key's axis |
| E | `slice_slice` still reads any non-int bound as "no bound", so the next path that skips normalisation fails silently | F, S | **verified** (A and B are instances) | the same type check and step refusal in `slice_slice` |
| F | Test gaps: a mutant removing the view-level `select` normalisation survives the whole suite; no test puts the bad value in the stop; string and float refusals pass on incidental `TypeError`s; 3–4 planned tests cannot fail first | F, S | **verified** for the view-select mutant (`496 passed`); the rest accepted (both arms ran it) | tests for a bad stop and the view-level `select`, `match=` on messages, guards labelled |
| G | Keeping booleans unchanged is not neutral: `operator.index(np.True_)` returns 1 on numpy 2.0–2.2 | S | **verified** on numpy 2.2.6 | `bool` and `np.bool_` raise `TypeError` |
| H | The planned `v[i]` benchmark cannot see a cost of tens of nanoseconds; time `normalize_user_key` directly | F, S | accepted (timings are the arms') | function-level timings added; see `npint-2026-12-08/RESULTS.md` |
| I | The ".loc" hint in the message is wrong for list or array keys | F, S | **verified** by reading | separate "advanced indexing" hint |
| J | `ruff` already reports 35 findings in `indexers.py` | S | **verified** | criterion became "no new findings" |
| K | The silent drop also corrupted writes (`v[2.0:5] = zeros(5)` wrote cells 0–4) | F | **verified** later, on 0.12.1 | stated in the changelog |
| L | `get_chunk` on a view ignores the view's offset (pre-existing) | F, S | **verified** | its own item |
| — | The groupby chunk override has the same `isinstance(v, int)` defect (pre-existing) | F, S | **verified** | its own item |
