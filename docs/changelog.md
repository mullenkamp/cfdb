# Changelog

## 0.12.2 (2026-12-08)

### Fixed

- **Slice bounds may be numpy integers.** `v[np.int64(10):np.int64(20)]` used to return the whole axis: a bound
  that was not a Python `int` was read as "no bound". Because bounds from `np.searchsorted`, `np.flatnonzero` and
  `argmax` are numpy integers, a windowed read silently read everything, and a remote read downloaded the whole
  axis. Any integer type now works on `[]`, `set`, `select`, `select_loc`, `.loc`, views, and `get_chunk`. That
  includes 0-d integer arrays. A write with numpy bounds usually raised a shape error, but one whose data fitted
  the wider range wrote there: `v[np.int64(3):7] = data` with 7 values wrote cells 0–6.
- **The xarray backend applies slice steps and drops the axis of an integer key.** `isel(x=slice(0, 40, 2))` and
  `thin()` used to return every value. A scalar `isel(time=0)` returned an extra axis of length 1. The
  result's shape then disagreed with its dimensions, and later operations raised `ValueError`. Both now match numpy. A
  stepped result is a copy, so it does not keep the whole range read in memory.

### Changed

- **A slice bound or index that is not an integer raises `TypeError`.** The message names the axis and the value.
  A float or string bound used to be read as "no bound": `v[2.0:5]` returned the whole axis, and
  `v[2.0:5] = data` wrote cells 0–4. Booleans (`True`, `np.True_`) also raise: numpy treats a scalar boolean as a
  mask.
- **A slice step other than 1 raises `NotImplementedError`.** The step used to be dropped silently: `v[::2]`
  returned every value, and `v.loc[a:b:2] = data` wrote every cell in the range. cfdb reads contiguous ranges only.

## 0.12.1 (2026-11-27)

### Fixed

- **`to_netcdf4` exports geometry variables**, so a `ts_ortho` (station) dataset now exports at all.
  Before, any geometry coord or data var raised `AttributeError: 'Point' object has no attribute '_factor'`.
  - A geometry is written as a netCDF string variable of WKT, the form cfdb already stores, on its own
    dimension (`point` for stations). The variable carries `geometry_encoding = "WKT"`.
  - netCDF has no geometry type. Tools that read CF see the strings as text: netCDF4 and xarray read them
    as `str`, and `shapely.from_wkt` turns them back into geometries.
- **`to_netcdf4` leaves out attributes whose value is `None`,** globally and on each variable. netCDF has no
  null, and h5py refused them with `TypeError: Object dtype dtype('O') has no native HDF5 equivalent`.
  Every envlib station dataset failed here (`envlib_product_code = None`).
- **`to_netcdf4` writes a packed variable's `valid_min`, `valid_max` and `valid_range` as packed values,** in
  the stored dtype, as CF (2.5.1, 8.1) and the NUG require. A reader checks a stored value against them
  before unpacking it. Written in physical units, they made netCDF4-python mask every value whose packed form
  was above the physical `valid_max`: on ECan's streamflow, every flow above 1 m³/s. xarray, which ignores
  them, was unaffected. `actual_range` stays physical, as CF defines it.

## 0.12.0 (2026-11-24)

### Added

- **`open_store_dataset(store, name='store')`** opens a dataset read-only on a store the caller
  supplies, instead of a file or an ebooklet remote. An example is ebooklet 0.13's
  `ebooklet.mongo.MongoStore`, which serves a remote dataset from MongoDB.
  - The store provides the read contract: `writable` (False), `get_metadata()`, `get(key)`,
    `load_items(keys)`, `close()` and `sync()`.
  - A writable store, a store without metadata and an unknown `dataset_type` each give a clear
    error, and the store is closed in each case.
  - Writes, `copy()` and `map()` are not supported through a store.

### Changed

- `open_dataset`, `open_edataset` and `open_store_dataset` share one `dataset_type`-to-class table.
  The tables are `DATASET_CLASSES` and `E_DATASET_CLASSES`, read through `dataset_class()`, so a new
  dataset type is added in one place. Behaviour and error messages are unchanged.

### Documentation

- Every code example in the README and the docs now runs as a test, and the shown values are checked. Fixes
  from that: pages import and define what they use and close every dataset; examples on closed or never-opened
  datasets are fixed; the chunk-key format is `{var_name}!{start0}.{start1}...` (it showed commas); the
  dataset-level `iter_chunks`/`groupby`/`map` need the iterated variables to share coordinates; and a known
  issue is flagged: `combine(overlap='first'/'error')` treats disjoint inputs that share an output chunk as
  overlapping.

## 0.11.0 (2026-10-07)

Requires **ebooklet >= 0.11.0**.

### Changed

- **`open_edataset(group_bytes=...)` replaces `num_groups`** (ebooklet 0.11's write-order groups).
  An int packs the chunks new to the remote, in the order they were written, into group objects of
  up to that many bytes, so appending to a dataset uploads only the new chunks; `None` stores one
  object per chunk. Omitted, an existing remote keeps its mode and its recorded `group_bytes`, and a NEW dataset is grouped
  (ebooklet's default, 32 MiB) - previously an omitted `num_groups` meant one object per chunk.
  `num_groups` is forwarded for one release: an explicit `num_groups=None` still means one object per
  chunk; an int raises. Hash-grouped remotes from ebooklet < 0.11 must be moved to the current format
  (see ebooklet's changelog). Until then they cannot be opened at all, not even with `flag='r'`:
  ebooklet raises `UnsupportedFormatError`, whose message gives the steps (`flag='n'`, a full
  replacement, is the one open it allows).
- **The storage mode (grouped or one object per chunk) is fixed per remote.** Against an existing
  remote, a `group_bytes` that asks for the other mode is ignored with a `UserWarning`, and with
  `flag='n'` it raises `ValueError`; call `delete_remote()` first to change the mode.
- **`group_bytes` and the arguments after it are keyword-only** in `open_edataset`. `group_bytes`
  sits where `num_groups` was, so a positional 0.10 call now raises `TypeError` instead of passing
  a group count as a byte target.

## 0.10.0 (2026-09-24)

Requires **cfdb-models >= 0.1.2**. Existing files keep their recorded compression and chunking and
read unchanged; only NEW datasets and variables pick up the new defaults.

### Added

- **Byte-shuffle compression: `zstd_shuffle` and `lz4_shuffle`, with `zstd_shuffle` the new
  default.** Before compressing, each chunk's values are split into byte planes (all low bytes, then
  all high bytes, ...), which zstd compresses much better. Measured on packed WRF grids and packed
  station series: files ~0.72× the size of plain `zstd`, faster compression everywhere, faster
  decompression for chunks above a few thousand elements; numpy only, no new dependency.
  `lz4_shuffle` buys size, not decode speed (plain `lz4` still decodes fastest). Evidence:
  `benchmarks/compression/README.md`. The shuffle uses each variable's stored value width
  (e.g. 2 bytes for a float packed to uint16); only 2-, 4- and 8-byte values are shuffled — 1-byte,
  bool, 16-byte (e.g. `float128`), string and geometry variables are stored unshuffled. Unpacked
  full-precision `float64` with many exactly repeated values can come out up to ~13 % LARGER
  shuffled (still faster to read and write); pass `compression='zstd'` for such data if size matters
  more than speed.
- **`format_version` in the file metadata** (1 for files written by this version; 0 means written
  before the field existed). A file with a higher version is refused with an upgrade message.

### Changed

- **Default chunk size for data variables: 2¹⁸ elements** (a byte target of 2¹⁸ × the stored item
  size: 512 KiB for packed uint16, 1 MiB for 4-byte, 2 MiB for 8-byte), replacing a flat 2 MiB.
  Per-chunk read cost, rechunking under memory pressure and small-selection reads are all best at
  roughly 10⁵–5·10⁵ elements per chunk whatever the item size. Coordinates and string/geometry
  variables keep the 2 MiB target. Evidence: `benchmarks/RESULTS.md`.
- `open_edataset` now defaults `compression_level` to `None` (the defaults table, 1) like
  `open_dataset`. Attaching to an existing dataset always uses its recorded compression.

### Fixed

- **`Dataset.copy()` silently wrote wrong data for a variable whose coordinate had been
  prepended.** Its fast path copied raw chunk bytes under keys aligned to the source's shifted
  chunk grid, while the new file's coordinates start at origin 0; the copy read back as zeros and
  misplaced fragments, with no error. It now copies raw bytes only when every coordinate origin is
  0 and decodes/re-encodes otherwise.
- `merge_into` with an unreadable input raised `UnboundLocalError: opened`, hiding the real error.
- `merge_into` crashed (`IndexError: arrays used as indices must be of integer type`) on any pure
  append along a float coordinate: the insert mask of an empty middle section defaulted to float64.
- `combine`/`merge_into` left already-opened inputs open (and their files locked) when a later
  input failed to open.
- Opening a file that uses a compression this cfdb does not know now says to upgrade cfdb and
  cfdb-models, instead of a bare `Invalid enum value`.

### Compatibility

- cfdb < 0.10 cannot read files written with a `*_shuffle` compression: it refuses them at open
  (`Invalid enum value 'zstd_shuffle'`) rather than returning wrong data. To write files older
  readers can open, pass `compression='zstd'`.

## 0.9.7 (2026-08-25)

### Fixed

- **A stepped `datetime64` coordinate now REFUSES an append/prepend that is off its own grid.**
  It previously accepted one silently.

  `utils._generate_step_fill`'s datetime branch computed `gap = int((end - start) / dt_step)` —
  truncating — and then asserted `np.isclose(gap, round(gap))` on the already-truncated integer,
  which is true for every input. The check could not fail. The float branch validates *before*
  rounding and the integer branch uses modulo; only the datetime branch — the one every time axis
  goes through — was vacuous. It now uses modulo on the timedelta, which is exact because
  `datetime64` differences are integral in the coordinate's own unit.

  **Why this mattered more than it looks.** The failure was silent and self-concealing: the
  off-grid value was appended and the axis went on reporting its declared step, so a coordinate
  could hold 7 h and 1 h gaps while declaring `step=360` (6 h). Nothing downstream re-derives an
  axis from its step, and envlib's validation does not check axis uniformity, so a coordinate that
  lied about its own regularity would pass every gate. Reproduced on 0.9.6: appending `+7 h` to a
  6-hourly axis produced gaps of `[420, 360, 360, 60]` minutes.

  Found while designing a forecast producer, where `forecast_reference_time` carries an explicit
  step so a missed run can be back-filled — but the exposure is general and applies to every
  stepped datetime coordinate, `ts_ortho` time axes included.

  Legitimate on-grid gaps still auto-fill exactly as before.

## 0.9.6 (2026-08-25)

Adds the two forecast dataset types. Requires **cfdb-models >= 0.1.1** (the `Type` enum members),
**cfdb-vars >= 0.2.3** (the coordinate definitions) and **booklet >= 0.12.10**. All three floors are
hard: each older version *satisfies the previous floor*, so an in-place `pip install -U cfdb` keeps
it and the failure surfaces far from its cause.

Designed and dual-blind reviewed as round `ecan-theta-1`.

### New dataset types

- **`ts_forecast`** — `(point, forecast_reference_time, forecast_period)` and **`grid_forecast`** —
  `(x, y, forecast_reference_time, forecast_period)`. Both use a **lead** axis rather than a
  valid-time axis: `(point, init, valid_time)` is ~97 % empty because each run fills only a short
  diagonal band, whereas `(point, init, lead)` is dense. Valid time is `init + lead`.
- New named coordinate constructors `ds.create.coord.forecast_reference_time()` and
  `.forecast_period()` (from cfdb-vars 0.2.3). **`forecast_reference_time` carries CF `axis='T'`;
  `forecast_period` deliberately carries no axis** — CF defines only X/Y/Z/T, and cfdb refuses two
  coordinates sharing an axis.
- ⚠️ **`forecast_period` is a bare integer with a CF `units` attribute; the attribute is REQUIRED,
  is deliberately NOT defaulted, and reading it is mandatory.** cfdb has no timedelta dtype, so adding a lead to a `datetime64` evaluates in the
  *datetime's* unit: against the standard `datetime64[m]` time dtype, `frt[-1] + lead.max()` adds
  **minutes**, silently. Build an explicit `np.timedelta64(lead, units)`.
- ⚠️ **Declare an explicit step on `forecast_reference_time`.** It is what makes recovery of a
  *missed* run possible: the step auto-fills the skipped slot and a later `merge_into` writes into
  it, whereas with no step the merge raises `NotImplementedError: In-place coordinate insertions are
  unsupported`. Note `step=True` infers nothing from the single-value axis the first-ever run
  creates.
- `.interp()` raises `NotImplementedError` on both forecast types. Previously the dispatch `else`
  handed *any* non-`ts_ortho` type a `GridInterp`, which for a 4-D layout built a transpose of the
  wrong length and failed later, mid-iteration, rather than raising.
- No `featureType` is written for `ts_forecast`: CF's discrete-sampling-geometry
  `featureType='timeSeries'` implies one time dimension per station, which a `(point, init, lead)`
  layout is not.

### Fixed

- **`open_dataset` no longer leaks the open store when it rejects a `dataset_type`.** It raised
  after `booklet.open`, with no `try/except`; the leaked handle holds an OS file lock, so a
  subsequent write-open **blocked** rather than failing. The guard now wraps dataset *construction*
  as well as the raise, matching `open_edataset`. This is the path an older cfdb takes when it meets
  a forecast file.
- **netCDF export no longer overwrites an explicit `standard_name` on datetime variables.** It
  assigned `standard_name = 'time'` unconditionally, so an exported `forecast_reference_time` told
  CF readers it was *the* valid time. Now `setdefault`, on all three live sites (both coordinate
  branches and the data-variable branch).
- The geometry-dtype guard in `parse_coord_inputs` keyed on exact `dataset_type == 'grid'`, so
  `grid_forecast` could have taken a Geometry coordinate. It now covers both grid types.
- `TypeError` messages for an unknown `dataset_type` now name all four types and suggest upgrading
  cfdb/cfdb-models, instead of claiming only `"grid"` or `"ts_ortho"` exist.

### Known limitations

- Forecast interpolation is not implemented (it raises); `grid_forecast` has two non-spatial
  dimensions, which the current interpolators do not handle.
- Exporting any dataset with a geometry coordinate to netCDF still fails with `'Point' object has no
  attribute '_factor'` — pre-existing, unrelated to this release, and inherited by `ts_forecast`.

## 0.9.5 (2026-07-21)

Two rounds from the 2026-07-20 rechunkit/cfdb dual-blind code review: the bug-fix round (correctness) and the performance round. Requires the matching rechunkit release (>= 0.6.0 — cfdb calls the new planner parameters and will TypeError on 0.5.1).

### Performance round

- **Groupby-style iteration is dramatically faster.** Iterating a variable in small chunks along one coordinate with full extent along the others (`groupby('time')`, daily `groupby({'time': 'D'})` with non-divisor chunk sizes, `iter_chunks` with flat wide shapes) previously re-read and re-decompressed every overlapping storage chunk per group — measured 27x read amplification and 58 MB/s on the benchmark case. With rechunkit's clipped read planning and batched reads this is now 2.4x planned reads and 552 MB/s (9.6x faster) at the same memory budget, and exactly 1x amplification when the budget accommodates the clipped ideal
- **Rechunking after coordinate prepends no longer re-decompresses neighbouring chunks.** The rechunker now declares the source grid to rechunkit at the real storage-chunk alignment (coordinate origins are folded into rechunkit's phase machinery), so every read maps to exactly one storage chunk: decompression amplification on origin-shifted variables drops from ~3.4x to 1.0x, and the prepended-rechunk benchmark improves ~60%. Yields are byte-identical to the previous implementation on every consumer path (verified); the multi-chunk assembly remains as a tested defensive fallback
- **`max_mem` is now an honest total** (via rechunkit): it bounds the read buffer plus reorder and batch allocations, instead of silently exceeding the budget (previously up to hundreds of times over on wide arrays). The documented exceptions are the irreducible floors and the wide-array pending residual — see the rewritten Memory Model in `docs/concepts/rechunking-internals.md`. In rare tight-budget configurations honesty costs bounded extra reads (never more than brute force)
- Changed: **`Rechunker.rechunk()` and `Rechunker.calc_n_reads_rechunker()` default `max_mem` raised from 2**27 (128 MB) to 2**29 (512 MB)**, matching `iter_chunks`/`groupby`/`map`/`DatasetRechunker` — the clipped ideal path is then reachable for typical full-field iteration patterns
- Fixed: **`Rechunker.calc_ideal_read_chunk_shape/mem` reported wildly inflated numbers for non-divisor targets** (the unclipped LCM — e.g. a 193 GiB "ideal" on a 3 GB array); they now report the extent-clipped shape the rechunker actually uses, at every level including `DatasetRechunker.calc_ideal_read_chunk_mem`
- `Rechunker.calc_n_reads_rechunker` predictions match instrumented read counts on origin-shifted variables and views (same storage-space transform as the rechunker)

### Bug-fix round

- Fixed: **missing chunks read through rechunker-based paths decoded to wrong values for encoded dtypes.** `rechunk()`, `iter_chunks(chunk_shape=...)`, `groupby()`, and netCDF export filled missing chunks with encoded 0 regardless of the dtype's reserved fillvalue — with an explicit nonzero fillvalue a missing chunk decoded to a plausible real value (the offset) instead of NaN, and int-packed dtypes returned `min_value - 1` through these paths while `.data` returned 0. Missing data now reads as the decoded blank (NaN/NaT/0) identically on every path
- Changed: **auto-packed integer dtypes now carry `fillvalue=0`** (encoded 0 was always structurally reserved: `offset = min_value - 1` puts every legitimate value at code ≥ 1). `decode()` maps the reserved code to decoded 0; `encode()` is unchanged, so a legitimate 0 (when `min_value <= 0`) still packs to `1 - min_value` and can never collide with the missing marker (in files or netCDF exports). The fillvalue now round-trips through stored dtype dicts (previously the reconstruction branch dropped it on reopen). **Legacy files** (created before this release; no fillvalue in the stored dtype) keep their old read behavior — a `UserWarning` fires when rechunker/encoded paths read such int-packed variables, since missing chunks there still read as `min_value - 1` (and a rechunk-copy of such a file materializes that value); recreate the variable to adopt the new semantics. `combine()` accepts the old/new fillvalue difference (output adopts the new-style dtype)
- Fixed: **partial chunk writes to int-packed variables with `min_value >= 2` raised** (`integer value(s) outside the encodable range`) — the blank cells of a partially-written chunk went through `encode()`. Writes for packed dtypes now read-modify-write in encoded space: only the user's values are encoded, untouched cells keep their exact stored codes (no decode→re-encode round trip), and unwritten cells remain honestly missing on disk instead of becoming written values. The same fix covers int-packed coordinates with a partial last chunk (`append`/`prepend` raised the same way)
- Fixed: **indexing bounds now follow numpy semantics.** Previously `var[n]` on a length-n variable and `var[-1]` silently returned blank fill data (a phantom chunk), and over-long slices returned phantom-padded arrays (`var[35:60]` on a length-40 variable → 25 values). Now: negative ints wrap (`var[-1]` = last element), out-of-range ints raise `IndexError`, slice bounds clamp to the variable extent exactly like numpy, and fully-out-of-range or descending slices raise `ValueError`. Consequences: `set()` through an over-long slice expects the clamped shape, and `.loc` with a scalar label beyond the coordinate end raises `IndexError` (previously returned a phantom blank)
- Fixed: **`groupby` with month/year periods on a sliced variable view returned wrong groups** — boundaries were computed from the full coordinate but applied view-relative (a Mar–Jun view got Jan–Apr month lengths). Groups are now computed from the view's own coordinate window. (Dataset-level `select().groupby()` was already correct)
- Fixed: **time-period groupby with an enforced `step` ignored calendar alignment** — `{'time': 'D'}` on hourly data starting 06:00 produced fixed 24-value windows each spanning two calendar days, while the same call on a step-less coordinate produced true calendar days. The fast path now additionally requires the first coordinate value to sit on the period boundary and otherwise falls back to calendar groups, so both paths always produce identical groups. Note the documented anchoring rules: single-unit periods are calendar-aligned; multi-count periods (`'7D'`, `'6h'`) anchor at the first coordinate value; `'W'` follows numpy's Thursday-anchored week epoch (use `'7D'` for first-timestamp-anchored weeks)
- Fixed: **creating a data variable with `chunk_shape=None` while a referenced coordinate was still empty** baked a zero chunk shape into the file, making the variable permanently unwritable (`ZeroDivisionError`). This now raises a `ValueError` naming the empty coordinate(s) — pass `chunk_shape` explicitly or fill the coordinate first (see the new guidance in the data-variables guide). Explicit `chunk_shape` values are now also validated (> 0) and accept numpy integers
- Fixed: netCDF export of int-packed variables crashed (`TypeError` computing `scale_factor` from the integer packing's absent factor); such variables now export with `scale_factor = 1.0`, `add_offset`, and `_FillValue = 0`, so external CF readers see missing chunks as masked and unpack written values correctly
- Fixed: **netCDF export of packed datetime variables wrote offset-shifted timestamps** (the packed values were written raw under `units: ... since 1970-01-01`, shifting exported times by the packing offset — decades off). Datetimes now always export as true epoch ticks
- Fixed: `compute_int_and_offset` width selection was off by one — at ranges exactly filling an integer width, the declared `max_value` was unencodable (packed ints raised; packed floats silently decoded the declared max to NaN). Auto-selected widths now reserve room for the fill code; dtypes at exact boundary ranges may select the next width up compared with earlier releases (new files only)
- Fixed: auto-packed datetime dtypes (and integer/float packings given numpy-scalar `min_value`/`max_value`) produced a numpy-typed `offset` that crashed dataset close (`msgspec` cannot encode `numpy.int64`) — packed-datetime variables created via `min_value`/`max_value` were never persistable before this fix
- Changed: `iter_chunks()` yields a fresh blank array for each missing chunk (previously one shared blank was yielded for all missing chunks, so mutating a yielded array in place poisoned later yields). The general yield-lifetime contract is now documented on all chunk generators: consume or copy each yielded array before advancing the generator, and treat yields as read-only
- Changed: `DatasetRechunker.calc_n_reads_rechunker` now sums write counts across variables (matching how reads were already counted), so both numbers measure physical I/O operations for the batch
- Fixed: `Variable.items(decoded=...)` ignored its `decoded` parameter

## 0.9.4 (2026-07-19)

- Fixed (follow-up, same guard): the float branch compares against bounds prepared as exactly-representable values in the data's own dtype (an unrepresentable bound shrinks one ULP toward the valid range) — a naive float32 comparison against `iinfo(uint32).max` promoted the bound to `float32(2**32)`, letting the top ~256-ULP band through to the undefined cast. Native-dtype comparison also keeps this hot per-chunk write path cheap: ~0.1 ms guard overhead per 500k-value chunk (vs ~1.6 ms for a float64-copy approach), with the fillvalue substitution pass skipped entirely for chunks containing no unencodable values; and the packed-**Integer** path now **raises** on values whose scaled representation exceeds the encoded width (previously wrapped modulo the width into plausible ints; ints have no reserved missing value, so mapping to fillvalue is not an option — fail loud). Values inside the width but outside the declared min/max remain the caller's policy, as for floats.
- Fixed: **packed-dtype `encode()` fabricated data for unencodable values.** Writing NaN (or inf, or a finite value outside the `min_value`/`max_value` encoding range, or NaT for packed datetimes) through an int-packed dtype hit numpy's undefined float→integer cast: instead of the documented "out-of-range becomes NaN", values wrapped into plausible in-range numbers (e.g. NaN → 214747.36 on a `precision=4, 0–100000` uint32 encoding; 60.0 → −5.536 on a `−5–55` uint16 one). Worse, the fabricated result differed between numpy's scalar and SIMD code paths, so small arrays could round-trip "correctly" while production-sized arrays corrupted — which is exactly how it evaded the test suite. `encode()` now maps every unencodable value (non-finite, NaT, out-of-range) to the reserved fillvalue before the cast, so they decode back as NaN/NaT as documented. Found by the envlib-ingest-base Phase-7 adversarial review (dual-blind: both reviewers hit the same function from different inputs). Any dataset previously written with NaN-holed arrays through a **uint32+** packing on a SIMD path should be checked for the fabricated constant (`(2147483648 / 10^precision) + offset`); uint16 packings happened to cast NaN→0 (the fillvalue) on x86 and round-tripped correctly by luck — the live esa-sst dataset was verified to be in that category.

## 0.9.3 (2026-07-14)

- Fixed: chained `.loc` access on a temporary variable — `ds[var].loc[...]` (read or write; on datasets, views, and EDatasets alike) crashed with `ReferenceError: weakly-referenced object no longer exists`; only the bound form (`v = ds[var]; v.loc[...]`) worked. The loc indexer is now created per access via a property and holds a strong reference to its variable for the duration of the expression; because it is no longer stored on the variable, no reference cycle is introduced and finalizer/collection timing is unchanged. Found by the envlib esa-sst ingest — the chained form is the natural notebook idiom (`cat.query(...)[0].open()[var].loc[...]`)
- Note for user code: `v.loc` now returns a fresh indexer object on each access (`v.loc is v.loc` is `False`), and assigning to `v.loc` raises `AttributeError`

## 0.9.2 (2026-07-13)

- Changed: `EDataset.push()` now returns ebooklet's `PushResult` (passthrough; requires ebooklet >= 0.10.0): `result.updated`, `result.failures` (failed keys → error strings; pending changes retained for retry), and `bool(result)` = fully-successful push. Previously it returned True/False/dict — note the old partial-failure dict was truthy, so `if ds.push():` misread partial failure as success; any failure is now falsy
- Updated dependency pins: `ebooklet>=0.10.0` (persistent journal, generational storage format 2, typed exceptions, PushResult, offline read mode — see ebooklet's changelog; format-1 remotes need the one-time re-push upgrade described there)

## 0.9.1 (2026-07-12)

- Fixed: `open_edataset` now supports `dataset_type='ts_ortho'` (it used to raise TypeError at create) and returns the class matching the dataset's STORED type for existing remotes (it always returned `EGrid`, even for ts_ortho remotes)
- Changed: in both `open_dataset` and `open_edataset`, the `dataset_type` parameter now applies only when CREATING — existing datasets always open with their stored type and the matching class (previously the class silently followed the parameter, so an existing ts_ortho file opened without the parameter got a Grid-classed object)
- Added public `dataset_type` property (`'grid'` or `'ts_ortho'`) on all dataset classes and views — consumers no longer need to read the private sys-metadata
- Fixed: the in-memory sys-metadata `dataset_type` was a plain string on freshly-created datasets but an enum on reopened ones (msgspec does not coerce on construction); it is now always the enum. On-disk format unchanged
- Fixed: creating a coordinate on a REOPENED dataset crashed with `TypeError: argument of type 'Type' is not iterable` (latent consequence of the string/enum inconsistency above)
- Updated dependency pins: `booklet>=0.12.6` (iterator-contract release; bump happened post-0.9.0 and was previously unchronicled), `ebooklet>=0.9.4` (5xx retry, 404-integrity re-check, and the flag='n' second-push data-loss fix — found by this release's live tier)

## 0.9.0

- Fixed: `EDataset.push()` mid-session used to publish a stale/empty SysMeta (no variables) and no attributes — `push()`/`changes()` now flush all in-memory state to the local file first, so a push at any point publishes exactly the current structure. Pushing remains explicit: nothing is ever pushed automatically on close
- Fixed: `open_edataset` with `'w'`/`'c'` and a fresh local file used to treat an EXISTING remote dataset as create-new, which would overwrite the remote's structure metadata on the next push — the create decision now also checks the remote, so a fresh local file attaches to the existing remote dataset
- Fixed: attributes split-brain — re-accessing a variable could create a second, independent in-memory attrs dict, and close() flushed the stale one last, silently losing newer edits; all attribute access now shares a single dataset-level source of truth
- Fixed: deleting a variable no longer lets its attributes resurrect at close; `attrs.clear()` now persists
- Added public `Dataset.sync()`: flush variable definitions and attributes to the local file without closing (never touches a remote)
- EDataset write sessions that change nothing no longer rewrite the metadata slot at open (previously every session pushed an unchanged metadata object)
- Updated dependency pins: `booklet>=0.12.4`, `ebooklet>=0.9.0`

## 0.6.0

- Added `DatasetRechunker` class for native multivariable rechunking
- Added `rechunker()` method to `DatasetBase` to expose the new multivariable `DatasetRechunker`
- Upgraded `iter_chunks` to use `DatasetRechunker` internally, ensuring optimized synchronization and shared memory budget across variables
- Fixed prepend and append bugs
- Fixed `copy()` dataset issue
- Updated dependencies

## 0.5.0

- Added Xarray backend for `cfdb` (read-only mapping)
- Added time aggregation capabilities (e.g. `groupby(period)`)
- Fixed Geometry insertion order
- Added comprehensive benchmarks

## 0.4.3

- Added `map()` method to `DataVariableView` for parallel chunk processing using multiprocessing
- Added pickling support (`__reduce__`) to `Geometry`, `String`, and `Compressor` classes
- Fixed `Dataset.prune()` to match updated booklet API (removed `reindex` parameter)

## 0.4.2

- Renamed `time` parameter to `iter_dim` in interpolation classes (`GridInterp`, `PointInterp`) and `DataVariableView.interp()` to generalize iteration over any non-spatial dimension
- Fixed API reference docs rendering by correcting mkdocstrings parser from `google` to `numpy`

## 0.3.5

- Updated EDataset with new `num_groups` parameter
- Uses cfdb-vars for variable definitions
- Added variable templates

## Previous Releases

See the [GitHub releases](https://github.com/mullenkamp/cfdb/releases) page for full version history.
