"""
One benchmark pass for whichever cfdb build is first on PYTHONPATH. Prints one JSON line:
{label: seconds per call (best of REPEAT)}. Run by drive.py, alternating builds.
"""
import json
import pathlib
import shutil
import sys
import tempfile
import threading
import timeit

import numpy as np
import xarray as xr

import cfdb
from cfdb import indexers
from cfdb.xarray_backend import CfdbBackendArray, CfdbBackendEntrypoint

REPEAT = 7
TARGET = 0.05  # seconds per repeat for the auto-scaled micro and op timings

fix = pathlib.Path(sys.argv[1])
results = {'_cfdb_file': cfdb.__file__, '_cfdb_version': cfdb.__version__}


def best(fn, number=None):
    t = timeit.Timer(fn)
    if number is None:
        number, _ = t.autorange()
        number = max(1, int(number * TARGET / 0.2))
    return min(t.repeat(repeat=REPEAT, number=number)) / number


# --- per function (micro)
int_coord = np.arange(1000)
results['normalize_user_key(int)'] = best(lambda: indexers.normalize_user_key(5, (40,)))
results['normalize_user_key(slice)'] = best(lambda: indexers.normalize_user_key(slice(10, 20), (40,)))
results['normalize_user_key(2-D tuple)'] = best(lambda: indexers.normalize_user_key((5, slice(2, 9)), (20, 30)))
results['index_combo_all(1-D slice)'] = best(lambda: indexers.index_combo_all((slice(10, 20),), (0,), (40,)))
results['index_combo_all(2-D slices)'] = best(
    lambda: indexers.index_combo_all((slice(1, 4), slice(2, 9)), (0, 0), (20, 30))
)
results['loc_index_slice(int coord)'] = best(lambda: indexers.loc_index_slice(slice(100, 200), int_coord))
results['index_combo_all(int)'] = best(lambda: indexers.index_combo_all(5, (0,), (40,)))
results['index_combo_all(2-D int, slice)'] = best(lambda: indexers.index_combo_all((3, slice(2, 9)), (0, 0), (20, 30)))

with cfdb.open_dataset(fix / 'ds1.cfdb') as ds:
    v = ds['v']
    _ = v.data  # warm the file cache
    results['_get_raw_chunk(user sel)'] = best(lambda: v._get_raw_chunk((slice(220, 225),)))
    backend = CfdbBackendArray(v, v.dtype.dtype_decoded, v.shape, threading.Lock())
    results['_raw_indexing_method(slice)'] = best(lambda: backend._raw_indexing_method((slice(210, 220),)))

    # --- operations where the added cost is the largest share
    results['op: v[i] view'] = best(lambda: v[5])
    results['op: v[i].data'] = best(lambda: v[5].data)
    results['op: v[10:20].data'] = best(lambda: v[10:20].data)
    results['op: v.get_chunk(slice)'] = best(lambda: v.get_chunk(slice(220, 225)))
    results['op: v.get_chunk(int)'] = best(lambda: v.get_chunk(222))

with cfdb.open_dataset(fix / 'ds4.cfdb') as ds:
    sel = {'a': slice(2, 8), 'b': slice(0, 10), 'c': 3, 'd': slice(5, None)}
    results['op: ds.select(4 coords)'] = best(lambda: ds.select(sel))

xds = xr.open_dataset(fix / 'ds1.cfdb', engine=CfdbBackendEntrypoint)  # cfdb is on PYTHONPATH, not installed
xv = xds['v']
results['op: xarray isel(slice).values'] = best(lambda: xv.isel(x=slice(210, 220)).values)
results['op: xarray isel(int).values'] = best(lambda: xv.isel(x=215).values)
results['op: xarray isel(stepped slice).values'] = best(lambda: xv.isel(x=slice(0, 1000, 10)).values)
xds.close()

# --- combine (writes a new output each run)
tmp = pathlib.Path(tempfile.mkdtemp(dir=fix))
counter = iter(range(10**6))


def run_combine(names):
    out = tmp / f'out{next(counter)}.cfdb'
    inputs = [cfdb.open_dataset(fix / f'{n}.cfdb') for n in names]
    try:
        cfdb.combine(inputs, out, overlap='first').close()
    finally:
        for d in inputs:
            d.close()


results['op: combine contiguous 2x2000 (2 get_chunk calls)'] = best(lambda: run_combine(('c1', 'c2')), number=1)
results['op: combine interleaved 2x200 (400 get_chunk calls)'] = best(lambda: run_combine(('i1', 'i2')), number=1)
shutil.rmtree(tmp)

print(json.dumps(results))
