"""Create the read-only fixture datasets once (with the candidate build); every build reads the same files."""
import pathlib
import sys

import numpy as np

import cfdb
from cfdb import dtypes

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
f64 = dtypes.dtype('float64')

# 1-D: 1000 values, chunks of 100
with cfdb.open_dataset(out / 'ds1.cfdb', flag='n') as ds:
    ds.create.coord.generic(name='x', data=np.arange(0.0, 1000), chunk_shape=(100,), step=1.0)
    dv = ds.create.data_var.generic(name='v', coords=('x',), dtype=f64, chunk_shape=(100,))
    for start in range(0, 1000, 100):
        dv[start : start + 100] = np.arange(float(start), float(start + 100))

# 4 coordinates of 20, for Dataset.select
with cfdb.open_dataset(out / 'ds4.cfdb', flag='n') as ds:
    for name in 'abcd':
        ds.create.coord.generic(name=name, data=np.arange(0.0, 20), chunk_shape=(10,), step=1.0)
    dv = ds.create.data_var.generic(name='v', coords=tuple('abcd'), dtype=f64, chunk_shape=(10, 10, 10, 10))
    dv[:] = np.ones((20, 20, 20, 20))

# combine inputs, contiguous: two disjoint appended ranges of 2000 with chunks of 10 (per-chunk get_chunk)
for name, start in (('c1', 0), ('c2', 2000)):
    with cfdb.open_dataset(out / f'{name}.cfdb', flag='n') as ds:
        ds.create.coord.generic(name='x', data=np.arange(float(start), float(start + 2000)), chunk_shape=(10,), step=1.0)
        dv = ds.create.data_var.generic(name='v', coords=('x',), dtype=f64, chunk_shape=(10,))
        dv[:] = np.arange(float(start), float(start + 2000))

# combine inputs, interleaved: even and odd x, 200 each (the per-element _write_noncontiguous path)
for name, start in (('i1', 0), ('i2', 1)):
    with cfdb.open_dataset(out / f'{name}.cfdb', flag='n') as ds:
        x = np.arange(float(start), 400.0, 2.0)
        ds.create.coord.generic(name='x', data=x, chunk_shape=(10,))
        dv = ds.create.data_var.generic(name='v', coords=('x',), dtype=f64, chunk_shape=(10,))
        dv[:] = x

print('fixtures written to', out)
