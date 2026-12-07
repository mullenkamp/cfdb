"""Targeted: get_chunk and the per-element combine, for bisecting fix A. One JSON line per pass."""
import json
import pathlib
import shutil
import sys
import tempfile
import timeit

import cfdb

fix = pathlib.Path(sys.argv[1])
res = {'_cfdb_file': cfdb.__file__}


def best(fn, number):
    return min(timeit.Timer(fn).repeat(repeat=7, number=number)) / number


with cfdb.open_dataset(fix / 'ds1.cfdb') as ds:
    v = ds['v']
    _ = v.data
    res['v.get_chunk(slice)'] = best(lambda: v.get_chunk(slice(220, 225)), 2000)
    res['v.get_chunk((slice,))'] = best(lambda: v.get_chunk((slice(220, 225),)), 2000)

tmp = pathlib.Path(tempfile.mkdtemp(dir=fix))
n = iter(range(10**6))


def run():
    ins = [cfdb.open_dataset(fix / f'{x}.cfdb') for x in ('i1', 'i2')]
    try:
        cfdb.combine(ins, tmp / f'o{next(n)}.cfdb', overlap='first').close()
    finally:
        for d in ins:
            d.close()


res['combine interleaved (400 get_chunk)'] = best(run, 1)
shutil.rmtree(tmp)
print(json.dumps(res))
