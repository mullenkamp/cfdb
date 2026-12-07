"""
Regression tests for numpy indexing semantics (F2, 2026-07-21):
negative ints wrap, out-of-range ints raise IndexError, slice bounds clamp,
descending/fully-out-of-range slices raise loudly — applied only at raw-user-key
entry points so internal view (_sel) recomposition is untouched.
"""
import enum

import numpy as np
import pytest

import cfdb
from cfdb import dtypes

N = 40
CHUNK = (10,)


@pytest.fixture
def ds1d(tmp_path):
    path = tmp_path / 'a.cfdb'
    with cfdb.open_dataset(path, flag='n') as ds:
        ds.create.coord.generic(name='x', data=np.arange(0.0, N), chunk_shape=CHUNK, step=1.0)
        dv = ds.create.data_var.generic(name='v', coords=('x',), dtype=dtypes.dtype('float64'), chunk_shape=CHUNK)
        dv[:] = np.arange(float(N))
    with cfdb.open_dataset(path, flag='w') as ds:
        yield ds


@pytest.fixture
def ds2d_prepended(tmp_path):
    """2D var with negative origins on both dims (composition stress)."""
    path = tmp_path / 'b.cfdb'
    with cfdb.open_dataset(path, flag='n') as ds:
        ds.create.coord.generic(name='y', data=np.arange(0.0, 20), chunk_shape=(7,), step=1.0)
        ds.create.coord.generic(name='t', data=np.arange(0.0, 30), chunk_shape=(8,), step=1.0)
        dv = ds.create.data_var.generic(name='v', coords=('y', 't'), dtype=dtypes.dtype('float64'), chunk_shape=(7, 8))
        dv[:] = np.arange(600.0).reshape(20, 30)
        ds['y'].prepend(np.array([-2.0, -1.0]))
        ds['t'].prepend(np.array([-3.0, -2.0, -1.0]))
        dv = ds['v']
        dv[0:2, :] = np.full((2, 33), 1000.0)
        dv[2:, 0:3] = np.full((20, 3), 2000.0)
    with cfdb.open_dataset(path, flag='w') as ds:
        yield ds


def oracle_2d(ds):
    return ds['v'].data


###################################################
### Out-of-range and negative ints

def test_int_at_length_raises(ds1d):
    with pytest.raises(IndexError):
        ds1d['v'][N]
    with pytest.raises(IndexError):
        ds1d['v'][N + 5]


def test_negative_int_wraps(ds1d):
    assert ds1d['v'][-1].data[0] == N - 1.0
    assert ds1d['v'][-N].data[0] == 0.0
    with pytest.raises(IndexError):
        ds1d['v'][-N - 1]


def test_coordinate_negative_int_wraps(ds1d):
    assert ds1d['x'][-1].data[0] == N - 1.0
    with pytest.raises(IndexError):
        ds1d['x'][N]


###################################################
### Slice clamping

def test_overlong_slice_clamps_like_numpy(ds1d):
    oracle = np.arange(float(N))
    assert np.array_equal(ds1d['v'][35:60].data, oracle[35:60])
    assert ds1d['v'][35:60].shape == (5,)


def test_negative_slice_bounds_match_numpy(ds1d):
    oracle = np.arange(float(N))
    for key in (slice(-5, None), slice(None, -3), slice(-15, -5), slice(-100, 5)):
        got = ds1d['v'][key].data
        assert np.array_equal(got, oracle[key]), key


def test_fully_out_of_range_slice_raises(ds1d):
    with pytest.raises(ValueError):
        ds1d['v'][45:60]


def test_descending_slice_raises(ds1d):
    with pytest.raises(ValueError):
        ds1d['v'][5:2]


###################################################
### set() paths

def test_set_overlong_slice_expects_clamped_shape(ds1d):
    dv = ds1d['v']
    dv[35:60] = np.arange(5.0)          # clamped to 5 elements
    assert np.array_equal(dv[35:40].data, np.arange(5.0))
    with pytest.raises(ValueError):
        dv[35:60] = np.arange(25.0)     # no longer accepts the padded shape


def test_set_negative_index(ds1d):
    dv = ds1d['v']
    dv[-1] = np.array([777.0])
    assert dv[N - 1].data[0] == 777.0


###################################################
### Views: composition + the C2 canary

def test_view_reads_unaffected_by_normalization(ds1d):
    """C2 canary: every read of a mid-array view must work."""
    view = ds1d['v'][10:20]
    oracle = np.arange(float(N))[10:20]
    assert np.array_equal(view.data, oracle)
    for tc, d in view.iter_chunks():
        assert np.array_equal(d, oracle[tc])
    got = np.concatenate([d for _wc, d in view.rechunker().rechunk((4,))])
    assert np.array_equal(got, oracle)


def test_view_of_view_composition(ds1d):
    oracle = np.arange(float(N))
    vv = ds1d['v'][10:20][2:8]
    assert np.array_equal(vv.data, oracle[10:20][2:8])
    # negative + overlong keys are relative to the inner view
    assert np.array_equal(ds1d['v'][10:20][-3:].data, oracle[10:20][-3:])
    assert np.array_equal(ds1d['v'][10:20][5:99].data, oracle[10:20][5:99])
    with pytest.raises(IndexError):
        ds1d['v'][10:20][10]


def test_views_on_prepended_variable(ds2d_prepended):
    """Wrap/clamp must compose with negative origins and _sel."""
    oracle = oracle_2d(ds2d_prepended)      # shape (22, 33)
    dv = ds2d_prepended['v']
    assert np.array_equal(np.asarray(dv[-1].data).ravel(), oracle[-1])
    assert np.array_equal(dv[(-5, slice(None))].data.ravel(), oracle[-5])
    assert np.array_equal(dv[(slice(3, 18), slice(-10, None))].data, oracle[3:18, -10:])
    assert np.array_equal(dv[(slice(15, 99), slice(0, 5))].data, oracle[15:99, 0:5])
    view = dv[(slice(5, 15), slice(10, 30))]
    assert np.array_equal(view[(slice(-4, None), slice(15, 99))].data, oracle[5:15, 10:30][-4:, 15:99])
    with pytest.raises(IndexError):
        view[(10, 0)]


def test_set_negative_on_prepended_view(ds2d_prepended):
    dv = ds2d_prepended['v']
    view = dv[(slice(5, 15), slice(10, 30))]
    view[(-1, slice(0, 3))] = np.array([[9.0, 8.0, 7.0]])
    oracle = oracle_2d(ds2d_prepended)
    assert np.array_equal(oracle[14, 10:13], [9.0, 8.0, 7.0])


###################################################
### .loc behavior change: scalar label past the coordinate end now raises

def test_loc_scalar_past_end_raises(tmp_path):
    path = tmp_path / 'l.cfdb'
    with cfdb.open_dataset(path, flag='n') as ds:
        t = np.arange('2020-01-01', '2020-02-10', dtype='datetime64[D]')
        ds.create.coord.time(data=t, dtype='datetime64[D]', step=True)
        dv = ds.create.data_var.generic(name='v', coords=('time',), dtype=dtypes.dtype('float64'), chunk_shape=CHUNK)
        dv[:] = np.arange(float(len(t)))
        with pytest.raises(IndexError):
            dv.loc['2021-01-01']
        # in-range labels still work
        assert dv.loc['2020-01-05'].data[0] == 4.0


def test_select_out_of_range(ds1d):
    ds = ds1d
    # over-long slice clamps at dataset level too
    dsv = ds.select({'x': slice(35, 60)})
    assert dsv['v'].shape == (5,)
    with pytest.raises(IndexError):
        ds.select({'x': N})
    # negative select
    dsv2 = ds.select({'x': slice(-10, None)})
    assert np.array_equal(dsv2['v'].data, np.arange(float(N))[-10:])


###################################################
### numpy-integer bounds and keys select exactly what Python ints select (0.12.2)
### Before 0.12.2 a numpy-integer bound was read as "no bound": the whole axis came back.

def zero_d(i):
    return np.array(i)


INT_TYPES = [np.int64, np.int32, np.uint16, zero_d]
SIGNED_INT_TYPES = [np.int64, np.int32, zero_d]

# (start, stop) pairs in Python ints; the over-long pair checks that a dropped bound is not hidden by the clamp
NONNEG_BOUNDS = [(10, 20), (5, None), (None, 25), (35, 60)]
NEG_BOUNDS = [(-15, -5), (-100, 5), (-5, None)]


def bound_variants(start, stop, itype):
    """
    The numpy-typed variants of one Python-int slice: numpy start only, numpy stop only, both.

    Where the numpy bound is one the clamp would discard anyway (stop 60 of 40, start -100), its variant
    passed before 0.12.2 too; the both-numpy variant of the same pair is the one that failed.
    """
    conv = lambda b: None if b is None else itype(b)
    variants = []
    if start is not None:
        variants.append(('np_start', slice(conv(start), stop)))
    if stop is not None:
        variants.append(('np_stop', slice(start, conv(stop))))
    if start is not None and stop is not None:
        variants.append(('np_both', slice(conv(start), conv(stop))))
    return variants


def numpy_cases(int_types, bounds):
    return [
        pytest.param(itype, slice(start, stop), np_key, id=f'{itype.__name__}-{start}:{stop}-{which}')
        for itype in int_types
        for start, stop in bounds
        for which, np_key in bound_variants(start, stop, itype)
    ]


NUMPY_CASES = numpy_cases(INT_TYPES, NONNEG_BOUNDS) + numpy_cases(SIGNED_INT_TYPES, NEG_BOUNDS)


def assert_same_selection(got, expected):
    assert got.shape == expected.shape
    assert np.array_equal(got.data, expected.data, equal_nan=True)


@pytest.fixture(scope='module')
def ds1d_ro(tmp_path_factory):
    """One read-only copy of ds1d shared by the many read-only cases below (one file instead of one per case)."""
    path = tmp_path_factory.mktemp('ro') / 'a.cfdb'
    with cfdb.open_dataset(path, flag='n') as ds:
        ds.create.coord.generic(name='x', data=np.arange(0.0, N), chunk_shape=CHUNK, step=1.0)
        dv = ds.create.data_var.generic(name='v', coords=('x',), dtype=dtypes.dtype('float64'), chunk_shape=CHUNK)
        dv[:] = np.arange(float(N))
    with cfdb.open_dataset(path) as ds:
        yield ds


@pytest.mark.parametrize('target', ['datavar', 'coord', 'view_of_view'])
@pytest.mark.parametrize('itype,py_key,np_key', NUMPY_CASES)
def test_numpy_slice_bounds_match_python_ints(ds1d_ro, target, itype, py_key, np_key):
    if target == 'datavar':
        obj = ds1d_ro['v']
    elif target == 'coord':
        obj = ds1d_ro['x']
    else:
        obj = ds1d_ro['v'][1:40][1:]  # shape 38: every NONNEG/NEG pair stays non-empty
    assert_same_selection(obj[np_key], obj[py_key])


def test_numpy_bounds_2d_prepended_nonfirst_position(ds2d_prepended):
    dv = ds2d_prepended['v']
    I = np.int64
    cases = [
        ((slice(3, 18), slice(I(-10), None)), (slice(3, 18), slice(-10, None))),
        ((slice(None), slice(I(2), I(9))), (slice(None), slice(2, 9))),
        ((slice(I(1), I(4)), slice(I(30), I(99))), (slice(1, 4), slice(30, 99))),
    ]
    for np_key, py_key in cases:
        assert_same_selection(dv[np_key], dv[py_key])
    view = dv[(slice(5, 15), slice(10, 30))]
    assert_same_selection(view[(slice(I(-4), None), slice(I(15), I(99)))], view[(slice(-4, None), slice(15, 99))])


def test_numpy_scalar_keys(ds1d, ds2d_prepended):
    v = ds1d['v']
    for itype in SIGNED_INT_TYPES:
        assert_same_selection(v[itype(5)], v[5])
        assert_same_selection(v[itype(-1)], v[-1])
        with pytest.raises(IndexError):
            v[itype(N)]
    dv = ds2d_prepended['v']
    assert_same_selection(dv[(np.int64(5), slice(None))], dv[(5, slice(None))])
    assert_same_selection(dv[(slice(None), np.int32(-2))], dv[(slice(None), -2)])


def test_set_with_numpy_bounds(ds1d, ds2d_prepended):
    v = ds1d['v']
    v[np.int64(3):np.int64(7)] = np.full(4, -1.0)
    expected = np.arange(float(N))
    expected[3:7] = -1.0
    assert np.array_equal(v.data, expected)

    dv = ds2d_prepended['v']
    oracle = dv.data.copy()
    dv[(slice(np.int64(4), np.int64(6)), slice(np.int32(-3), None))] = np.full((2, 3), -5.0)
    oracle[4:6, -3:] = -5.0
    assert np.array_equal(dv.data, oracle)


def test_dataset_select_with_numpy_bounds(ds1d):
    I = np.int64
    assert_same_selection(ds1d.select({'x': slice(I(5), I(15))})['v'], ds1d.select({'x': slice(5, 15)})['v'])
    assert_same_selection(ds1d.select({'x': slice(I(-10), None)})['v'], ds1d.select({'x': slice(-10, None)})['v'])


def test_view_select_normalizes_numpy_and_negative_bounds(ds1d):
    """DatasetView.select is its own entry point (main.py, DatasetView.select)."""
    view = ds1d.select({'x': slice(5, 35)})
    oracle = np.arange(float(N))[5:35]
    I = np.int64
    assert np.array_equal(view.select({'x': slice(I(2), I(8))})['v'].data, oracle[2:8])
    assert np.array_equal(view.select({'x': slice(-5, None)})['v'].data, oracle[-5:])
    assert np.array_equal(view.select({'x': slice(I(-5), None)})['v'].data, oracle[-5:])
    assert np.array_equal(view.select({'x': slice(20, 99)})['v'].data, oracle[20:])


def test_get_chunk_numpy_bounds(ds1d):
    """get_chunk does not normalize its sel; the type check in slice_slice, which every path meets, covers it."""
    v = ds1d['v']
    oracle = np.arange(float(N))
    assert np.array_equal(v.get_chunk(slice(np.int64(20), np.int64(25))), oracle[20:25])
    assert np.array_equal(v.get_chunk((slice(np.int32(20), np.int32(25)),)), oracle[20:25])
    with pytest.raises(TypeError, match='slice start for axis 0 must be an integer or None'):
        v.get_chunk(slice(20.0, 25))
    with pytest.raises(TypeError, match='slice stop for axis 0 must be an integer or None'):
        v.get_chunk(slice(20, 25.0))


def test_get_chunk_numpy_bounds_with_nonzero_origins(ds2d_prepended):
    """slice_slice adds the coordinate origin to a converted bound too (both coordinates here are prepended)."""
    dv = ds2d_prepended['v']
    I = np.int64
    py_key = (slice(3, 5), slice(4, 7))
    assert np.array_equal(dv.get_chunk(py_key), dv.data[3:5, 4:7])
    for np_key in [(slice(I(3), 5), slice(I(4), 7)), (slice(3, I(5)), slice(4, I(7)))]:
        assert np.array_equal(dv.get_chunk(np_key), dv.get_chunk(py_key))


def test_get_chunk_scalar_keys(ds1d):
    """get_chunk does not normalize, so its scalar keys rely on index_combo_one/_all."""
    v = ds1d['v']
    for itype in SIGNED_INT_TYPES:
        assert np.array_equal(v.get_chunk(itype(25)), v.get_chunk(25))
        assert np.array_equal(v.get_chunk((itype(25),)), v.get_chunk(25))
    for bad in (True, (np.True_,), slice(True, 5)):
        with pytest.raises(TypeError, match='must be an integer, got the boolean'):
            v.get_chunk(bad)


def test_error_messages_name_the_axis(ds2d_prepended):
    dv = ds2d_prepended['v']
    with pytest.raises(TypeError, match='slice start for axis 1 must'):
        dv[(slice(None), slice(2.0, 5))]
    with pytest.raises(NotImplementedError, match='slice step 2 for axis 1 '):
        dv[(slice(None), slice(0, 10, 2))]
    # get_chunk reaches slice_slice and index_combo_one without normalization
    with pytest.raises(TypeError, match='slice stop for axis 1 must'):
        dv.get_chunk((slice(0, 2), slice(0, 5.0)))
    with pytest.raises(NotImplementedError, match='slice step 2 for axis 1 '):
        dv.get_chunk((slice(0, 2), slice(0, 6, 2)))
    with pytest.raises(TypeError, match='index for axis 1 must'):
        dv.get_chunk((0, 1.0))


class Pos(enum.IntEnum):
    A = 3
    B = 9


def test_int_subclass_bounds(ds1d):
    """Any type with __index__ works, as in numpy: an IntEnum bound is not a plain int."""
    v = ds1d['v']
    assert_same_selection(v[Pos.A : Pos.B], v[3:9])
    assert_same_selection(v[Pos.A], v[3])
    assert np.array_equal(v.get_chunk(slice(Pos.A, Pos.B)), v.get_chunk(slice(3, 9)))


###################################################
### Steps other than 1 raise (before 0.12.2 the step was silently dropped)

STEP_MSG = 'slice step .* for axis 0 is not supported'


def test_stepped_selection_raises(ds1d):
    v = ds1d['v']
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v[::2]
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v[0:10:np.int64(3)]
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v[::-1]
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        ds1d['x'][::2]
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v[0:10:2] = np.zeros(5)
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        ds1d.select({'x': slice(0, 10, 2)})
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v.get_chunk(slice(0, 10, 2))


def test_stepped_loc_raises(ds1d):
    v = ds1d['v']
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v.loc[10.0:20.0:2]
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v.loc[10.0:20.0:np.int64(2)]
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        v.loc[10.0:20.0:2] = np.zeros(10)
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        ds1d.select_loc({'x': slice(10.0, 20.0, 2)})
    with pytest.raises(NotImplementedError, match=STEP_MSG):
        ds1d.select({'x': slice(5, 35)}).select_loc({'x': slice(10.0, 20.0, 2)})


def test_step_of_one_is_accepted(ds1d):
    """Regression guard (passed before 0.12.2 too): xarray passes step=1 for every sliced dimension."""
    v = ds1d['v']
    oracle = np.arange(float(N))
    for step in (1, np.int64(1), np.int32(1)):
        assert np.array_equal(v[2:9:step].data, oracle[2:9])
        assert np.array_equal(ds1d.select({'x': slice(2, 9, step)})['v'].data, oracle[2:9])


###################################################
### Keys and bounds that are not integers raise TypeError (before 0.12.2 a bad bound was read as "no bound")

NOT_INT_MSG = 'must be an integer or None'


@pytest.mark.parametrize('bad', [2.0, np.float64(2.0), 'a'], ids=['float', 'np.float64', 'str'])
@pytest.mark.parametrize('side', ['start', 'stop'])
def test_non_integer_bound_raises(ds1d, bad, side):
    key = slice(bad, 9) if side == 'start' else slice(1, bad)
    match = f'slice {side} for axis 0 {NOT_INT_MSG}'
    v = ds1d['v']
    with pytest.raises(TypeError, match=match):
        v[key]
    with pytest.raises(TypeError, match=match):
        ds1d['x'][key]
    with pytest.raises(TypeError, match=match):
        v[key] = np.zeros(8)
    with pytest.raises(TypeError, match=match):
        ds1d.select({'x': key})
    with pytest.raises(TypeError, match=match):
        ds1d.select({'x': slice(0, 20)}).select({'x': key})


def test_non_integer_step_message(ds1d):
    """A step is not a label, so its message gives no .loc hint."""
    with pytest.raises(TypeError, match='slice step for axis 0 must be an integer or None') as err:
        ds1d['v'][0:10:1.0]
    assert '.loc' not in str(err.value)


def test_non_integer_key_raises(ds1d):
    v = ds1d['v']
    with pytest.raises(TypeError, match=f'index for axis 0 {NOT_INT_MSG}.*Use .loc'):
        v[2.0]
    with pytest.raises(TypeError, match=f'index for axis 0 {NOT_INT_MSG}.*Advanced indexing'):
        v[[1, 2]]
    with pytest.raises(TypeError, match=f'index for axis 0 {NOT_INT_MSG}.*Advanced indexing'):
        v[np.array([1, 2])]


@pytest.mark.parametrize('flag', [True, np.True_, np.array(True)], ids=['bool', 'np.bool_', '0-d bool array'])
def test_boolean_keys_and_bounds_raise(ds1d, flag):
    """numpy treats a scalar bool as a mask, and numpy 2.0-2.2 let np.bool_ act as an index: refuse both."""
    v = ds1d['v']
    with pytest.raises(TypeError, match='must be an integer, got the boolean'):
        v[flag]
    with pytest.raises(TypeError, match='must be an integer, got the boolean'):
        v[flag:3]
    with pytest.raises(TypeError, match='must be an integer, got the boolean'):
        v[0:flag]
