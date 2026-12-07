#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 14 13:21:10 2023

@author: mike
"""
import operator

import numpy as np
import rechunkit

from . import utils
# import utils

# sup = np.testing.suppress_warnings()
# sup.filter(FutureWarning)

########################################################
### Parameters




########################################################
### Helper functions


def loc_index_numeric(key, coord_data, side='left'):
    """

    """
    if coord_data.dtype.kind == 'f':
        label_idx = np.nonzero(np.isclose(coord_data, key))[0][0]
    else:
        label_idx = np.searchsorted(coord_data, key, side=side)

    # label_idx = np.searchsorted(coord_data, key, side=side)

    return int(label_idx)


def loc_index_str(key, coord_data, side='left'):
    """

    """
    if coord_data.dtype.kind == 'M':
        key = np.array(key, dtype=coord_data.dtype)
        label_idx = loc_index_numeric(key, coord_data, side=side)
    else:
        label_idx = np.nonzero(coord_data == key)[0][0]

    return int(label_idx)


def loc_index_slice(slice_obj, coord_data):
    """

    """
    start = slice_obj.start
    stop = slice_obj.stop

    if start is None:
        start_idx = None
    else:
        if isinstance(start, str):
            start_idx = loc_index_str(start, coord_data, 'left')
        else:
            start_idx = loc_index_numeric(start, coord_data, 'left')

    if stop is None:
        stop_idx = None
    else:
        if isinstance(stop, str):
            stop_idx = loc_index_str(stop, coord_data, 'right')
        else:
            stop_idx = loc_index_numeric(stop, coord_data, 'right')

    if (stop_idx is not None) and (start_idx is not None):
        if start_idx >= stop_idx:
            raise ValueError(f'start index at {start_idx} is equal to or greater than the stop index at {stop_idx}.')

    # The step is passed on (not dropped) so the positional layer refuses a step it cannot honour.
    return slice(start_idx, stop_idx, slice_obj.step)


# def loc_index_array(values, dim_data):
#     """

#     """
#     values = np.asarray(values)

#     val_len = len(values)
#     if val_len == 0:
#         raise ValueError('The array is empty...')
#     elif val_len == 1:
#         index = loc_index_label(values[0], dim_data)

#     ## check if regular
#     index = loc_index_slice(slice(values[0], values[-1]), dim_data)

#     return index



# @sup
def loc_index_combo_one(key, coord_data):
    """

    """
    if isinstance(key, str):
        index_idx = loc_index_str(key, coord_data)

    elif isinstance(key, slice):
        index_idx = loc_index_slice(key, coord_data)

    elif key is None:
        index_idx = None

    else:
        index_idx = loc_index_numeric(key, coord_data)

    return index_idx


def loc_index_combo_all(key, coords):
    """

    """
    if isinstance(key, str):
        idx = loc_index_str(key, coords[0].data)
    elif isinstance(key, slice):
        idx = loc_index_slice(key, coords[0].data)
    elif key is None:
        idx = None
    elif isinstance(key, tuple):
        key_len = len(key)
        if key_len == 0:
            idx = None
        else:
            idx = tuple(loc_index_combo_one(key1, coords[pos].data) for pos, key1 in enumerate(key))

    else:
        idx = loc_index_numeric(key, coords[0].data)

    return idx

# def pos_to_keys(var_name, shape, pos):
#     """

#     """
#     ndims = len(shape)
#     if isinstance(pos, slice):
#         start = pos.start
#         stop = pos.stop
#         if start is None:
#             start = 0
#         if stop is None:


# def numpy_indexer_coord(key, coord_name, origin, data):
#     """

#     """
#     if isinstance(key, int):


def _as_index(value, pos, what):
    """
    Return value as a plain int. Any integer type is accepted (numpy integers and 0-d integer arrays
    included, as numpy accepts them); booleans and everything else raise TypeError. A plain int returns
    at once: this runs on every selection.
    """
    if type(value) is int:
        return value

    if isinstance(value, (bool, np.bool_)) or (isinstance(value, np.ndarray) and value.dtype.kind == 'b'):
        raise TypeError(f'{what} for axis {pos} must be an integer, got the boolean {value!r}.')

    try:
        return operator.index(value)
    except TypeError:
        pass

    msg = f'{what} for axis {pos} must be an integer or None, got {value!r} ({type(value).__name__}).'
    if isinstance(value, (list, tuple, np.ndarray)) or value is Ellipsis:
        msg += ' Advanced indexing (lists, arrays, Ellipsis) is not supported.'
    elif what != 'slice step':
        msg += ' Use .loc for label-based selection.'

    raise TypeError(msg)


def _check_step(step, pos):
    """
    cfdb reads contiguous ranges only: a step other than None or 1 raises rather than being dropped.
    """
    if step is not None and _as_index(step, pos, 'slice step') != 1:
        raise NotImplementedError(f'slice step {step!r} for axis {pos} is not supported; only a step of 1 is.')


def _normalize_user_key_one(key, shape, pos):
    """
    Numpy-semantics normalization of one RAW user key component against the
    object's shape: integer bounds and keys of any integer type become plain ints,
    anything else raises TypeError, a step other than 1 raises NotImplementedError,
    negative ints/slice-bounds wrap, out-of-range ints raise
    IndexError, slice bounds clamp into [0, dim], descending ranges clamp to
    empty (the downstream no-empty-selection ValueError then fires loudly).
    """
    if pos >= len(shape):
        # over-long tuples fall through to index_combo_all's clearer length error
        return key

    # The `type(x) is not int` guards keep the plain-int path free of a function call: this runs on every selection.
    if isinstance(key, slice):
        if key.step is not None:
            _check_step(key.step, pos)
        dim = shape[pos]
        start = key.start
        stop = key.stop
        if start is not None:
            if type(start) is not int:
                start = _as_index(start, pos, 'slice start')
            if start < 0:
                start += dim
            start = min(max(start, 0), dim)
        if stop is not None:
            if type(stop) is not int:
                stop = _as_index(stop, pos, 'slice stop')
            if stop < 0:
                stop += dim
            stop = min(max(stop, 0), dim)
            if start is not None:
                stop = max(stop, start)
        return slice(start, stop)

    if key is None:
        return key

    if type(key) is not int:
        key = _as_index(key, pos, 'index')
    dim = shape[pos]
    key0 = key + dim if key < 0 else key
    if key0 < 0 or key0 >= dim:
        raise IndexError(f'index {key} is out of bounds for axis {pos} with size {dim}')
    return key0


def normalize_user_key(key, shape):
    """
    Normalize a RAW user selection (int, slice, None, or tuple thereof) against
    the selecting object's shape (the VIEW shape for views).

    Apply this ONLY where user keys enter the system (__getitem__/_get, set,
    select/select_loc). Never apply it to internal recomposed _sel tuples: those
    are full-variable 0-based coordinates evaluated against view shapes, and
    clamping them would empty-select every view that does not start at 0.
    """
    if isinstance(key, tuple):
        return tuple(_normalize_user_key_one(k, shape, pos) for pos, k in enumerate(key))

    return _normalize_user_key_one(key, shape, 0)


def slice_int(key, coord_origins, var_shape, pos):
    """

    """
    # Defense only: user ints arrive pre-normalized via normalize_user_key.
    if key < 0 or key >= var_shape[pos]:
        raise IndexError(f'index {key} is out of bounds for axis {pos} with size {var_shape[pos]}')

    slice1 = slice(key + coord_origins[pos], key + coord_origins[pos] + 1)

    return slice1


def slice_slice(key, coord_origins, var_shape, pos):
    """

    """
    # Every path meets here, normalized or not: a bound that is not an integer, or a step other than 1,
    # raises instead of being read as "no bound" (which selected the whole axis).
    if key.step is not None:
        _check_step(key.step, pos)

    start = key.start
    if start is None:
        start = coord_origins[pos]
    elif type(start) is int:
        start = start + coord_origins[pos]
    else:
        start = _as_index(start, pos, 'slice start') + coord_origins[pos]

    stop = key.stop
    if stop is None:
        stop = var_shape[pos] + coord_origins[pos]
    elif type(stop) is int:
        stop = stop + coord_origins[pos]
    else:
        stop = _as_index(stop, pos, 'slice stop') + coord_origins[pos]

    # slices = [slice(co, cs) for co, cs in zip(coord_origins, coord_sizes)]

    # TODO - Should I leave this test in here? Or should this be allowed?
    if start == stop:
        raise ValueError('The start and stop for the slice is the same, which will produce 0 output.')

    slice1 = slice(start, stop)

    return slice1


def slice_none(coord_origins, var_shape, pos):
    """

    """
    start = coord_origins[pos]
    stop = var_shape[pos] + coord_origins[pos]

    # slices = [slice(co, cs) for co, cs in zip(coord_origins, coord_sizes)]

    slice1 = slice(start, stop)

    return slice1


def index_combo_one(key, coord_origins, var_shape, pos):
    """

    """
    if isinstance(key, slice):
        slice1 = slice_slice(key, coord_origins, var_shape, pos)
    elif type(key) is int:
        slice1 = slice_int(key, coord_origins, var_shape, pos)
    elif key is None:
        slice1 = slice_none(coord_origins, var_shape, pos)
    else:
        # As in slice_slice: a scalar of any other integer type works; anything else (a boolean too) raises.
        slice1 = slice_int(_as_index(key, pos, 'index'), coord_origins, var_shape, pos)

    return slice1


def index_combo_all(key, coord_origins, var_shape):
    """

    """
    if type(key) is int:
        slices = [slice(co, cs) for co, cs in zip(coord_origins, var_shape)]
        slices[0] = slice_int(key, coord_origins, var_shape, 0)
    elif isinstance(key, slice):
        slices = [slice(co, cs) for co, cs in zip(coord_origins, var_shape)]
        slices[0] = slice_slice(key, coord_origins, var_shape, 0)
    elif key is None:
        slices = tuple(slice_none(coord_origins, var_shape, pos) for pos in range(0, len(var_shape)))
    elif isinstance(key, tuple):
        key_len = len(key)
        if key_len == 0:
            slices = tuple(slice_none(coord_origins, var_shape, pos) for pos in range(0, len(var_shape)))
        elif key_len != len(var_shape):
            raise ValueError('The tuple key must be the same length as the associated coordinates.')
        else:
            slices = tuple(index_combo_one(key1, coord_origins, var_shape, pos) for pos, key1 in enumerate(key))

    else:
        # As in index_combo_one: a scalar of any other integer type works; anything else (a boolean too) raises.
        slices = [slice(co, cs) for co, cs in zip(coord_origins, var_shape)]
        slices[0] = slice_int(_as_index(key, 0, 'index'), coord_origins, var_shape, 0)

    return tuple(slices)


def determine_final_array_shape(key, coord_origins, var_shape):
    """

    """
    slices = index_combo_all(key, coord_origins, var_shape)
    new_shape = tuple(s.stop - s.start for s in slices)

    return new_shape


def slices_to_keys(slices, var_name, var_chunk_shape):
    """
    slices to keys
    """
    starts = tuple(s.start for s in slices)
    stops = tuple(s.stop for s in slices)
    chunk_iter2 = rechunkit.chunk_range(starts, stops, var_chunk_shape)
    for partial_chunk in chunk_iter2:
        starts_chunk = tuple((pc.start//cs) * cs for cs, pc in zip(var_chunk_shape, partial_chunk))
        new_key = utils.make_var_chunk_key(var_name, starts_chunk)

        yield new_key


def slices_to_chunks_keys(slices, var_name, var_chunk_shape, clip_ends=True):
    """
    slices from the output of index_combo_all.
    """
    starts = tuple(s.start for s in slices)
    stops = tuple(s.stop for s in slices)
    chunk_iter2 = rechunkit.chunk_range(starts, stops, var_chunk_shape, clip_ends=clip_ends)
    for partial_chunk in chunk_iter2:
        starts_chunk = tuple((pc.start//cs) * cs for cs, pc in zip(var_chunk_shape, partial_chunk))
        new_key = utils.make_var_chunk_key(var_name, starts_chunk)

        partial_chunk1 = tuple(slice(pc.start - start, pc.stop - start) for start, pc in zip(starts_chunk, partial_chunk))
        target_chunk = tuple(slice(s.start - start, s.stop - start) for start, s in zip(starts, partial_chunk))

        yield target_chunk, partial_chunk1, new_key



def check_sel_input_data(sel, input_data, coord_origins, shape, dtype):
    """

    """
    sel = normalize_user_key(sel, shape)
    slices = index_combo_all(sel, coord_origins, shape)
    slices_shape = tuple(s.stop - s.start for s in slices)

    data = np.asarray(input_data, dtype=dtype).reshape(slices_shape)

    # if input_data.shape != slices_shape:
    #     raise ValueError('The selection shape is not equal to the input data.')

    return slices, data


#####################################################3
### Classes


class LocationIndexer:
    """
    Location-based (.loc) indexer for a variable. Created per access by the
    Variable.loc property and discarded after the expression, so it must hold
    a STRONG reference: it is the only thing keeping a temporary variable
    (e.g. ds[var].loc[...]) alive until indexing runs. Because it is never
    stored on the variable, no reference cycle is created.
    """
    def __init__(self, variable):
        """

        """
        self.variable = variable


    def __getitem__(self, key):
        """

        """
        idx = loc_index_combo_all(key, self.variable.coords)

        return self.variable._get(idx)


    def __setitem__(self, key, data):
        """

        """
        idx = loc_index_combo_all(key, self.variable.coords)

        self.variable[idx] = data














































