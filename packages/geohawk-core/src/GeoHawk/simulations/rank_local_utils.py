# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This file is part of GeoHawk.
#
# GeoHawk is free software: you can redistribute it and/or modify it under
# the terms of the GNU Affero General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# GeoHawk is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU Affero General Public License for
# more details.  You should have received a copy of the GNU Affero General
# Public License along with GeoHawk.  If not, see
# <https://www.gnu.org/licenses/>.
#
# Copyright (C) 2025-2026 Linan Xu

# source: GeoHawk/simulations/rank_local_utils.py
"""Rank-local storage for the multi-rank (MPI) Jacobians (O136, shared package).

THE RULE THIS MODULE SERVES. Under MPI a wavefield is split into one block per rank. Two
things used to be one thing in the library, and O136 separates them:

* RETURNING A GLOBAL SNAPSHOT TO THE USER. ``storage='memory'`` asked of a public verb would
  have to assemble every rank's block into one array. That is still refused under MPI, with the
  same message as before (``devito_utils.run_and_stream``).
* INTERNAL STORAGE. A Jacobian builder that keeps the source wavefield to form its weights never
  needs the global array: each rank keeps its own block (no halo), forms the weights of the cells
  it owns, and the few model-sized results are assembled with an explicit gather. This is what
  makes the stored wavefield cost 1/N per rank. It is allowed, but only inside
  :func:`rank_local_memory_storage`, so nothing user-facing changes.

WHAT IS HERE (and nothing engine-specific):

``rank_local_memory_storage()``   context manager; inside it, ``storage='memory'`` full-volume
                                  snapshot streams are allowed under MPI and hand back THIS
                                  rank's block. It yields a recorder whose ``boxes`` list gets one
                                  entry per snapshot run (see ``LocalBox``).
``LocalBox``                      (offsets, shape, global_shape) of a rank's block, in the
                                  field's own (collapsed, active) axes.
``field_local_box(f)``            the box of a devito Function's ``.data`` on this rank.
``grid_local_box(shape)``         the box devito WOULD give a grid of this shape (a throw-away
                                  Grid built through the same constructor and configuration).
``owned_mask(box, *idx)``         which cells (given by per-axis GLOBAL indices) this rank owns.
``to_local(box, *idx)``           the same indices made local, for the owned cells.
``allgather_owned(v, idx, n)``    assemble a global array from per-rank owned columns: every
                                  column must come from exactly ONE rank, and it is COPIED, never
                                  summed -- so a halo or an overlap cannot be counted twice.
``allreduce_sum(x)``              sum of a scalar over ranks (model-space inner products over
                                  owned cells).
``rank_local_checkpoint_store``   a ``PackedCheckpointStore`` sized and decomposed from the
                                  state fields' own rank-local blocks -- the store the revolve
                                  sweep needs under MPI (its ``store=None`` host path restores
                                  through global indices and cannot work on more than one rank).

Every function is the identity, or a no-op, on one rank: the single-rank path is unchanged bit
for bit.
"""
from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np

from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm
from GeoHawk.simulations.devito_utils import (
    rank_local_memory_storage, rank_local_scope, refuse_global_snapshot_under_mpi,
    record_rank_local_boxes, local_field_decomposition)

__all__ = ["LocalBox", "rank_local_memory_storage", "rank_local_scope",
           "refuse_global_snapshot_under_mpi", "record_rank_local_boxes",
           "field_local_box", "grid_local_box", "scope_box",
           "owned_mask", "to_local", "allgather_owned", "allreduce_sum",
           "slab_on_three_axes", "owned_retained_cells", "allgather_cells",
           "rank_local_checkpoint_store"]


class LocalBox(NamedTuple):
    """One rank's block of a decomposed array: ``offsets`` (global index of the block's first
    cell, per axis), ``shape`` (the block's extent) and ``global_shape``. On one rank the box is
    the whole array (offsets 0, shape == global_shape)."""
    offsets: Tuple[int, ...]
    shape: Tuple[int, ...]
    global_shape: Tuple[int, ...]

    @property
    def slices(self):
        """The block as global slices, one per axis."""
        return tuple(slice(o, o + s) for o, s in zip(self.offsets, self.shape))

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))


def field_local_box(f) -> LocalBox:
    """The box of devito Function ``f``'s ``.data`` on this rank (spatial axes only; a
    TimeFunction's time axis is dropped). Read from devito's own record of the split
    (``local_indices``) through :func:`devito_utils.local_field_decomposition`."""
    gshape = tuple(int(s) for s in f.grid.shape)
    dec = local_field_decomposition(f, gshape)
    if dec is None:
        return LocalBox((0,) * len(gshape), gshape, gshape)
    off, loc = dec
    return LocalBox(tuple(off), tuple(loc), gshape)


def grid_local_box(shape: Sequence[int], dtype=np.float64) -> LocalBox:
    """The box devito gives THIS rank for a grid of ``shape``.

    Built from a throw-away devito Grid through the same constructor and configuration the
    engines use (default communicator, ``configuration['topology']``, and any wrapper a driver
    installs on ``Grid.__init__``), so the decomposition is the engine's. Collective under MPI
    (devito creates a Cartesian communicator): every rank must call it, in the same order.
    Callers that also hold a real field should cross-check with :func:`field_local_box` or with
    an array's shape; a disagreement is a bug, not a rounding."""
    gshape = tuple(int(s) for s in shape)
    if GLOBAL_SIZE == 1:
        return LocalBox((0,) * len(gshape), gshape, gshape)
    from devito import Grid as _DG, Function as _F
    g = _DG(shape=gshape, extent=tuple(float(max(1, n - 1)) for n in gshape), dtype=dtype)
    f = _F(name='rank_local_probe', grid=g, space_order=0)
    return field_local_box(f)


def owned_mask(box: LocalBox, *idx) -> np.ndarray:
    """Boolean mask over cells: True where the cell (given by one GLOBAL index array per axis
    of ``box``, all the same length) lies in this rank's block. Every cell of the global array
    is owned by exactly one rank -- the blocks partition the domain and exclude the halo -- which
    is what :func:`allgather_owned` relies on."""
    if len(idx) != len(box.offsets):
        raise ValueError(f"owned_mask: {len(idx)} index arrays for a {len(box.offsets)}-axis box")
    m = None
    for a, (o, s) in enumerate(zip(box.offsets, box.shape)):
        i = np.asarray(idx[a])
        ma = (i >= o) & (i < o + s)
        m = ma if m is None else (m & ma)
    return np.asarray(m, dtype=bool)


def to_local(box: LocalBox, *idx):
    """The GLOBAL per-axis index arrays shifted into this rank's block (no ownership check: pair
    with :func:`owned_mask`)."""
    return tuple(np.asarray(i) - int(o) for i, o in zip(idx, box.offsets))


def allgather_owned(values, owned_idx, n_total: int, axis: int = -1) -> np.ndarray:
    """Assemble the global array from the columns each rank owns -- by PLACEMENT, not by sum.

    ``values`` holds this rank's columns along ``axis`` (``values.shape[axis] ==
    len(owned_idx)``), ``owned_idx`` their global column numbers, ``n_total`` the global column
    count. Every rank receives the same assembled array, bit for bit (each column is a copy of
    its owner's bytes). Each global column must be supplied by exactly one rank: a column given
    twice (an overlap, a halo counted as owned) or never (a hole) raises -- on every rank, since
    the check runs on the gathered index lists, which every rank holds identically.

    On one rank this is a pure placement (and a no-op reorder when ``owned_idx`` is
    ``arange(n_total)``)."""
    v = np.asarray(values)
    ax = axis % v.ndim
    idx = np.asarray(owned_idx, dtype=np.int64).reshape(-1)
    if v.shape[ax] != idx.size:
        raise ValueError(f"allgather_owned: {v.shape[ax]} columns but {idx.size} indices")
    parts = [(idx, v)] if GLOBAL_SIZE == 1 else _comm.allgather((idx, v))
    count = np.zeros(int(n_total), dtype=np.int64)
    for pi, _pv in parts:
        if pi.size and (pi.min() < 0 or pi.max() >= n_total):
            raise ValueError(f"allgather_owned: column index outside [0, {n_total})")
        np.add.at(count, pi, 1)
    if np.any(count != 1):
        bad_twice = int(np.sum(count > 1))
        bad_none = int(np.sum(count == 0))
        raise ValueError(
            f"allgather_owned: {bad_twice} column(s) supplied by more than one rank and "
            f"{bad_none} by none, of {n_total}. Ownership must partition the columns; an "
            f"overlap (a halo cell claimed as owned) would otherwise be counted twice.")
    shape = list(v.shape)
    shape[ax] = int(n_total)
    out = np.empty(shape, dtype=np.result_type(*[pv.dtype for _pi, pv in parts]))
    for pi, pv in parts:
        sl = [slice(None)] * len(shape)
        sl[ax] = pi
        out[tuple(sl)] = pv
    return out


def allreduce_sum(x):
    """Sum of a scalar (or small array) over ranks; the identity on one rank. For a model-space
    inner product: each rank sums over the cells it OWNS, then this adds the ranks' partial sums.
    The result is the same on every rank, but its rounding differs from a single-rank sum by the
    reassociation (a few ulp), so do not compare it bitwise across rank counts."""
    if GLOBAL_SIZE == 1:
        return x
    from mpi4py import MPI
    if np.ndim(x) == 0:
        return _comm.allreduce(float(x) if not np.iscomplexobj(x) else complex(x), op=MPI.SUM)
    a = np.ascontiguousarray(x)
    out = np.empty_like(a)
    _comm.Allreduce(a, out, op=MPI.SUM)
    return out


def rank_local_checkpoint_store(state_fields, n_slots: int, dtype, *, state_kinds=None,
                                pml_width: int = 0, pml_faces=(), backend: str = 'ram',
                                directory: Optional[str] = None, plus_extra: int = 1,
                                axis_index=None, time_frames: int = 1, time_modulo: int = 2):
    """A :class:`PackedCheckpointStore` for ``state_fields``, decomposed from their OWN blocks.

    The field shape handed to the store is the GLOBAL grid shape of ``state_fields[0]`` and the
    decomposition is that field's rank-local block (``local_field_decomposition``), so each rank
    stores only what it owns and restores through the local view. Pass it as ``store=`` to
    ``revolve_sweep``: the sweep's schedule is a pure function of (nt, c), identical on every
    rank, and the store supports what it does -- capture at the current level, restore in any
    order, free in LIFO order.

    ``state_kinds`` defaults to ``'full'`` for every field (the safe choice: no claim that a
    memory variable vanishes outside the absorbing layer). ``time_frames``/``time_modulo``
    are the engine's time buffering: (1, 2) for first-order systems, (2, 3) for second-order.
    """
    from GeoHawk.simulations.common.forward_utils import PackedCheckpointStore
    f0 = state_fields[0]
    gshape = tuple(int(s) for s in f0.grid.shape)
    kinds = list(state_kinds) if state_kinds is not None else ['full'] * len(state_fields)
    return PackedCheckpointStore(
        n_slots=int(n_slots), state_kinds=kinds, field_shape=gshape, pml_width=int(pml_width),
        pml_faces=tuple(pml_faces), dtype=dtype, backend=backend, directory=directory,
        plus_extra=int(plus_extra), axis_index=axis_index,
        decomposition=local_field_decomposition(f0, gshape),
        time_frames=int(time_frames), time_modulo=int(time_modulo))


def scope_box(scope, comp, entry: int = 0, run: int = -1) -> LocalBox:
    """The :class:`LocalBox` a rank-local scope recorded for ``comp`` (``run``-th recorded run,
    ``entry``-th snapshot request of it; defaults: the last run, the first request)."""
    off, loc, glb = scope.boxes[run][entry][comp]
    return LocalBox(tuple(off), tuple(loc), tuple(glb))


# ---- builder-side cell helpers (adopted from O136 P4b's jacobian_mpi_cells, 2026-10-07, so the
#      engines share one copy; allgather_cells is now strict about overlaps) -------------------
def slab_on_three_axes(decomposition, padded_shape):
    """Expand a slab ``(offsets, local_shape)`` (or a :class:`LocalBox`) given on the ACTIVE axes
    to all three axes of ``padded_shape``; an axis of size 1 (dropped by the engines) is owned
    whole. None (one process) stays None. Returns ``(offsets3, local_shape3)``."""
    if decomposition is None:
        return None
    off, loc = (tuple(int(v) for v in x) for x in tuple(decomposition)[:2])
    active = [i for i, s in enumerate(padded_shape) if int(s) > 1]
    if len(off) != len(active) or len(loc) != len(active):
        raise ValueError(f"slab {decomposition!r} has {len(off)} axes but the padded grid "
                         f"{tuple(padded_shape)} has {len(active)} active axes.")
    off3, loc3 = [0, 0, 0], [int(s) for s in padded_shape]
    for k, i in enumerate(active):
        off3[i], loc3[i] = off[k], loc[k]
    return tuple(off3), tuple(loc3)


def owned_retained_cells(keep, pad_lo, decomposition, padded_shape):
    """Owned retained cells and where they sit in this rank's slab.

    ``keep``: per-axis MODEL (unpadded) indices of the retained lattice, 3 axes; ``pad_lo``: the
    absorbing-layer thickness on the low side of each axis (padded = pad_lo + model index);
    ``decomposition``: ``(offsets, local_shape)`` of this rank's slab in the PADDED grid on 3 axes
    (see :func:`slab_on_three_axes`), or None (every cell owned).

    Returns ``(owned, local_idx)``: ``owned`` = flat indices (C order over the retained lattice,
    the order of ``cell_locs``) of the owned cells, ascending; ``local_idx`` = per-axis index
    arrays of those cells inside the slab, ready for ``np.ix_``. Ownership is a product of
    per-axis intervals, so C order over the owned sub-block equals ascending ``owned``."""
    keep = [np.asarray(k, dtype=np.int64) for k in keep]
    if decomposition is None:
        off, loc = (0, 0, 0), tuple(int(s) for s in padded_shape)
    else:
        off, loc = (tuple(int(v) for v in x) for x in tuple(decomposition)[:2])
        if len(off) != 3 or len(loc) != 3:
            raise ValueError(f"decomposition must be 3-axis (offsets, local_shape); "
                             f"got {decomposition!r}.")
        if any(o < 0 or o + l > int(n) for o, l, n in zip(off, loc, padded_shape)):
            raise ValueError(f"decomposition {decomposition!r} does not fit the padded grid "
                             f"{tuple(padded_shape)}.")
    masks, local_idx = [], []
    for k, lo, o, l in zip(keep, pad_lo, off, loc):
        p = k + int(lo)
        m = (p >= o) & (p < o + l)
        masks.append(m)
        local_idx.append(p[m] - o)
    mask = masks[0][:, None, None] & masks[1][None, :, None] & masks[2][None, None, :]
    return np.flatnonzero(mask.reshape(-1)), tuple(local_idx)


def allgather_cells(owned, block, n_cell: int, axis: int) -> np.ndarray:
    """:func:`allgather_owned` in the cell vocabulary (P4b's signature): ``block`` holds the
    owned cells along ``axis`` in ``owned`` order; returns the full-cell array on every rank,
    bit for bit. A cell claimed twice or by nobody raises on every rank."""
    return allgather_owned(block, owned, n_cell, axis=axis)
