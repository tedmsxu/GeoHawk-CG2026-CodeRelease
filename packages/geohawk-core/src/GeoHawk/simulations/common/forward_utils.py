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

"""What a FORWARD run stores so that its wavefield can be rebuilt later, backwards in time.

Imaging and inversion (reverse-time migration, gradients, Jacobians) need the forward
("source") wavefield at every time step, in reverse order. Keeping all of it costs one full
grid per step, so the forward run keeps less and the field is rebuilt afterwards:

* the BAND: a thin shell of grid points just inside the absorbing layer, saved at every time
  step (the "effective boundary" of Yang, Gao & Wang, 2014). ``run_chunked_band_save`` is the
  time loop that writes it to disk in blocks; ``resolve_band_width`` says how thick the shell
  must be for the stencil of each engine; ``BandSeed`` saves the last time levels that start
  the backward march; ``fill_band_manifest`` writes the small file that says what is in the
  store. A band may also be stored only every few time steps ("decimated"; the levels come
  from ``band_stored_levels``) or as a single line of points (the "strip", Mulder 2018).
* CHECKPOINTS: a few complete snapshots of the field (``PackedCheckpointStore``,
  ``capture_checkpoint_levels``); a later run restarts from the nearest one.

This is FORWARD code: the forward verb of every engine writes these stores through its
extraction channels, and a release that ships only forward modelling still needs it. The
backward march that reads them is in ``wavefield_reconstruction.py`` of this folder.
``replay_checkpoint_segments`` (re-running the forward between two checkpoints) is here because the
telegrapher's forward verb calls ``checkpoint_source_wavefield``, which captures AND replays in one
function. ``kaiser_sinc_weights`` is here because the forward source footprints of every engine use
it (devito_utils).

The end of the file holds the two helpers that BOTH electromagnetic engines (Maxwell and the
telegrapher equation) use: ``MaterialGrid``, the permittivity, permeability and conductivity of
the ground at every node, and ``sponge_damping_profile``, the graded conductivity of a sponge
absorbing layer. They are here, and not in the Maxwell folder, so that the telegrapher engine
needs only this shared layer and not the Maxwell engine.

Imports: numpy, scipy, devito, GeoHawk.mpi_init / containers / devito_utils only.
"""

import contextlib
import math
import os
import pickle
import warnings
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union
from scipy.ndimage import zoom
from tqdm import tqdm
from devito import PrecomputedSparseTimeFunction, SparseTimeFunction, TimeFunction
from GeoHawk.mpi_init import (
    GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm, collective_guard, get_mpi_rank, mpi_print)
from GeoHawk.containers import Grid, _temp_sibling_path
from GeoHawk.simulations.devito_utils import AsyncChunkWriter
from typing import TYPE_CHECKING

# PMLParams (the width and the faces of the absorbing boundary layer) is named only in the type
# hints of MaterialGrid.pad_pml / unpad_pml below. The import sits under TYPE_CHECKING, which is
# False whenever the program actually runs: it is read only by code checkers (the CI lint step
# `ruff --select F82`, editors), so they can tell what the hint "PMLParams" refers to.
# Nothing changes when the simulation runs.
if TYPE_CHECKING:
    from GeoHawk.containers import PMLParams


def run_chunked_band_save(*, grid, bw, sim_dtype, n_comp, n_band,
                          load_sources, zero_receivers, apply_chunk, pull_band,
                          carry_state, level0_row=None, pull_probe=None,
                          desc="forward save-band (chunked, async I/O)"):
    """Engine-agnostic CHUNKED BAND-SAVE time loop (2026-08-06 dedup of the four engines'
    identical marching skeletons). Owns everything the engines used to copy: the on-disk
    band memmap ``(nt+1, n_comp, n_band)``, the :class:`AsyncChunkWriter` (one submit per
    block, private buffers, ``drain()`` before return), the block loop, the progress bar,
    and the optional forward probe trace. The PHYSICS stays with the caller, handed over
    as six small closures -- this driver never touches a field or an equation:

      load_sources(g, steps)   fill the chunk-relative source slots for levels [g, g+steps)
                               (the engine knows its slot convention: leapfrog engines use
                               rows [0:steps], 2nd-order engines rows [1:steps+1])
      zero_receivers()         zero the band receivers (+ probe, if any) before the apply
      apply_chunk(steps)       ONE op.apply for the block, in the engine's time convention
                               (leapfrog: time_m=0, time_M=steps-1; 2nd-order: 1..steps)
      pull_band(steps)   ->    a PRIVATE ``(steps, n_comp, n_band)`` host buffer of the
                               computed levels g+1 .. g+steps (the async-writer contract:
                               the driver hands the buffer over and never touches it again)
      carry_state(steps, more) shuffle the engine's stateful fields across the chunk seam
                               (``more`` is False after the final block -- 2nd-order engines
                               restore their ring buffers only when another block follows)
      level0_row()       ->    optional ``(1, n_comp, n_band)`` row for level 0 (engines
                               whose initial state can be non-rest submit the masked frame);
                               None writes plain zeros, matching the rest-state engines
      pull_probe(steps)  ->    optional ``(steps,)`` probe rows for levels g+1 .. g+steps

    Returns the probe trace (float64, level-indexed, length nt+1, trace[0]=0) when
    ``pull_probe`` is given, else None. Byte-identical to the four retired per-engine
    loops by construction: same rows, same buffers, same writer -- gated by the golden
    bit-compare of the dedup migration."""
    nt = int(grid.nt)
    n_chunk = min(int(bw.n_chunk), nt)
    # MPI DISCIPLINE (BAND-MANIFEST-RACE, 2026-10-14; architect design ARCHITECT_DESIGN_20261014).
    # Under MPI every rank (one process per piece of the model) runs this loop, and every
    # op.apply inside `apply_chunk` contains a halo exchange: each rank waits there for the
    # strip of grid points its neighbours send. If ONE rank raises before an apply, the others
    # wait for it forever -- the job hangs instead of failing (measured: rank 0 raised
    # FileNotFoundError at the manifest delete below while rank 1 waited in the first apply,
    # evidence_BAND_MANIFEST_RACE/). The rule this loop now follows: between its first and last
    # collective step, every line that touches the disk or this rank's own arrays either cannot
    # fail (it is idempotent) or runs inside `collective_guard`, which turns an error on any
    # rank into the SAME named error on every rank. The halo exchange itself cannot be guarded
    # (it lives inside devito), so this discipline is the only defence. On one rank every
    # guard is a no-op and the code below is the plain code it wraps.
    # DECIMATED STORES (2026-08-15). The solver still marches every level -- it must, the CFL
    # condition is a stability constraint -- so the engine's `pull_band` is untouched; what
    # changes is WHICH of the computed rows reach the disk. `band_stored_levels` is sorted, so the
    # levels of any contiguous block occupy a CONTIGUOUS store range and the AsyncChunkWriter
    # contract (one submit per block, private buffer) is unchanged. dr == 1 keeps the original
    # call byte-for-byte, buffer object included -- no fancy-index copy on the validated path.
    dr = int(getattr(bw, 'nominal_decimate_ratio', 1) or 1)
    radius = int(getattr(bw, 'fir_radius', 4))
    lev = band_stored_levels(nt, dr, radius) if dr > 1 else None
    n_store = (nt + 1) if lev is None else int(lev.size)
    # ATOMIC: the band is built under a temp name in the same directory and renamed over the
    # target only once every chunk has landed. Before this, a second writer's `open_memmap(w+)`
    # truncated the file under a concurrent reader ("mmap length is greater than file size",
    # measured 19/20 on a 20-way array job); a reader now sees either the previous complete
    # store or the new one, never a half-built one.
    _band_final = bw.band_path()
    _band_tmp = os.path.join(os.path.dirname(os.path.abspath(_band_final)),
                             f".{os.path.basename(_band_final)}.tmp{os.getpid()}")
    # Disk preparation: rank-local and able to fail (a full or missing disk), so it is decided
    # collectively before the first apply.
    with collective_guard(f'{desc}: prepare band store'):
        os.makedirs(bw.directory, exist_ok=True)
        # Invalidate the manifest BEFORE truncating the band: a run killed after this point must
        # leave a store that validate_band_manifest refuses, not the previous run's manifest
        # sitting next to a half-written band (audit 2026-08-13, S2#9). The manifest is ONE file
        # shared by all ranks and every rank deletes it, so "already gone" is success: the old
        # `if exists: remove` raced (two ranks both saw the file, the second remove found
        # nothing). Deleting on one rank plus a Barrier was rejected: the Barrier would be one
        # more collective step for a rank-local failure to hang on.
        try:
            os.remove(bw.manifest_path())
        except FileNotFoundError:
            pass
        band_mm = np.lib.format.open_memmap(_band_tmp, mode='w+',
                                            dtype=np.dtype(sim_dtype),
                                            shape=(n_store, int(n_comp), int(n_band)))
        writer = AsyncChunkWriter(band_mm, max_pending=int(getattr(bw, 'max_pending', 2)))
        if level0_row is None:
            band_mm[0] = 0.0        # level 0 is always stored: it opens the dense left margin
    if level0_row is not None:
        with collective_guard(f'{desc}: level-0 band row'):      # O136: rank-local mask/slab
            row0 = level0_row()
            writer.submit(0, 1, row0)
    fwd_trace = None
    if pull_probe is not None:
        fwd_trace = np.full(nt + 1, np.nan, dtype=np.float64)
        fwd_trace[0] = 0.0                                  # level 0 = rest
    bar = tqdm(total=nt, desc=desc) if get_mpi_rank() == 0 else None
    g = 0
    while g < nt:
        steps = min(n_chunk, nt - g)
        # the source samples and the zeroed receivers are this rank's own arrays
        with collective_guard(f'{desc}: load sources'):
            load_sources(g, steps)
            zero_receivers()
        apply_chunk(steps)
        # O136: rank-local band columns. The write hand-off, the probe rows and the carry of the
        # stateful fields across the chunk seam are rank-local too (the async writer reports an
        # earlier failed write at `submit`), so they share the verdict of the pull.
        with collective_guard(f'{desc}: band pull'):
            buf = pull_band(steps)
            if lev is None:
                writer.submit(g + 1, g + steps + 1, buf)
            else:
                k0 = int(np.searchsorted(lev, g + 1, side='left'))
                k1 = int(np.searchsorted(lev, g + steps, side='right'))
                if k1 > k0:
                    writer.submit(k0, k1, buf[lev[k0:k1] - (g + 1)])
            if pull_probe is not None:
                fwd_trace[g + 1:g + steps + 1] = pull_probe(steps)
            carry_state(steps, g + steps < nt)
        g += steps
        if bar:
            bar.update(steps)
    if bar:
        bar.close()
    # PUBLICATION. The writer reports a failed write only here, on the rank that hit it, so the
    # verdict is collective. The guard's vote is also the routine's last collective step and it
    # comes AFTER every rank's os.replace: when this function returns on any rank, EVERY rank's
    # band file is the new one. Without that, rank 0 could write the manifest (the "store is
    # complete" label) while rank 1's previous run's band still sat under the final name, and a
    # reader would accept the old numbers (measured with a delayed publication, stale-slab gate).
    with collective_guard(f'{desc}: publish band'):
        writer.drain()              # every queued write + flush -- mandatory before readback
        del band_mm
        os.replace(_band_tmp, _band_final)      # publish atomically; see the note at creation
    # vote after publish: on return every rank's slab is on disk
    return fwd_trace


# MEASURED shell reach per engine, 2026-08-18 (_diag_band_width.py for Maxwell,
# _diag_band_width_engines.py for the other three; sigma=0, fp64, deep-interior relative L2
# against an independent forward, thresholds identical at space_order 4 and 8):
#
#   engine        order 4   order 8    law          the row just below the threshold
#   maxwell           2         4      so // 2      order 8 width 3 -> 4.226e-03
#   telegrapher       2         4      so // 2      order 8 width 3 -> 1.786e-04
#   elastic           2         4      so // 2      order 8 width 3 -> 1.327e-03
#   acoustic          3         7      so  - 1      order 8 width 6 -> 7.952e-08
#
# ACOUSTIC IS THE OUTLIER and the reason this is a table and not a formula: its Laplacian is
# SPLIT through TimeFunction intermediates, so one time step differentiates twice and the
# composite reach is nearly `so` rather than `so//2`. A single "obvious" formula would have been
# right for three engines and quietly wrong for the fourth -- and wrong in the direction that
# does not raise: acoustic at order 8 with a 4-cell shell returns 2.7e-05 and no error.
#
# Its own tail is the warning about how gentle this failure looks: 2.7e-05, 1.7e-06, 7.9e-08 at
# widths 4, 5, 6 -- three rows that all read as "converged" before the real cliff at 7.
_BAND_SHELL_REACH = {'maxwell': lambda so: so // 2, 'telegrapher': lambda so: so // 2,
                     'elastic': lambda so: so // 2, 'acoustic': lambda so: so - 1}


def band_shell_reach(space_order, engine=''):
    """Cells of shell a correct reverse march needs at this order, for this engine.

    An UNKNOWN engine gets the conservative `space_order`: a new engine must be measured (add a
    row above) rather than inherit somebody else's stencil by default. Being too thick costs
    storage; being too thin costs correctness silently."""
    f = _BAND_SHELL_REACH.get(str(engine).strip().lower())
    return max(1, int(f(int(space_order)) if f is not None else int(space_order)))


def resolve_band_width(bw, space_order, engine=''):
    """Settle the shell thickness against the operator that will ACTUALLY run, and refuse a
    shell too thin to close the interior. Call this in a forward band saver, before the mask.

    MEASURED 2026-08-18 (3-D Maxwell, sigma=0, fp64, nt=2000, N=48, deep-probe relative L2 of
    the reconstruction against the forward truth; the floor ~1e-14 is GPU run-to-run jitter,
    not method error):

        order 4   width 1  2.400e-01 | width 2  1.764e-14  width 3  1.476e-14  width 4  1.379e-14
        order 8   width 1  3.433e-01   width 2  4.708e-02  width 3  4.226e-03 | width 4  1.414e-14

    The threshold is EXACTLY ``space_order // 2`` -- the reverse stencil's reach -- at both
    orders, and crossing it is an eleven-order-of-magnitude cliff rather than a gradient. The row
    immediately below the cliff is what makes this a gate and not a docstring: order 8 at width 3
    returns 0.4% error, a number a real workflow reads as "close enough" while being wrong.

    Two silent failures this closes:

    * ``BoundaryBandParams`` defaults ``fd_order`` to 4 and ``band_width`` to ``fd_order``, so a
      user who never mentions the order gets a 4-cell shell WHATEVER the engine runs at. The
      22nd-order glacier RTM configuration needs 11 and would have stored 4. The engines write
      the true order into the manifest only AFTER the save -- too late to fix the geometry.
      An inherited width is therefore re-targeted here at the running order.
    * An explicitly chosen width that is simply too thin is refused outright: the user asked for
      a specific number, so silently growing it would be a different kind of lie.

    Returns the width the shell must be built with.
    """
    if getattr(bw, 'band_kind', 'shell') == 'strip':
        refuse_strip_under_mpi(engine, 'capture')            # not rank-aware (2026-09-02)
        # Mulder (2018) one-point strip: the STORE is one layer by definition; the missing
        # reach is recovered by the reverse's normal-derivative machinery, not by stored
        # thickness. All strip CAPTURE gating concentrates here (the one choke point every
        # engine's band saver already passes through): engine whitelist, measured-instability
        # refusal, and pinning the resolved (M_t, n_i) onto the params so the manifest records
        # what the reverse must use.
        if engine not in ('acoustic', 'telegrapher'):
            raise ValueError(
                f"band_kind='strip' is not available on the {engine or 'this'} engine: "
                f"Mulder (2018)'s eq. 2 needs a SECOND-ORDER SCALAR update, and this engine "
                f"is a first-order staggered system (or has no reverse-time route). The "
                f"shell band and checkpoint routes remain available.")
        Mt, ni = validate_strip_params(space_order, bw.strip_time_derivs,
                                       bw.strip_interior, engine=engine)
        bw.strip_time_derivs, bw.strip_interior = int(Mt), int(ni)
        bw.strip_extension = strip_extension_default(space_order, engine)   # O19/O21-D: the writer pins it
        bw.strip_inset = strip_inset_default(space_order, engine)     # O21: the writer pins it
        return 1

    so = int(space_order)
    need = band_shell_reach(so, engine)
    if getattr(bw, 'band_width_is_default', False) and int(bw.band_width) != need:
        # An inherited width belongs to the container's fd_order default, which has nothing to do
        # with the order running. Re-target it at what this engine MEASURABLY needs -- not at
        # `so`, which was the historical default and is twice the requirement on three of the
        # four engines.
        mpi_print(f"{engine} band: shell thickness inherited from the container default "
                  f"(fd_order={bw.fd_order}); re-targeting to what {engine or 'this engine'} "
                  f"needs at space_order {so} -> band_width {bw.band_width} -> {need}.")
        bw.fd_order, bw.band_width = so, need
    if int(bw.band_width) < need:
        raise ValueError(
            f"{engine} band store: band_width={bw.band_width} is thinner than the reverse "
            f"stencil's reach at space_order={so} (this engine needs >= {need}). This does not "
            f"fail loudly at run time -- it returns a quietly wrong reconstruction, and gently "
            f"enough to look converged (acoustic at order 8 reads 2.7e-05, 1.7e-06, 7.9e-08 at "
            f"widths 4, 5, 6 before the real cliff at 7). Raise band_width to at least {need}.")
    return int(bw.band_width)


def _trim_slices(shape, trim, stored=False):
    """Which spatial axes the seed's rim is cut from -- the ones that HAVE a rim.

    A run with a collapsed dimension (2-D TM Maxwell keeps its seeds UNSQUEEZED at (nx, 1, nz))
    carries a size-1 axis with neither PML nor band shell, and slicing `trim` off both of its
    ends produces a length-0 axis. That is what broke the TM gates the first time this landed:
    `boundary_band_mask` takes the ACTIVE (collapsed) shape, so only the axes it puts a shell on
    are the ones with something to cut."""
    k = int(trim)
    if stored:                                   # `shape` is already trimmed: same axes, no test
        return tuple(slice(k, -k) if s > 1 else slice(None) for s in shape)
    return tuple(slice(k, -k) if s > 2 * k else slice(None) for s in shape)


class BandSeed:
    """The reverse march's initial condition: what it holds, how it is stored, how it comes back.

    WHY THIS EXISTS, AND IT IS NOT THE COMPRESSION. The seed is full frames of the PADDED grid --
    one time level for first-order-in-time systems, two for second-order ones -- and until now it
    was a bare ndarray plus four independent copies of the layout rule:

        maxwell      np.stack([field_map[c].data[0] for c in comps]).reshape((n_comp,) + shape)
        elastic      np.stack([F[c].data[0] for c in BW_COMPS])
        acoustic     np.stack([last_new, last_sec])[:, None]        -> (2, 1, *padded)
        telegrapher  np.stack([last_new, last_sec])[:, None]        -> (2, 1, *padded)

    Those four lines encode an asymmetry nobody owns: ``seed_levels == 1`` has NO level axis (the
    legacy layout) and ``seed_levels > 1`` does. It survives only in comments, and a second
    on-disk representation would double the copies. That is the argument for a class.

    ``mode``:
      ``'dense'``  the validated route, and byte-for-byte the ``.npy`` the engines have always
                   written -- every store on disk keeps loading, and a seed written through this
                   class is indistinguishable from one written before it existed.

    WHY A LOSSY MODE IS ADMISSIBLE AT ALL (this corrects an earlier claim in this file's family):
    "the seed is the initial condition, so its error propagates through every step" is true and
    does NOT imply the seed must be exact. The lossless reverse march is reversible and near
    energy-conserving, so a perturbation of the initial state evolves as a solution of the same
    homogeneous system and its relative size stays roughly CONSTANT. Band error is injected every
    step and accumulates; seed error is injected once and does not. The seed is the MORE tolerant
    of the two. The exception is real: with sigma != 0 the reverse divides by Ce_a < 1 and
    everything is amplified by exp(sigma*T/eps), so lossy modes must be refused there.
    """

    __slots__ = ('array', 'seed_levels', 'components', 'mode', 'trim')

    def __init__(self, array, seed_levels, components, mode='dense', trim=0):
        self.array = np.asarray(array)
        self.seed_levels = int(seed_levels)
        self.components = tuple(str(c) for c in components)
        self.mode = str(mode)
        self.trim = int(trim)
        want = (2 if self.seed_levels > 1 else 1)
        if self.array.ndim <= want:
            raise ValueError(
                f"BandSeed array has {self.array.ndim} axes, too few for seed_levels="
                f"{self.seed_levels} (expected {'(levels, comps, *grid)' if want == 2 else '(comps, *grid)'})")
        if self.seed_levels > 1 and self.array.shape[0] != self.seed_levels:
            raise ValueError(f"BandSeed leading axis {self.array.shape[0]} != seed_levels "
                             f"{self.seed_levels}")
        if self.array.shape[want - 1] != len(self.components):
            raise ValueError(f"BandSeed component axis {self.array.shape[want - 1]} != "
                             f"{len(self.components)} components {self.components}")

    @property
    def grid_shape(self):
        return tuple(int(x) for x in self.array.shape[(2 if self.seed_levels > 1 else 1):])

    @property
    def nbytes(self):
        return int(self.array.nbytes)

    # ---- capture -------------------------------------------------------------------------
    @classmethod
    def capture(cls, frames, components, dtype, seed_levels, shape=None, trim=0):
        """Build a seed from live solver state. ``frames[level][component]``, newest level first.

        THE LAYOUT RULE LIVES HERE AND NOWHERE ELSE: one level collapses to ``(n_comp, *shape)``
        -- the legacy layout, kept so the file stays byte-identical -- and more than one keeps
        ``(seed_levels, n_comp, *shape)``. ``shape`` reshapes an ACTIVE (collapsed) grid back to
        the padded one, which is a pure C-order reshape over singleton axes."""
        seed_levels = int(seed_levels)
        if len(frames) != seed_levels:
            raise ValueError(f"capture got {len(frames)} levels, seed_levels={seed_levels}")
        a = np.stack([np.stack([np.asarray(f).copy() for f in lv]) for lv in frames]
                     ).astype(dtype)
        if seed_levels == 1:
            a = a[0]
        if shape is not None:
            lead = a.shape[:(2 if seed_levels > 1 else 1)]
            a = a.reshape(lead + tuple(int(x) for x in shape))
        if int(trim) > 0:
            a = np.ascontiguousarray(a[(Ellipsis,) + _trim_slices(
                a.shape[(2 if seed_levels > 1 else 1):], int(trim))])
        return cls(a, seed_levels, components, mode='dense', trim=int(trim))

    # ---- the rim -------------------------------------------------------------------------
    # THE SEED DOES NOT STORE THE ABSORBING RIM, and it never builds it either -- `capture`
    # slices the interior straight out of the solver state, so the padded stack is not
    # materialized at all. `boundary_band_mask` puts the shell at `pml_width` from every edge,
    # so "the rim" is exactly the region OUTSIDE the shell, whatever faces carry a PML.
    #
    # MEASURED 2026-08-18, all four engines: fill the rim with noise at full field amplitude and
    # reconstruct. Interior max|difference| against the untouched seed:
    #
    #   acoustic     0.000e+00      telegrapher  0.000e+00      elastic  0.000e+00
    #   maxwell      5.26e-10, against a 6.27e-10 floor -- re-running the IDENTICAL job differs
    #                by more (that engine's 3-D path is not bit-reproducible on this GPU)
    #
    # Three of the four are bit-identical, and the fourth is below its own machine's
    # reproducibility. The reason: the reverse runs with the absorbing layer OFF and the shell,
    # which `resolve_band_width` now guarantees is at least the stencil's reach, seals the
    # interior -- nothing stored outside it can be read. Before that guarantee existed this
    # saving was not safe to take, which is why it was refused on 2026-08-17 and taken now.

    # ---- storage -------------------------------------------------------------------------
    def save(self, path):
        if self.mode != 'dense':
            raise NotImplementedError(f"BandSeed.save: unknown mode {self.mode!r}")
        # MPI (BAND-MANIFEST-RACE, architect ruling Q1, 2026-10-14). Every rank saves its own
        # seeds -- the last full frames of its piece of the model -- right after the band loop,
        # and the manifest ("this store is complete") is written next. Two hazards, one guard:
        # (1) a disk failure on one rank must fail every rank, or the others wait forever in the
        # next collective step; (2) no rank may write the manifest while a neighbour's PREVIOUS
        # seeds still sit under the final name. The publication (os.replace inside atomic_path)
        # therefore happens INSIDE the guarded block, and the guard's vote is the first
        # collective step every engine meets after its seed save. On one rank: the plain code.
        with collective_guard('band seeds: save'):
            with atomic_path(path) as _tmp:  # same bytes as the four engines wrote; published atomically
                np.save(_tmp, self.array)
                if not _tmp.endswith('.npy'):  # np.save appends .npy when the name lacks it
                    os.replace(_tmp + '.npy', _tmp)
        # vote after publish: on return every rank's seeds are on disk
        return path

    @classmethod
    def load(cls, path, seed_levels, components, mode='dense', trim=0):
        if mode != 'dense':
            raise NotImplementedError(f"BandSeed.load: unknown mode {mode!r}")
        return cls(np.load(path, mmap_mode='r'), seed_levels, components, mode='dense',
                   trim=int(trim))

    def restore(self):
        """The PADDED array the reverse operator seeds from -- the rim comes back as zeros.

        Zeros and not the original values: the rim is provably not read (see the note above), and
        S1 of that experiment IS this reconstruction -- the rim was zeroed and the interior came
        back bit-identical on three engines and inside the jitter floor on the fourth."""
        if self.trim <= 0:
            return np.ascontiguousarray(self.array)
        k, lead = self.trim, (2 if self.seed_levels > 1 else 1)
        sl = _trim_slices(self.array.shape[lead:], k, stored=True)
        full = self.array.shape[:lead] + tuple(
            s + 2 * k if isinstance(x.start, int) and x.start else s
            for s, x in zip(self.array.shape[lead:], sl))
        out = np.zeros(full, dtype=self.array.dtype)
        out[(Ellipsis,) + _trim_slices(full, k)] = self.array
        return out


# ---------------------------------------------------------------- one-point strip (Mulder 2018)
# W. A. Mulder, Geophysics 83(1) T31-T38 (2018): store the outermost model-zone layer ONLY;
# the reverse march recovers the even normal derivatives it is missing from the stored time
# series via the PDE itself (his eq. 2) and completes its one-sided stencils with a stabilized
# polynomial extrapolation. A THIRD MODE next to the exact shell and the decimated band:
# exact only at space_order=2, an h^q approximation above it (his Table 2). The algorithm was
# validated OUTSIDE the library first (STRIP_BOUNDARY_PLAN.md Phase A; sixty-plus gate rows in
# test_devito_strip_boundary/RESULTS.md, 2D+3D, lossless+lossy); the numbers cited below are
# from that ledger. Everything in this section is geometry and numerics -- the physics (which
# in-plane weights, which 1/(v^2 dt^2) scaling, and the engine's own reverse operator) stays
# in the engine layers, per this module's layering contract.


# The one place that says which orders the strip route supports. The strip route (in
# common/wavefield_reconstruction.py) checks its stencil tables against this tuple AT IMPORT,
# so adding an order-10 table without updating this tuple (or vice versa) fails immediately
# instead of at the end of a forward run.
STRIP_SUPPORTED_ORDERS = (2, 4, 6, 8)


def strip_defaults(space_order):
    """(M_t, n_i) defaults: Mulder's stability floor (his eq. 6) and natural count n_i=M-M_t."""
    so = int(space_order)
    Mt = max(0, int(np.ceil((so - 5) / 4.0)))
    return Mt, so - Mt


# O21-D (derivation O21_INSET_DERIVATION.tex, 2026-09-03): how deep the CPML reaches INTO the model zone
# in the sense that matters for an exact reverse -- the nodes whose forward update reads a
# memory-carrying sample. The acoustic scheme is two staggered passes (A = D p on the half grid
# with Phi, P = D A on the nodes with Psi; Phi/Psi live on the PML slabs, the '+' slab one cell
# wider so both faces are symmetric): a node's divergence reads half samples up to so/2 - 1/2
# away, and the innermost slab half sample sits 1/2 inside the interface, so the so/2 nodes
# nearest each face are "halo" nodes -- sigma = 0 there, yet their update is not the plain
# scheme. The telegrapher's absorber is a node-local conductivity sponge (no memory, no half
# samples): its halo is 0. An unknown engine must be measured (the geometry gate shows how).
_STRIP_HALO = {'acoustic': lambda so: so // 2, 'telegrapher': lambda so: 0}


def strip_halo_depth(space_order, engine=''):
    """Cells inside the model-zone edge whose forward update still reads a CPML memory sample
    (O21-D). Raises for an engine with no measured entry: the strip route is only open to the
    two engines in the table, and a new one must be measured before it gets a number."""
    so = int(space_order)
    if engine not in _STRIP_HALO:
        raise ValueError(f"strip: no measured CPML halo depth for engine {engine!r}; "
                         f"measure it (test_strip_geometry_is_inside_the_pure_scheme_zone shows how) "
                         f"before opening the strip route to this engine.")
    return int(_STRIP_HALO[engine](so))


def strip_extension_default(space_order, engine=''):
    """O21-D: how many samples of the strip line are stored BEYOND each end. The beta series
    applies the in-plane second-derivative stencil (reach r_L: acoustic so-1, telegrapher so/2)
    M_t times at the ring cells, so the exact in-plane stencil at a ring corner needs M_t*r_L
    true samples past the corner; with fewer the tail is edge-clamped (O19 measured three samples
    already restored the ppw convergence at so=8 -- consistent with the composed weight tail
    2.0e-4 / 1.3e-5 / 4.9e-7 -- but the derivation takes the exact count). M_t = 0 at so <= 4
    (no in-plane stencil is ever applied) gives 0: the line is exactly the ring."""
    so = int(space_order)
    Mt, _ = strip_defaults(so)
    return int(Mt * band_shell_reach(so, engine))


def strip_inset_default(space_order, engine=''):
    """O21-D: the ring sits `inset` cells inside the model-zone edge, with
        inset = max(halo + r_L - 1, extension),
    so that (C1) the ring cell, (C2) every cell the reverse updates, and (C3) the r_L - 1
    exterior cells the reverse's Laplacian reads past the ring are all PLAIN-SCHEME cells --
    their forward update was the undamped stencil, so the extrapolated exterior is the model-zone
    solution's polynomial continuation and the reverse is the exact inverse up to the O(h^q)
    extrapolation truncation -- and (C4, the user's rule) the stored line extension never enters
    the PML. F1 (2026-09-03) measured what happens when C3 fails: a floor proportional to the PML
    strength that resolution cannot remove. Storage is unchanged; the reconstructed zone shrinks
    by `inset` cells per side (acoustic so=8: 10; telegrapher so=8: 4)."""
    so = int(space_order)
    rL = int(band_shell_reach(so, engine))
    return int(max(strip_halo_depth(so, engine) + rL - 1, strip_extension_default(so, engine)))


def strip_line_mask(shape, pml_width, extension, inset=0):
    """O19 store geometry: the one-point ring of the model zone PLUS each face line extended by
    `extension` samples into the PML zone at both ends (the line's own axis stays on the ring).
    2D: four lines of length N + 2*ext (corner blocks overlap and are stored once). The
    extension carries the true forward field along the same line, so the beta series can
    apply its full in-plane stencil at the ring corners instead of edge-clamping."""
    shape = tuple(int(s) for s in shape); ext = int(extension); ins = int(inset)
    pad = int(pml_width) + ins           # O21: the ring is inset by `inset` cells from the model-zone edge
    if ext < 0 or ext > pad:
        raise ValueError(f"strip_line_mask: extension {ext} must lie in [0, pml_width+inset={pad}]")
    if ins < 0:
        raise ValueError(f"strip_line_mask: inset must be >= 0, got {ins}")
    m = boundary_band_mask(shape, pad, 1)
    nd = len(shape)
    for a in range(nd):
        for fi in (pad, shape[a] - 1 - pad):            # the two faces normal to axis a
            sel = [slice(pad - ext, n - pad + ext) for n in shape]   # tangential extent incl. extension
            sel[a] = fi
            m[tuple(sel)] = True
    return m


def validate_strip_params(space_order, strip_time_derivs, strip_interior, engine=''):
    """Refuse, at capture time and again at reverse time, every strip configuration this
    library cannot run or has measured unstable. Returns the validated (M_t, n_i).

    Five clauses, each naming its alternative. Which one CARRIES each refusal was enumerated
    (2026-09-02; "fires alone" counts over the DOMAIN so in {2,4,6,8} x M_t in 0..7 x n_i in
    0..19 -- the counts are domain-dependent, the two range-free facts are clause 2 = 0 and
    the closed-form proof under it):
      1. M_t below Mulder's eq.-6 floor        -- fires alone on 10 cells. An ACCURACY contract,
         not the stability wall: gate A7 measured those cells (so=6/8, M_t=0, n_i<=5) STABLE;
         below the floor the scheme is at most fourth order (his Table 2). Kept as a refusal
         because the paper recommends it.
      2. n_i >= 6 + 3*M_t                       -- the A7 blow-up line, but ZERO load-bearing
         under the current floor. PROOF (not just the enumerated 0 cells):
             M_t >= floor  =>  4*M_t >= so-5  =>  so-M_t <= 3*M_t+5 < 6+3*M_t;
             clause 3 silent  =>  n_i <= so-M_t <= 3*M_t+5 < 6+3*M_t  =>  clause 2 silent;
             hence reject(clause 2) is a SUBSET of reject(clause 3).
         It only chooses the message today. KEEP IT ANYWAY: the inclusion above rests on the
         floor, so relaxing clause 1 makes this clause the live wall again.
      3. n_i + M_t > space_order                -- fires alone on 387 cells; THIS is the clause
         that actually fences the measured instability today (and the (6,1,8) cell that blew
         one cell earlier than the published table).
      4. n_i < 1 above order 2                  -- nothing to fit (18 cells).
      5. space_order not in STRIP_SUPPORTED_ORDERS -- no stencil table (orders 10/22 would
         otherwise run a full forward and die at the reverse with a bare KeyError).
    """
    so = int(space_order)
    if so not in STRIP_SUPPORTED_ORDERS:
        raise ValueError(
            f"{engine} strip: space_order={so} is not supported by the strip route (stencil "
            f"tables cover orders {', '.join(map(str, STRIP_SUPPORTED_ORDERS))}). "
            f"Use the shell band or the checkpoint route.")
    Mt_def, ni_def = strip_defaults(so)
    Mt = Mt_def if strip_time_derivs is None else int(strip_time_derivs)
    ni = ni_def if strip_interior is None else int(strip_interior)
    if Mt < Mt_def:
        raise ValueError(
            f"{engine} strip: strip_time_derivs={Mt} is below Mulder's recommended floor "
            f"{Mt_def} for space_order={so} (eq. 6; measured STABLE at gate A7 but at most "
            f"fourth-order accurate -- an accuracy contract). Raise M_t or use the shell band.")
    if ni >= 6 + 3 * Mt:
        raise ValueError(
            f"{engine} strip: strip_interior={ni} is inside the measured instability region "
            f"n_i >= 6+3*M_t = {6 + 3 * Mt} (gate A7, test_devito_strip_boundary/RESULTS.md).")
    if ni + Mt > so:
        raise ValueError(
            f"{engine} strip: n_i + M_t = {ni + Mt} exceeds space_order={so}; an "
            f"over-parameterised cell blew earlier than the published table (gate A7).")
    if so > 2 and ni < 1:
        raise ValueError(f"{engine} strip: space_order={so} needs strip_interior >= 1.")
    return Mt, ni


def _mpi_world_size():
    """Number of MPI ranks this process runs under, 1 when devito is not in MPI mode. Read from
    the communicator, not from DEVITO_MPI (that flag is set for a 1-rank run too)."""
    try:
        from devito import configuration
        if not configuration['mpi']:
            return 1
        from mpi4py import MPI
        return int(MPI.COMM_WORLD.Get_size())
    except Exception:            # no mpi4py / no devito MPI build: single rank by construction
        return 1


def refuse_strip_under_mpi(engine, stage):
    """The strip store is not rank-aware (measured 2026-09-02, 2 ranks: the capture sampled the
    GLOBAL mask on each rank's LOCAL data and both ranks wrote the same files -- a half-size band
    with a manifest claiming the full one; the reverse was then refused only by the shape gate).
    Until the strip route learns the local/global column map, it refuses under more than one
    rank at both choke points, loudly, pointing to the route that works."""
    n = _mpi_world_size()
    if n > 1:
        raise ValueError(
            f"band_kind='strip' is single-rank only ({engine or 'this engine'} {stage} under "
            f"{n} MPI ranks): the strip capture samples the global shell mask on each rank's "
            f"local data and writes a truncated store with a full-size manifest. Run the strip "
            f"route on one rank, or use the checkpoint route under MPI.")


def band_mpi_layout(lo, hi):
    """Describe the band store's column split so a manifest can be honest about it.

    Returns ``dict(n_ranks=, band_points=GLOBAL, band_lo=[...], band_hi=[...])`` -- every rank
    gets the same answer, so every rank may write it and the single manifest file cannot end up
    describing only whoever wrote last.

    WHY THE MANIFEST MUST CARRY THIS. Under MPI each rank saves its own band file holding the
    GLOBAL COLUMN RANGE ``[lo, hi)`` that devito handed it (contiguous in the `argwhere(mask)`
    ordering -- the point-index axis, NOT geometry: measured on a 2-D shell, the index split
    lands INSIDE a grid column and puts 236 points on rank 0 where the spatial split would put
    238). Without the ranges recorded, a store written at 2 ranks looks exactly like a complete
    store with half the band points -- the manifest reports the LOCAL count and nothing says
    otherwise. That is the failure this project keeps finding: a partial artefact that presents
    itself as a whole one.

    With them recorded, reading at a DIFFERENT rank count is pure interval arithmetic -- rank j
    of M wants some ``[lo', hi')`` and takes the intersecting pieces from the N files -- so the
    per-rank layout costs nothing in portability and keeps the parallel I/O.
    """
    if GLOBAL_SIZE == 1:
        return dict(n_ranks=1, band_points=int(hi - lo),
                    band_lo=np.array([int(lo)], dtype=np.int64),
                    band_hi=np.array([int(hi)], dtype=np.int64))
    pairs = _comm.allgather((int(lo), int(hi)))
    los = np.array([a for a, _ in pairs], dtype=np.int64)
    his = np.array([b for _, b in pairs], dtype=np.int64)
    order = np.argsort(los)
    los, his = los[order], his[order]
    if los[0] != 0 or not np.array_equal(los[1:], his[:-1]):
        raise RuntimeError(
            f"the band column blocks are not a contiguous cover: lo={los.tolist()} "
            f"hi={his.tolist()}. Saving them would produce a store with gaps or overlaps that "
            f"nothing downstream could detect.")
    return dict(n_ranks=int(GLOBAL_SIZE), band_points=int(his[-1]),
                band_lo=los, band_hi=his)


@contextlib.contextmanager
def atomic_path(final_path):
    """Yield a temp path in the same directory; rename it over `final_path` on clean exit.

    A reader either sees the previous complete file or the new complete one -- never a partly
    written one. `os.replace` is atomic within a filesystem, which is why the temp file is placed
    beside the target rather than in /tmp. On an exception the temp file is removed and the
    existing store is left untouched."""
    final_path = str(final_path)
    d = os.path.dirname(os.path.abspath(final_path))
    os.makedirs(d, exist_ok=True)
    # unique per write (pid + random digits; PID-TEMP-NAME): the cleanup below can then only
    # ever remove this write's own temporary file, never another writer's
    tmp = _temp_sibling_path(final_path)
    try:
        yield tmp
        os.replace(tmp, final_path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def fill_band_manifest(bw, **fields):
    """Assign the given manifest fields on a BoundaryBandParams and persist it
    (``bw.save(overwrite=True)``). Pure plumbing shared by the four engines' band savers:
    each engine passes EXACTLY the fields (and value types) it always wrote, so stored
    manifests stay byte-compatible; what is deduplicated is the boilerplate, not the
    schema. The caller remains the single authority on components/seed_levels/variant."""
    for k, v in fields.items():
        setattr(bw, k, v)
    # Every rank writes the same shared manifest (atomically: temp name + os.replace, so the
    # last identical copy wins). A failure on one rank is made collective (BAND-MANIFEST-RACE):
    # the engines meet further collective steps after this call.
    with collective_guard('band manifest: write'):
        bw.save(overwrite=True)


# =============================================================================
# REVERSE-TIME SOURCE-WAVEFIELD RECONSTRUCTION -- physics-agnostic machinery
#
# Two routes reconstruct a forward SOURCE wavefield backwards in time (G^-1), and every
# engine needs the same scaffolding for both. The physics (the field equations) stays in
# the engine layers; everything here is geometry, storage and scheduling.
#
#   'band'       Yang, Gao & Wang (2014), Computers & Geosciences 68, 64-72. The forward
#                saves a thin shell of the wavefield ("effective boundary") at every level;
#                the reverse marches the EXACT ALGEBRAIC INVERSE of the forward stencil with
#                the absorbing boundary switched OFF, restoring the shell each step. The
#                interior is bit-reversible, so it reconstructs to round-off.
#   'checkpoint' Griewank & Walther (2000) Algorithm 799 / Symes (2007) Geophysics 72(5).
#                The forward captures a few full states; the reverse RE-RUNS the forward
#                between them. Values come from forward recompute -> bit-identical to the
#                forward, and immune to any dissipation the inverse route would amplify.
# =============================================================================

def boundary_band_mask(shape, pml_width, band_width):
    """Boolean mask (padded-grid shape) of the effective-boundary BAND: the model-zone points
    within ``band_width`` cells of the model-zone boundary. Model zone = grid minus the PML shells.

    This is the shell the forward saves and the reverse restores. It shields the interior: a
    reverse stencil centred on the innermost genuinely-reconstructed point reaches at most
    ``band_width`` cells outward and therefore only ever reads restored (exact) values, never the
    PML region -- which is NOT time-reversible and is simply never reconstructed.

    Sizing rule: ``band_width`` must cover the reach of one reverse step, and that reach was
    REASONED here as `so` for every engine ("two chained passes of radius so/2"). MEASURED
    2026-08-18, the reasoning was right once out of four times -- maxwell, telegrapher and
    elastic need only `so//2`, and acoustic needs `so-1`. See `band_shell_reach`, which is the
    authority; this function is pure geometry and takes the thickness as given.
    """
    # ndim-generic (1D/2D/3D): `shape` is the ACTIVE (collapsed) grid, so a 2D elastic run passes a
    # 2-tuple and the band is a 2D ring. With a 3-tuple it is exactly the previous 3D shell.
    shape = tuple(int(s) for s in shape)
    pad = int(pml_width)
    bw = int(band_width)
    in_zone = np.zeros(shape, dtype=bool)
    in_zone[tuple(slice(pad, n - pad) for n in shape)] = True
    deep = np.zeros(shape, dtype=bool)
    deep[tuple(slice(pad + bw, n - pad - bw) for n in shape)] = True
    return in_zone & ~deep


def unit_band_injection(devito_grid, idx, nt, name, dtype):
    """A band RE-INJECTION object (O133, architect ruling (ii)): one point per band cell, unit weight,
    written into its own node only (a precomputed injection with window R = 1). ``idx`` are the
    integer node indices of the band (``np.argwhere(mask)``): node-aligned by construction, which is
    asserted. One point per cell means no two points share a written cell, so the injection is
    deterministic under threads and on a device without colouring."""
    from GeoHawk.simulations.devito_utils import _named_precomputed, _unit_node_coeffs
    gp = np.asarray(idx, dtype=np.int64)
    shape = tuple(int(n) for n in devito_grid.shape)
    if gp.ndim != 2 or gp.shape[1] != len(shape) or np.any(gp < 0) or np.any(gp >= np.asarray(shape)):
        raise ValueError(f"{name}: band indices {gp.shape} do not lie on the {shape} grid's nodes")
    if len(np.unique(gp, axis=0)) != len(gp):
        raise ValueError(f"{name}: two band points on one node")
    return _named_precomputed(PrecomputedSparseTimeFunction, name, devito_grid, gp,
                              _unit_node_coeffs(len(gp), len(shape)), 1, dtype, nt=nt)  # sparse-dtype: exempt


def band_receivers(devito_grid, mask, spacing, nt, prefix, comps, dtype=None, inject_only=False):
    """One SparseTimeFunction per component, sampling the boundary band of :func:`boundary_band_mask`.

    The forward ``interpolate()``s the fields into these (read-only append to the untouched PDE
    stencil); the reverse ``inject()``s them back. Coordinates are PLAIN NODE coordinates
    ``idx * spacing`` and are bit-exact even on STAGGERED fields (verified in the Maxwell engine)
    -- do NOT hand-shift them by half a cell, and note the injection carries no 1/dV volume factor
    (unlike a physical point source): the points land exactly on nodes, so the weight is 1.

    ``comps`` pins axis 1 of the band file; both runs must use the SAME order (the engine owns it,
    e.g. Maxwell BW_COMPS = 6 Yee components, elastic = 3 velocities + 6 stresses).
    Returns (recs, n_band, idx).
    """
    idx = np.argwhere(mask)
    n_band = int(len(idx))
    coords = (idx * np.array(spacing, dtype=np.float64)).astype(np.float64)
    # MATCH THE GRID (2026-08-14). These points are node-aligned, so what sets the interpolation
    # weight is whether the coordinates are CONSISTENT with the grid's own origin/spacing
    # arithmetic -- not how precise they are. Measured (spacing 0.05, band sample vs the node's
    # own value): matched 32/32 exact below ~512 cells, matched 64/64 at round-off, MIXED
    # 1e-6..1e-5 at EVERY size. Pinning fp64 here put fp32 runs in the mixed column and also
    # doubled the band machinery's device memory. Sources and receivers at arbitrary physical
    # positions are the opposite case and keep their fp64 hardening.
    dtype = devito_grid.dtype if dtype is None else dtype
    recs = {}
    if inject_only:
        # O133 (architect ruling (ii)): the REVERSE re-injection writes each band sample into its
        # own node and nowhere else -- a unit-weight, one-cell (R = 1) precomputed injection. The
        # points are node-aligned BY CONSTRUCTION (integer indices of the mask), so this is the
        # same operator as the linear interpolation's weight 1, minus the +0.0 (or, on large
        # grids, round-off-nonzero) weights the linear form put on the neighbouring nodes. With
        # one point per cell no two points share a written cell: deterministic under threads
        # and on a device, without colouring.
        for c in comps:
            recs[c] = unit_band_injection(devito_grid, idx, nt, f'{prefix}_{c}', dtype)
        return recs, n_band, idx
    for c in comps:
        r = SparseTimeFunction(dtype=dtype, name=f'{prefix}_{c}', grid=devito_grid, npoint=n_band, nt=nt)  # sparse-dtype: exempt
        r.coordinates.data[:] = coords
        recs[c] = r
    return recs, n_band, idx


# -----------------------------------------------------------------------------
# DECIMATED BAND STORES -- storing the shell below the CFL rate
#
# The band is written at every time level because the CFL condition forces that rate on the
# SOLVER. The stored trace is band-limited by the source, and the solver typically oversamples
# it by one to two orders of magnitude, so storing every ``dr``-th level and interpolating the
# rest back costs accuracy, not information (Yang, Brossier & Virieux 2016, Geophysics 81(5),
# T197-T209; our own measurement and its limits: CG2026_recon/DECIMATED_BOUNDARY.tex).
#
# THIS IS A SECOND MODE, NEVER A REPLACEMENT. A dense band reconstructs to round-off; a
# decimated one does not, and cannot. Measured on lossless 3-D Maxwell at 160 solver samples
# per period of f0: dr=16, radius=4 gives ~10x effective compression at 3.5e-3 relative error.
# Useful for imaging; disqualifying wherever the machine-precision property is the point.
#
# The ends are stored DENSELY over a margin of ``radius*dr`` levels. Every alternative was
# measured and rejected (clamping the window inward is windowed-sinc EXTRAPOLATION and gets
# WORSE with radius; shrinking the radius pins the error at the first interpolated level).
# Dense margins remove every edge case -- an interpolated target always has ``radius`` uniformly
# spaced nodes on each side, so all stencils are identical and the weights depend only on
# ``j % dr`` -- and they make the two physically important ends exact: t=nt carries the
# reverse-march seed, t=0 is where the reconstruction terminates.
#
# NO DFT INTERPOLATOR HERE, deliberately. A global DFT needs the whole time axis and cannot be
# evaluated inside the descending chunked reverse loop; it is an offline reference only.
# -----------------------------------------------------------------------------

def band_dense_margin(dr, radius):
    """Dense margin at each end that guarantees a full centred stencil everywhere."""
    return int(radius) * int(dr)


def band_interp_grid(nt, dr):
    """The INTERPOLATION grid: 0, dr, 2dr, ... <= nt.  Always uniformly spaced.

    Distinct from :func:`band_stored_levels`, which also holds the dense end margins. Interpolation
    nodes are drawn from here and only here, which is what keeps the node spacing exactly ``dr``
    for every stencil in the record.
    """
    return np.arange(0, int(nt) + 1, int(dr), dtype=np.int64)


def band_stored_levels(nt, dr, radius):
    """Dense level indices a decimated store holds: uniform grid + dense ends."""
    nt, dr, radius = int(nt), int(dr), int(radius)
    if nt < 0:
        raise ValueError(f"nt must be >= 0, got {nt}.")
    if dr < 1:
        raise ValueError(f"dr must be >= 1, got {dr}.")
    if radius < 1:
        raise ValueError(f"radius must be >= 1, got {radius}.")
    E = band_dense_margin(dr, radius)
    if 2 * E >= nt + 1:                       # record too short to decimate at all
        return np.arange(nt + 1, dtype=np.int64)
    return np.unique(np.concatenate([
        np.arange(0, E, dtype=np.int64),
        band_interp_grid(nt, dr),
        np.arange(nt + 1 - E, nt + 1, dtype=np.int64),
    ]))


def kaiser_sinc_weights(x, nodes, beta=6.0):
    """Kaiser-windowed sinc weights of ``nodes`` at ``x``, both in NODE SPACINGS.

    ``sinc`` is defined on unit spacing, so the caller must pass offsets already divided by the
    node spacing -- passing raw dense-level indices makes the operator degrade as the stencil
    widens (measured 0.15 -> 1.09 for radius 2 -> 6) instead of improving, which reads as a
    windowing bug. The window spans the full stencil (half-width n/2) and the weights are
    normalised so a constant field is preserved exactly: a DC error would be re-injected at
    every reverse step.
    """
    from scipy.special import i0 as _bessel_i0
    nodes = np.asarray(nodes, dtype=np.float64)
    n = nodes.size
    u = x - nodes
    r = np.clip(u / (0.5 * n), -1.0, 1.0)
    win = _bessel_i0(beta * np.sqrt(np.maximum(0.0, 1.0 - r * r))) / _bessel_i0(beta)
    w = np.sinc(u) * win
    s = w.sum()
    return w / s if s != 0.0 else w


class PackedCheckpointStore:
    """Fixed-length packed checkpoint container for revolve-style checkpointing (any engine).

    One checkpoint record packs, per state field, either the WHOLE volume ('full': the primary
    fields) or only the PML face SLABS (('psi', axis): the CPML memory variables). The slab-only
    storage is LOSSLESS -- but only under a precondition on the solver: in a single-buffer-psi
    ("type1") layout the psi are updated ONLY on the PML subdomains, so psi is EXACTLY 0 outside
    the PML band. If an engine ever touches psi in the interior, slab-only storage silently
    corrupts the checkpoint; pass every field as 'full' in that case.

    All ``n_slots`` records live in ONE contiguous buffer (``backend='ram'``) or ONE memmap file
    (``backend='disk'``) -- never scattered per-field files. A LIFO free-slot pool hands slots to
    the revolve capture/restore/release (peak live <= c).

    ``state_kinds[i]`` is ``'full'`` or ``('psi', axis)`` with axis in {'x','y','z'} -- the axis
    the psi differentiates along, which is what decides WHICH face slabs are non-zero.
    ``plus_extra`` MUST match the workspace's: the '+' psi regions are that many cells thicker
    than the slab (staggered fields; see build_pml_field_regions), so psi is non-zero one cell
    further in on every '+' face. Under-cover it and the restored psi loses that cell and the
    reconstruction stops being exact.
    """
    _AX = {'x': 0, 'y': 1, 'z': 2}

    def __init__(self, n_slots, state_kinds, field_shape, pml_width, pml_faces, dtype,
                 backend='ram', directory=None, plus_extra=1, axis_index=None,
                 reattach=False, decomposition=None, time_frames=1, time_modulo=2):
        self.dtype = np.dtype(dtype)
        self.n_slots = int(n_slots)
        self.state_kinds = list(state_kinds)
        self.field_shape = tuple(int(s) for s in field_shape)   # GLOBAL; goes in the manifest
        self.backend = backend
        # MPI (2026-08-14). `field_shape` is the GLOBAL padded shape, but `f.data` under MPI is
        # this rank's slab, so every segment below is sized from the LOCAL shape and each rank
        # stores only what it owns. Nothing has to cross ranks: capture and restore are purely
        # local, and the replay re-marches with devito's own halo exchange. `decomposition=None`
        # (the single-rank case, and every caller before this change) makes local == global and
        # the layout byte-for-byte what it was.
        if decomposition is None:
            self.local_offsets = (0,) * len(self.field_shape)
            self.local_shape = self.field_shape
        else:
            off, loc = decomposition
            self.local_offsets = tuple(int(o) for o in off)
            self.local_shape = tuple(int(s) for s in loc)
            if len(self.local_shape) != len(self.field_shape):
                raise ValueError(
                    f"decomposition rank {len(self.local_shape)} does not match field_shape "
                    f"rank {len(self.field_shape)}")
        # retained verbatim so a manifest (CheckpointParams.save) can rebuild this store
        # in ANOTHER process and reattach the disk memmap (reattach=True -> open 'r+',
        # never wipe).  The segment layout below is a pure function of these args.
        # TIME BUFFERING (2026-08-15). A complete state is not always ONE frame per field:
        # maxwell/elastic are first-order systems buffered `data[t % 2]`, so one frame IS the
        # state; acoustic/telegrapher are second-order, buffered `data[t % 3]`, and need BOTH
        # t and t-1. The store used to hardcode `level % 2`, which is precisely why those two
        # engines could not use it and each grew its own checkpoint storage instead (and with it
        # its own copy of the MPI local/global defect). Defaults reproduce the old layout
        # byte-for-byte, so the first-order engines are bit-identical across this change.
        self.time_frames = int(time_frames)
        self.time_modulo = int(time_modulo)
        self.pml_width = int(pml_width)
        self.pml_faces = list(pml_faces)
        self.plus_extra = int(plus_extra)
        # ('psi', label) -> which array axis to slab. Default is the 3D x/y/z map; a collapsed
        # lower-D grid (elastic 1D/2D) passes {physical_label: collapsed_position}, because the
        # field arrays here are the COLLAPSED shape, not the full 3D one.
        self._AX = dict(axis_index) if axis_index is not None else {'x': 0, 'y': 1, 'z': 2}
        pw = int(pml_width)
        pwp = pw + int(plus_extra)
        full_slice = (slice(None),) * len(self.local_shape)
        self.segments = []            # per field: list of (slice_tuple, seg_shape, offset, size)
        off = 0
        for kind in self.state_kinds:
            segs = []
            if isinstance(kind, tuple) and kind[0] == 'raw':
                # cpml_type2 SLAB psi: the field's array IS the PML slab, so it is packed
                # verbatim at its own shape (single segment, no extraction slice). MPI
                # (2026-08-19, debt (1) of changelog (v)): the kind is built from
                # ``f.data.shape`` at capture time, which under MPI is this rank's LOCAL
                # view of the slab (transverse dims decomposed, slab axis allocated in
                # full on every rank; non-owner ranks hold zeros they wrote themselves).
                # Per-rank pack/restore of that view is therefore faithful by
                # construction -- psi is written and read pointwise on the owning rank,
                # never through a halo -- and each rank already has its own buffer/file.
                # Cross-process DISK reattach stays single-rank (guarded above): the
                # manifest records rank 0's local shapes only. Gated end-to-end by
                # test_mpi_receiver_gather[maxwell_checkpoint] at 1/2/3 ranks.
                shape = tuple(int(s) for s in kind[1])
                sz = int(np.prod(shape))
                segs.append(((slice(None),) * len(shape), shape, off, sz)); off += sz
            elif kind == 'full':
                # One block per time frame. `time_frames` is 1 for the first-order engines
                # (maxwell/elastic), so their layout -- and every byte offset in it -- is
                # unchanged; it is 2 for the second-order ones, whose complete state is the
                # pair (t, t-1).
                for _frame in range(self.time_frames):
                    sz = int(np.prod(self.local_shape))
                    segs.append((full_slice, self.local_shape, off, sz)); off += sz
            else:
                ax = self._AX[kind[1]]
                # WHERE the slabs are is a GLOBAL fact (they hug the model's outer faces);
                # WHICH PART OF THEM THIS RANK HOLDS is local. Intersect, then express in local
                # indices. A rank that owns none of a face simply stores no segment for it --
                # correct, and it is also why record_len legitimately differs between ranks.
                n_glb, n_loc, o = (self.field_shape[ax], self.local_shape[ax],
                                   self.local_offsets[ax])
                for side in ('-', '+'):
                    face = f"{kind[1]}{side}"
                    if face not in pml_faces or pw <= 0:
                        continue
                    # '+' slabs are one cell thicker: staggered psi live half a cell further in
                    # (build_pml_field_regions / plus_extra). Under-cover it and the restored
                    # psi loses that cell and the reconstruction stops being exact.
                    g0, g1 = (0, pw) if side == '-' else (n_glb - pwp, n_glb)
                    l0, l1 = max(0, g0 - o), min(n_loc, g1 - o)
                    if l1 <= l0:
                        continue                      # this rank owns none of this face
                    slc = list(full_slice)
                    slc[ax] = slice(l0, l1)
                    slc = tuple(slc)
                    seg_shape = tuple((l1 - l0) if i == ax else s
                                      for i, s in enumerate(self.local_shape))
                    sz = int(np.prod(seg_shape))
                    segs.append((slc, seg_shape, off, sz)); off += sz
            self.segments.append(segs)
        self.record_len = off
        self._tmpdir = None
        if backend == 'disk':
            d = directory
            if d is None:
                import tempfile
                self._tmpdir = tempfile.mkdtemp(prefix='ckpt_store_')
                d = self._tmpdir
            os.makedirs(d, exist_ok=True)
            # PER-RANK FILE under MPI. Every rank holds a different slab, so one shared
            # 'ckpt_store.npy' would have each rank truncate and overwrite the others'. The
            # single-rank name is unchanged, so existing stores on disk still reattach.
            self.path = os.path.join(
                d, 'ckpt_store.npy' if GLOBAL_SIZE == 1
                else f'ckpt_store_rank{GLOBAL_RANK}of{GLOBAL_SIZE}.npy')
            if reattach:
                if GLOBAL_SIZE > 1:
                    raise ValueError(
                        "cross-process reattach of a DISK checkpoint store is single-rank only "
                        "today: each rank's store holds a different slab, so reattaching would "
                        "need the manifest to pin the rank count AND the decomposition, and a "
                        "mismatch would restore the wrong region silently. Capture and replay "
                        "in the same MPI run (backend='ram' or backend='disk' without a "
                        "process boundary).")
                self.buf = np.lib.format.open_memmap(self.path, mode='r+')
                if (tuple(self.buf.shape) != (self.n_slots, self.record_len)
                        or self.buf.dtype != self.dtype):
                    raise ValueError(
                        f"reattach mismatch: {self.path} holds {self.buf.dtype}"
                        f"{tuple(self.buf.shape)}, manifest expects {self.dtype}"
                        f"({self.n_slots}, {self.record_len}) -- wrong store or stale manifest.")
            else:
                self.buf = np.lib.format.open_memmap(self.path, mode='w+', dtype=self.dtype,
                                                     shape=(self.n_slots, self.record_len))
        elif backend == 'ram':
            if reattach:
                raise ValueError("reattach requires backend='disk' (a 'ram' store dies "
                                 "with its process).")
            self.path = None
            self.buf = np.empty((self.n_slots, self.record_len), dtype=self.dtype)
        else:
            raise ValueError(f"checkpoint_backend must be 'ram' or 'disk'. Got {backend!r}")
        self.levels = np.full(self.n_slots, -1, dtype=np.int64)
        self._free = list(range(self.n_slots))     # LIFO free-slot pool

    def alloc(self):
        if not self._free:
            raise RuntimeError("PackedCheckpointStore exhausted its slots (increase n_slots).")
        return self._free.pop()

    def free(self, slot):
        self._free.append(slot)

    def _field_arr(self, f, level, frame=0):
        """The buffer slab holding this field at `level - frame`.

        `time_modulo` is the engine's own time buffering: 2 for a first-order system
        (`data[t % 2]`), 3 for a second-order one (`data[t % 3]`), and getting it wrong restores
        a state from the wrong slot -- which does not raise, it produces a plausible wrong
        wavefield.
        """
        if not isinstance(f, TimeFunction):
            return f.data
        # EACH FIELD'S OWN BUFFERING, not the store's (O22, 2026-09-03): a store built for a
        # second-order main field carries time_modulo=3, but a first-order CPML memory
        # TimeFunction is a 2-slot ring, and devito's data indexing is itself modulo -- so
        # `data[(level-frame) % 3]` on a 2-slot field silently ALIASES to the wrong slot and
        # never touches the other one. Measured on acoustic: the newest memory frame was left
        # at zero after every restore, so each segment's re-march started with half the
        # absorbing-layer history missing (6e-11 at the first step growing to 1.5e-2).
        return f.data[(int(level) - int(frame)) % int(f.time_size)]

    def _frames_for(self, kind, f):
        if kind != 'full' or not isinstance(f, TimeFunction):
            return 1
        return min(int(self.time_frames), int(f.time_size))

    def write(self, slot, level, state_fields):
        rec = self.buf[slot]
        for f, segs, kind in zip(state_fields, self.segments, self.state_kinds):
            n = self._frames_for(kind, f)
            per = len(segs) // n if n > 1 else len(segs)
            for k in range(n):
                arr = np.asarray(self._field_arr(f, level, k))
                for slc, seg_shape, offv, sz in segs[k * per:(k + 1) * per]:
                    rec[offv:offv + sz] = arr[slc].ravel()
        self.levels[slot] = int(level)

    def read_into(self, slot, state_fields):
        rec = self.buf[slot]
        level = int(self.levels[slot])
        for f, segs, kind in zip(state_fields, self.segments, self.state_kinds):
            n = self._frames_for(kind, f)
            if n > 1:
                # Second-order state: restore every frame it takes, newest first.
                per = len(segs) // n
                for k in range(n):
                    slc, seg_shape, offv, sz = segs[k * per]
                    np.asarray(self._field_arr(f, level, k))[...] = np.asarray(
                        rec[offv:offv + sz], dtype=self.dtype).reshape(seg_shape)
                continue
            if kind == 'full' or (isinstance(kind, tuple) and kind[0] == 'raw'):
                # 'raw' (cpml_type2 slab psi): the single segment IS the whole array.
                slc, seg_shape, offv, sz = segs[0]
                dst = np.asarray(rec[offv:offv + sz], dtype=self.dtype).reshape(seg_shape)
            else:
                # psi: rebuild the field in host memory (0 outside the PML), fill the slab(s),
                # then ONE whole-field assignment -- which is also what re-zeroes the interior.
                dst = np.zeros(self.local_shape, dtype=self.dtype)
                for slc, seg_shape, offv, sz in segs:
                    dst[slc] = np.asarray(rec[offv:offv + sz], dtype=self.dtype).reshape(seg_shape)
            # WRITE THROUGH THE LOCAL VIEW, not through `f.data[...] = dst`. devito's `.data`
            # assignment uses GLOBAL indices (each rank slices the array it is handed), so a
            # rank-local `dst` would land in the wrong place -- while `np.asarray(f.data)` is a
            # writable view of exactly this rank's block (verified: same memory, writeable).
            # The read side (`write`, via _field_arr) has always been local; that asymmetry is
            # what made the store look correct until it met a second rank.
            np.asarray(self._field_arr(f, level))[...] = dst
        return level

    def close(self):
        if self.backend == 'disk':
            try:
                self.buf.flush()
            except Exception as exc:
                # Never raise from close(), but a failed flush means data was lost (a full disk,
                # typically) -- silence here used to turn that into a mysteriously short file.
                warnings.warn(f"Failed to flush the wavefield buffer before closing: {exc!r}")
            del self.buf
            if self._tmpdir is not None:
                import shutil
                shutil.rmtree(self._tmpdir, ignore_errors=True)


def checkpoint_levels(nt, n_checkpoints=None):
    """The level set BOTH phases must agree on.

    Shared so that a capture and a replay cannot disagree about where the checkpoints are --
    which would not raise, it would restore from the wrong state and hand back a plausible wrong
    wavefield. Default sqrt(nt), matching what maxwell has always used.
    """
    c = int(n_checkpoints) if n_checkpoints else max(1, int(np.ceil(np.sqrt(max(1, int(nt))))))
    return sorted(set(int(round(i * int(nt) / c)) for i in range(c)))


def capture_checkpoint_levels(op, state_fields, store, levels, nt, dt, cp=None):
    """TWO-PHASE CAPTURE: march the forward once, writing the complete state at each level.

    Extracted from the maxwell propagator (2026-08-15) so the other three engines can be levelled
    onto the same two-phase shape instead of each growing its own. The loop is engine-agnostic:
    everything specific -- the equations, the sources, the receiver terms, which fields are state
    -- is already baked into `op` and `state_fields` by the caller.

    Attaches the store to `cp` under the SAME private names maxwell established
    (``_store`` / ``_levels`` / ``_slot_of``), because that trio IS the contract between
    ``fwd(checkpoint_extractions=[cp])`` and the reconstruction verb.
    """
    for f in state_fields:
        f.data[:] = 0.0
    current, slot_of = 0, {}
    for L in levels:
        if L > current:
            op.apply(time_m=current, time_M=L - 1, dt=dt)
            current = L
        slot = store.alloc()
        store.write(slot, L, state_fields)
        slot_of[L] = slot
    if current < nt - 1:
        op.apply(time_m=current, time_M=nt - 1, dt=dt)
    if cp is not None:
        cp._store, cp._levels, cp._slot_of = store, list(levels), dict(slot_of)
    return slot_of


def replay_checkpoint_segments(op, state_fields, cp, times, nt, dt, emit, cover_all=False):
    """TWO-PHASE REPLAY: restore the greatest captured level <= t, re-march to t, emit.

    ``cover_all`` walks EVERY consecutive segment instead of only the ones the requested times
    fall in. That is what a receiver channel needs: a Receiver writes at its absolute time index,
    so unless the whole axis is marched the trace has holes -- and holes of zeros look like a
    quiet medium, not like missing data. Frames-only callers leave it False and skip the
    segments nobody asked about.
    """
    levels = list(cp._levels)
    times = sorted(set(int(t) for t in (times or [])))
    frames = {}
    if cover_all:
        bounds = levels + [nt]
        for L, L_next in zip(bounds[:-1], bounds[1:]):
            cp._store.read_into(cp._slot_of[L], state_fields)
            current = L
            for t in [t for t in times if L <= t < L_next] + [L_next]:
                if t > current:
                    op.apply(time_m=current, time_M=t - 1, dt=dt)
                    current = t
                if t in times:
                    frames[t] = emit(t)
        return frames
    seg_of = {t: max(l for l in levels if l <= t) for t in times}
    for L in sorted(set(seg_of.values())):
        cp._store.read_into(cp._slot_of[L], state_fields)
        current = L
        for t in [t for t in times if seg_of[t] == L]:
            if t > current:
                op.apply(time_m=current, time_M=t - 1, dt=dt)
                current = t
            frames[t] = emit(t)
    return frames


# =============================================================================
# The absorbing layer's own material: what sizes the CPML damping (CPML_LAYER_VELOCITY,
# user ruling 2026-10-19).
# =============================================================================

def absorbing_layer_mask(shape, width, faces, axis_labels='xyz'):
    """Boolean mask of the ABSORBING LAYER on the padded grid: every cell within ``width``
    cells of any face listed in ``faces``, corners included (the union of one slab per face).

    ``shape`` is the padded array's shape and ``axis_labels`` names its axes in order ('xyz'
    for a full 3-D array; the active labels, e.g. ('x', 'z'), for an array that kept only the
    active axes). ``faces`` holds labels such as 'x-' (low-index face of axis x) or 'z+'.
    A face whose axis is not in ``axis_labels`` is an error: the caller handed the wrong
    array or the wrong labels, and a silent skip would size the damping from the wrong cells.
    """
    shape = tuple(int(s) for s in shape)
    labels = tuple(axis_labels)
    if len(labels) != len(shape):
        raise ValueError(f"axis_labels {labels} do not match an array of shape {shape}.")
    mask = np.zeros(shape, dtype=bool)
    w = int(width)
    if w <= 0:
        return mask
    for face in faces:
        lab, side = face[0], face[1:]
        if lab not in labels or side not in ('-', '+'):
            raise ValueError(f"absorbing face {face!r} does not name an axis of {labels} "
                             f"followed by '-' or '+'.")
        ax = labels.index(lab)
        sl = [slice(None)] * len(shape)
        sl[ax] = slice(0, w) if side == '-' else slice(max(shape[ax] - w, 0), shape[ax])
        mask[tuple(sl)] = True
    return mask


def _layer_reduce(reduce, arr, width, faces, axis_labels):
    a = np.asarray(arr)
    if a.ndim == 0:                     # a property declared homogeneous: one number everywhere
        return float(a)
    if int(width) <= 0 or not list(faces):
        return float(reduce(a))         # no layer: nothing to size; the old whole-model value
    return float(reduce(a[absorbing_layer_mask(a.shape, width, faces, axis_labels)]))


def layer_max(arr, width, faces, axis_labels='xyz'):
    """Largest value of ``arr`` over the ABSORBING LAYER (see :func:`absorbing_layer_mask`):
    the wave speed that sizes the CPML damping.

    Why the layer and not the whole model. The CPML damping rate
    ``d0 = (power + 1) * c * ln(1/R_0) / (2 L)`` acts only inside the layer, so the speed ``c``
    it is matched to must be the speed of the waves CROSSING THE LAYER -- the speed of the
    layer's own material. ``pad_pml`` fills the layer by copying the model's outermost ring
    outward (``np.pad(mode='edge')``), so that material is the outer ring of the model. If the
    whole model's fastest cell were used instead, a fast target deep inside the model, far from
    any boundary, would change the damping of every layer cell. A run WITH the target and a run
    WITHOUT it would then have two different absorbers, their boundary reflections would differ,
    and the difference "target minus background" would carry a boundary-reflection residue that
    is not scattering at all (measured ~1e-4 of a reflection in the TUT_ELASTIC_ISO tutorial).
    With the layer's own maximum, an interior target leaves the layer -- and every damping
    coefficient -- bit for bit unchanged, so the scattered field is the ONLY difference between
    the two runs. A target that touches the outer ring is copied into the layer; then the layer
    material really changes, and the damping rightly changes with it.

    One number for all faces and axes (the largest over the union of the face slabs): a face in
    slower material then gets somewhat more damping than it needs, which is harmless, whereas
    two different damping strengths meeting in a corner would make a step in the profile, and
    a step reflects.

    The time-step limit (CFL condition) is NOT sized from this: it must hold for the fastest
    cell anywhere in the model, and keeps using the whole model's maximum.

    Computed on the GLOBAL numpy material array, before anything is assigned to a Devito
    ``Function`` (whose ``.data`` holds only one MPI rank's block): every rank then gets the
    same number without communicating. The array is reduced as given (no dtype cast), so the
    caller keeps whatever cast it applied before; with ``width == 0`` or no faces the result is
    the whole array's maximum, as before.
    """
    return _layer_reduce(np.max, arr, width, faces, axis_labels)


def layer_min(arr, width, faces, axis_labels='xyz'):
    """Smallest value of ``arr`` over the ABSORBING LAYER -- the twin of :func:`layer_max` for
    Maxwell, where the fastest wave speed is ``c = 1/sqrt(min(mu*eps))``: the layer's smallest
    ``mu*eps`` gives the layer's fastest speed. Same layer, same reasons, same rules
    (see :func:`layer_max`)."""
    return _layer_reduce(np.min, arr, width, faces, axis_labels)


#: The library's ONE rule for "how exactly is a station where it says it is" (GRID_ORIGIN_ABSOLUTE r2;
#: user ruling R2 = A and the station-tolerance policy, 2026-10-21). A coordinate x stored in a number
#: format with machine precision eps carries a round-off of about eps * |x|; SNAP_ULPS = 8 such units is
#: the margin. Per PURPOSE, the tolerance has a FLOOR (used near 0) and a CAP (beyond it the number format
#: cannot say where the station is, and the station is refused by name), both in cells:
SNAP_ULPS = 8.0
#: purpose -> (floor, cap) in cells.
#: 'on_node'        : is a station EXACTLY ON a node / half-node (the Jacobian builders' stations, time and
#:                    frequency). Ruling R2 = A.
#: 'inside_outside' : is a station inside or outside a region -- the model span and absorbing layer
#:                    (refuse_stations_outside_the_model, since r3), the acoustic_vd free-surface / rigid-wall
#:                    face check (since r4), Kirchhoff's travel-time grid; within the tolerance of a face
#:                    it is put ON the face. User ruling on the cap, 2026-10-21.
STATION_TOLERANCE = {'on_node': (1e-9, 1e-6), 'inside_outside': (1e-6, 1e-2)}
#: the on_node values under their r2 names
SNAP_FLOOR_CELLS, SNAP_LIMIT_CELLS = STATION_TOLERANCE['on_node']


def coordinate_dtype_of(values):
    """The number format a user's coordinates ARRIVED in, before the library converts them to float64.

    A numpy array or list gives its numpy dtype; a torch tensor gives its torch dtype, mapped to numpy
    (torch.float32 -> float32). Anything that is not a floating-point format (integers, Python ints) is
    exact and counts as float64. This is what ``station_tolerance_cells`` uses for eps."""
    dt = getattr(values, 'dtype', None)
    if dt is not None and not isinstance(dt, np.dtype):          # e.g. a torch dtype
        name = str(dt).replace('torch.', '')
        dt = np.dtype(name) if name in ('float16', 'float32', 'float64') else None
    if dt is None:
        try:
            dt = np.asarray(values).dtype
        except Exception:
            dt = np.dtype(np.float64)
    dt = np.dtype(dt)
    return dt if np.issubdtype(dt, np.floating) else np.dtype(np.float64)


def station_tolerance_cells(locations, model_origin, spacing, dtype_in=np.float64, purpose='on_node',
                            what='stations'):
    """How close (in cells, per station and per axis) a station must be to a node, half-node or face to
    COUNT as exactly there -- and a refusal by name when the coordinates cannot say it at all.

    Physics. A coordinate is stored with a fixed number of significant digits: about 16 in float64
    (eps = 2.2e-16), about 7 in float32 (eps = 1.2e-7). So x is known only to ~eps * |x| metres, and
    the larger the coordinate (map / UTM metres: 5e5 .. 5e6 m), the less exactly a station can be put
    on a node. The rule, per axis:

        tol = max(floor, 8 * eps(dtype_in) * max(|x|, |origin|) / h)        (cells)

    with ``floor`` and a ``cap`` set by the purpose (STATION_TOLERANCE). If the round-off term exceeds
    the cap, the number format cannot place the station to the precision the purpose needs, and the
    station is refused by name: convert the coordinates to float64, or shift the survey to a local
    origin (subtract one round number from every coordinate and from the grid origin).

    Parameters
    ----------
    locations : (n, 3) array-like, m          absolute station coordinates
    model_origin : 3 floats, m                origin of the grid the caller built (before padding)
    spacing : 3 floats, m                     grid spacing h per axis
    dtype_in : numpy dtype                    the format the coordinates ARRIVED in (coordinate_dtype_of)
    purpose : 'on_node' | 'inside_outside'    which floor and cap apply (STATION_TOLERANCE)
    what : str                                name of the stations, for the message

    Returns
    -------
    (n, 3) float64 ndarray : the tolerance in cells.
    """
    if purpose not in STATION_TOLERANCE:
        raise ValueError(f"purpose must be one of {sorted(STATION_TOLERANCE)}, got {purpose!r}.")
    floor, cap = STATION_TOLERANCE[purpose]
    dt = np.dtype(dtype_in) if np.issubdtype(np.dtype(dtype_in), np.floating) else np.dtype(np.float64)
    x = np.asarray(locations, dtype=np.float64).reshape(-1, 3)
    o = np.asarray([float(v) for v in model_origin], dtype=np.float64)
    h = np.asarray([float(v) for v in spacing], dtype=np.float64)
    eps = float(np.finfo(dt).eps)
    roundoff = SNAP_ULPS * eps * np.maximum(np.abs(x), np.abs(o)[None, :]) / h[None, :]
    if np.any(roundoff > cap):
        i, k = (int(v) for v in np.argwhere(roundoff > cap)[0])
        raise ValueError(
            f"{what}: station {i} at {x[i, k]:.17g} m on axis {'xyz'[k]} (grid origin {o[k]:.17g} m, "
            f"spacing {h[k]:.6g} m): {dt.name} cannot resolve the position at this origin and grid "
            f"spacing -- a {dt.name} number this large carries a round-off of {roundoff[i, k]:.2e} of a cell, "
            f"more than the {cap:.0e} of a cell the '{purpose}' check accepts. Convert the coordinates to "
            f"float64, or shift the survey to a local origin: subtract the same round number from every "
            f"station coordinate and from the grid origin.")
    return np.maximum(floor, roundoff)


def model_frame_positions(locations, model_origin, spacing, what='stations', *, dtype_in=np.float64,
                          purpose='on_node'):
    """Station positions measured from the model's first node, in metres, with nodes and
    half-nodes made EXACT.

    Physics. A station is given in absolute coordinates, ``x = origin + i * spacing`` for a
    station on node i. Its position inside the model is ``x - origin`` = ``i * spacing`` -- but
    only on paper. A computer stores x with about 16 significant digits, so a coordinate in map
    (UTM) metres, x ~ 5 100 000 m, is known only to ~1e-9 m; with 4 cm cells that is ~1e-8 of a
    cell. The library then asks "is this station ON a node?" (or on a half-node, where staggered
    fields such as particle velocity live, and where a free surface or the model's edge lies), and a
    check that demands 1e-9 of a cell refuses a station the user placed exactly. Worse, a station
    that passes is placed a tiny distance off the node, and the engine gives it a tiny weight on the
    neighbouring node.

    The rule (user ruling A, 2026-10-21). On each axis, with ``f = (x - origin) / h`` the position
    in cells, ``g`` the nearest node or half-node (a multiple of 1/2) and ``tol`` from
    ``station_tolerance_cells`` (default purpose 'on_node': max(1e-9, 8 eps |x| / h), float64):

        if |f - g| <= tol:   the station IS at g:  position = g * h exactly
        else:                position = x - origin               (an off-node station)

    So the tolerance grows with the size of the coordinates -- it is the round-off that size carries,
    eight times over -- and near 0 it is the old 1e-9 of a cell. Because the snapped position is
    ``g * h`` whatever the origin, a survey moved by any origin gives the engines the same numbers:
    the same traces, Jacobians and gradients, to the last bit. Beyond the purpose's cap the station
    is refused by name (``station_tolerance_cells``). With purpose 'inside_outside' the faces of a
    region lie on nodes or half-nodes too, so the same snap puts a station within tolerance of a face
    ON the face.

    Which purpose where (architect ruling F32 = B, 2026-10-21): 'on_node' for the checks that need a
    station EXACTLY on a node or half-node (the Jacobian builders' stations); 'inside_outside' for "is it
    inside the model?" (the absorbing-layer and model-span refusal, the acoustic_vd free-surface /
    rigid-wall face check, Kirchhoff's face stations).
    A forward run's placement refuses nothing (``_placement_positions``, called by ``to_placement_frame``).

    Parameters
    ----------
    locations : (n, 3) array-like, m
        Absolute station coordinates.
    model_origin : 3 floats, m
        The origin of the grid the caller built (before any padding).
    spacing : 3 floats, m
        Grid spacing (dx, dy, dz).
    what : str
        Name of the stations, for the message.
    dtype_in : numpy dtype, keyword only
        The number format the coordinates ARRIVED in (``AcquisitionPhysicalSpace.coordinate_dtype``);
        default float64.
    purpose : 'on_node' (default) or 'inside_outside', keyword only

    Returns
    -------
    (n, 3) float64 ndarray
        Positions measured from the model's first node, in metres.
    """
    x = np.asarray(locations, dtype=np.float64).reshape(-1, 3)
    o = np.asarray([float(v) for v in model_origin], dtype=np.float64)
    h = np.asarray([float(v) for v in spacing], dtype=np.float64)
    rel = x - o
    if x.size == 0:
        return rel
    tol = station_tolerance_cells(x, o, h, dtype_in=dtype_in, purpose=purpose, what=what)
    f = rel / h[None, :]
    g = np.round(2.0 * f) / 2.0                          # the nearest node or half-node, in cells
    snap = np.abs(f - g) <= tol
    return np.where(snap, g * h[None, :], rel)


def inside_outside_cells(locations, model_origin, spacing, dtype_in=np.float64, what='stations'):
    """Station positions in CELLS from the model's first node, for "is this station inside?" questions.

    f = (x - origin) / h per axis; within the 'inside_outside' tolerance (station_tolerance_cells:
    floor 1e-6 cell, cap 0.01 cell, eps of the format the coordinates arrived in) of a node or
    half-node, f is put exactly ON it. The faces a station is compared with -- the model's edge cells,
    a free surface, a rigid wall -- lie on half-nodes, so a station placed at a face is exactly at
    -1/2 or n - 1/2 and the comparison with the face is exact. The decision is made in cells, not
    metres, because in metres the snapped value (25.5 * 0.1) and a bound written as 25 * 0.1 + 0.05
    are two different roundings of the same 2.55 m. Beyond the cap the station is refused by name.

    Used by the absorbing-layer / model-span refusal (``refuse_stations_outside_the_model``) and by
    the acoustic_vd free-surface / rigid-wall check (architect ruling F32 = B, review r3 R1-r3)."""
    x = np.asarray(locations, dtype=np.float64).reshape(-1, 3)
    o = np.asarray([float(v) for v in model_origin], dtype=np.float64)
    h = np.asarray([float(v) for v in spacing], dtype=np.float64)
    if x.size == 0:
        return x.copy()
    tol = station_tolerance_cells(x, o, h, dtype_in=dtype_in, purpose='inside_outside', what=what)
    f = (x - o[None, :]) / h[None, :]
    g = np.round(2.0 * f) / 2.0
    return np.where(np.abs(f - g) <= tol, g, f)


def _coordinate_dtype(acq):
    """The number format ``acq``'s coordinates arrived in (float64 when the container does not say)."""
    return np.dtype(getattr(acq, 'coordinate_dtype', np.float64) or np.float64)


def _placement_positions(locations, model_origin, spacing):
    """Positions measured from the model's first node for PLACING stations in a forward run.

    A forward run accepts a station anywhere inside the model -- on a node or between nodes (its
    value is then interpolated from the neighbouring nodes) -- so nothing here can refuse a
    station (architect ruling F32 = B, 2026-10-21). The only job is to remove the round-off of
    the subtraction ``x - origin`` itself: that number is now a float64, so the snap uses the
    float64 round-off of coordinates this large (max(1e-9, 8 eps64 max(|x|, |origin|) / h) cells)
    and puts a station that close to a node or half-node exactly on it. That is what makes an
    on-node survey give bitwise the same traces at any origin. The format the coordinates
    arrived in (e.g. float32) does not matter here: a float32 coordinate is a float64 number
    after conversion, and the forward run simply places it where that number says."""
    x = np.asarray(locations, dtype=np.float64).reshape(-1, 3)
    o = np.asarray([float(v) for v in model_origin], dtype=np.float64)
    h = np.asarray([float(v) for v in spacing], dtype=np.float64)
    rel = x - o
    if x.size == 0:
        return rel
    eps = float(np.finfo(np.float64).eps)
    tol = np.maximum(STATION_TOLERANCE['on_node'][0],
                     SNAP_ULPS * eps * np.maximum(np.abs(x), np.abs(o)[None, :]) / h[None, :])
    f = rel / h[None, :]
    g = np.round(2.0 * f) / 2.0
    return np.where(np.abs(f - g) <= tol, g * h[None, :], rel)


def to_placement_frame(acq, model_origin, pads, spacing):
    """A copy of the sources or receivers ``acq`` with their positions moved into the frame the
    engine places stations in (the "placement frame").

    Physics. Station coordinates are ABSOLUTE positions in metres, in the same frame as the
    model grid you built: node (i, j, k) of your model sits at ``origin + index * spacing``
    (user ruling 2026-10-20, spec GRID_ORIGIN_ABSOLUTE). The engine, however, works on a grid
    that has been grown outward (absorbing layer, metal walls, image cells), and its numerical
    grid puts the first node of that GROWN grid at 0 m. A station is therefore placed at

        frame = (physical - model_origin) + (cells added in front of the model) * spacing

    on each axis: first the model origin is taken off (now the position is measured from the
    model's first node), then every layer grown on a '-' face pushes the model, and the station
    with it, that many cells away from the new first node.

    Why two separate steps, in this order (spec section 2). Step 1 is ``_placement_positions``:
    a station on a node or a half-node (within the float64 round-off of the subtraction) is put
    EXACTLY there, at ``g * spacing``, whatever the origin -- so an on-node survey moved by any
    origin, even map (UTM) coordinates, gives bitwise the same traces as at origin 0; any other
    station is placed at ``physical - model_origin``, one rounding (with a decimal origin such as
    -37.3 m that moves its interpolation weights by about one unit in the last place: traces agree
    to ~1e-13 relative, not bitwise). With ``origin = (0, 0, 0)`` the subtraction changes no bit,
    and a station written as ``i * spacing`` (or ``(i + 1/2) * spacing``) is snapped to that same
    number. The pad shifts are applied by ``Acquisition.pad_pml`` exactly as before this change --
    one ``+= cells * spacing`` per grown layer -- so they keep their bits.

    Parameters
    ----------
    acq : AcquisitionPhysicalSpace or None
        The caller's stations; never modified (a deep copy is returned). None returns None.
    model_origin : 3 floats, m
        The origin of the grid the caller built (BEFORE any padding).
    pads : sequence of objects with ``width`` (cells) and ``faces``
        The layers the engine grew, in the order it grew them (``PMLParams``, metal-wall pads,
        image-cell pads). Each is applied with ``acq.pad_pml(pad, spacing)``.
    spacing : 3 floats, m
        Grid spacing (dx, dy, dz).

    Returns
    -------
    AcquisitionPhysicalSpace
        The copy, with ``locations`` in the placement frame (node 0 of the grown grid at 0 m).
    """
    import copy as _copy
    if acq is None:
        return None
    a = _copy.deepcopy(acq)
    # Step 1: absolute -> measured from the model's first node; the float64 round-off of the
    # subtraction is snapped away at nodes and half-nodes (_placement_positions: the same numbers
    # whatever the origin). A forward run refuses no station here (ruling F32 = B).
    a.locations = _placement_positions(a.locations, model_origin, spacing)
    # Step 2: the grown layers, one shift per layer, the arithmetic of Acquisition.pad_pml.
    for pad in pads:
        if int(pad.width) > 0 and len(pad.faces) > 0:
            a.pad_pml(pad, spacing=spacing)
    return a


def refuse_stations_outside_the_model(acq, model_origin, model_shape, spacing, layer_faces,
                                      what='sparse entry'):
    """Refuse a source or receiver that lies in the absorbing layer (or in the metal-wall cells)
    instead of inside the physical model (user ruling B1, 2026-10-21, GRID_ORIGIN_ABSOLUTE).

    Physics. The engine grows the grid outward: an absorbing layer (CPML or a damping sponge) on
    the faces that should let waves leave, and, in the Maxwell engine, metal-wall (PEC) cells.
    None of these cells is part of the medium you described. A receiver there records a field
    that is being damped on purpose, and a source there radiates through the damping, so neither
    measures or excites the model -- and until this check the engines accepted them silently.
    A station must therefore lie inside the physical model, which is the model's CELLS: each node
    owns half a cell on either side (the same convention as a free surface or a rigid wall, which
    sit half a cell past the last node, and as the staggered samples of the edge cell -- a velocity
    or magnetic-field sample of the model's last cell lies exactly h/2 past the last node). On each
    axis, in absolute coordinates (user ruling ORIGIN-B1b = A, 2026-10-21):

        origin - h/2 <= x <= origin + (n - 1) * h + h/2      (n = number of model nodes, h = spacing)

    A station up to half a cell past the edge node is accepted; anything deeper into the layer is
    refused. The rule is the same for your stations and for the points the library builds itself
    (Jacobian and gradient builders). Only faces that carry a grown
    layer are checked here (``layer_faces``); on a face without one the grid edge IS the model edge
    and ``devito_utils.refuse_stations_outside_the_grid`` keeps checking it, with its own message.
    Free-surface and rigid-wall faces (acoustic_vd image cells) are not listed by the engine: their
    own rule (a station may sit up to the surface, half a cell past the last node) is unchanged.
    The test is made on the position measured from the model's first node, as given by
    ``model_frame_positions`` with purpose 'inside_outside' (station-tolerance policy, architect
    ruling 2026-10-21): a station within max(1e-6, 8 eps |x| / h) of a cell of the face -- eps of the
    format the coordinates arrived in -- is put ON the face and accepted; beyond 0.01 of a cell of
    round-off the coordinates cannot say inside or outside and the station is refused by name.
    This check runs only on faces that carry a grown layer. On a model with no absorbing layer or
    metal wall on any face, nothing here refuses a station, whatever the number format of its
    coordinates: a float32 survey at a far origin is then placed where its float32 numbers say
    (a forward run needs no exact node). Coordinates that cannot be resolved are refused only by the
    Jacobian builders' exact-node checks ('on_node'), and by the face checks -- this one on a layered
    face, the acoustic_vd free-surface / rigid-wall check -- once their round-off exceeds the
    'inside_outside' cap of 0.01 cell.
    Invariant (single-node) axes are not checked: their coordinate is projected away.

    Parameters
    ----------
    acq : AcquisitionPhysicalSpace or None
        The caller's stations, in ABSOLUTE coordinates (before ``to_placement_frame``).
    model_origin, model_shape, spacing : 3-tuples
        The grid the caller built (before padding): origin in m, number of nodes, spacing in m.
    layer_faces : iterable of str
        The faces ('x-' ... 'z+') on which the engine grew an absorbing layer or metal-wall cells.
    what : str
        Name of the channel, for the message.
    """
    if acq is None:
        return
    faces = set(layer_faces)
    if not faces:
        return
    locs = np.asarray(acq.locations, dtype=np.float64).reshape(-1, 3)
    # The test runs in CELLS from the model's first node, with the 'inside_outside' tolerance
    # (inside_outside_cells); the message quotes the absolute numbers.
    f = inside_outside_cells(locs, model_origin, spacing, dtype_in=_coordinate_dtype(acq), what=what)
    for k, (n, h, o) in enumerate(zip(model_shape, spacing, model_origin)):
        if int(n) <= 1:
            continue
        lab = 'xyz'[k]
        lo, hi = float(o) - 0.5 * float(h), float(o) + (int(n) - 1) * float(h) + 0.5 * float(h)
        # within the inside_outside tolerance of the face the station was put ON it above, so the
        # comparison itself is exact
        for side, bad in (('-', f[:, k] < -0.5), ('+', f[:, k] > (int(n) - 1) + 0.5)):
            if lab + side not in faces or not np.any(bad):
                continue
            idx = np.nonzero(bad)[0]
            i = int(idx[0])
            raise ValueError(
                f"{what} (components {sorted(getattr(acq, 'waveforms', {}) or {})}): station {i} lies in the "
                f"absorbing layer (or metal-wall cells) beyond the '{lab}{side}' face -- absolute coordinate "
                f"{locs[i, k]:.6g} m on axis {lab}, while the physical model (its cells: the nodes origin + i * "
                f"spacing, each with half a cell on either side) spans [{lo:.6g}, {hi:.6g}] m on that axis; "
                f"{idx.size} station(s) there. Sources "
                f"and receivers must lie inside the physical model: the absorbing layer is not a medium -- a "
                f"receiver there records a field that is damped on purpose and a source there radiates through "
                f"the damping. Move the station inside the model, or make the model larger.")


__all__ = [
    'to_placement_frame', 'refuse_stations_outside_the_model', 'model_frame_positions',
    'SNAP_ULPS', 'SNAP_LIMIT_CELLS', 'SNAP_FLOOR_CELLS', 'STATION_TOLERANCE', 'station_tolerance_cells',
    'inside_outside_cells',
    'coordinate_dtype_of',
    'absorbing_layer_mask', 'layer_max', 'layer_min',
    'run_chunked_band_save', 'resolve_band_width', 'STRIP_SUPPORTED_ORDERS',
    'refuse_strip_under_mpi', 'strip_extension_default', 'strip_halo_depth', 'strip_line_mask',
    'strip_inset_default', 'strip_defaults', 'validate_strip_params', 'band_shell_reach',
    'BandSeed', 'band_mpi_layout', 'fill_band_manifest', 'boundary_band_mask', 'band_receivers',
    'band_dense_margin', 'band_interp_grid', 'band_stored_levels', 'kaiser_sinc_weights',
    'PackedCheckpointStore', 'checkpoint_levels', 'capture_checkpoint_levels',
    'replay_checkpoint_segments',
    'MaterialGrid', 'sponge_damping_profile',
]


def revolve_sweep(op, state_fields, nt, c, dt, emit, store=None, stats=None):
    """Emit the forward states F(nt), F(nt-1), ..., F(0) in DESCENDING order, from a small number
    of checkpoints plus forward RECOMPUTE. Physics-agnostic: it only needs an Operator, the list
    of state fields, and a callback.

    Method: recursive midpoint BISECTION checkpointing -- the same asymptotics as the binomial
    revolve of Griewank & Walther (2000) Algorithm 799 (applied to seismic RTM by Symes 2007):
    peak memory = c live states, recompute ~ O(nt log nt) at the c = log2(nt) sweet spot. (The
    split is the midpoint, not the binomial beta(c,r) split -- simpler, same complexity class.)

    THIS IS NOT REVERSE-TIME PDE STEPPING. Every emitted state comes from a FORWARD recompute, so
    it is bit-identical to the forward run and carries none of the inverse route's error growth --
    that is the whole reason this route exists alongside the boundary-band one.

    ``emit(t)`` is called once per level, descending, with the Devito fields holding F(t)
    (read them at slot ``t % 2`` for TimeFunctions). ``store`` is a PackedCheckpointStore, or
    None to fall back to plain host-RAM copies. ``stats`` (optional dict) receives
    'peak' (max live checkpoints) and 'recompute' (forward steps burned).
    """
    st = {'cur': 0, 'live': 0, 'peak': 0, 'recompute': 0}

    def _cap(f, level):
        # Capture the WHOLE data (all time slots), so this is correct for any time_order -- a
        # time_order=2 leapfrog (acoustic pressure, a 3-slot ring) needs two frames to restart, not
        # one. This host-copy path is only used when store is None (the acoustic checkpoint route);
        # the PackedCheckpointStore path (Maxwell/elastic) is unaffected.
        return np.asarray(f.data).copy()

    def _res(f, level, arr):
        f.data[:] = arr

    # O136: capture/restore touch RANK-LOCAL data and are followed by op.apply (a halo
    # exchange). A rank whose copy does not fit raised here while the others went on into the
    # exchange and waited forever (measured: acoustic host-copy route, 2 and 3 ranks), so the
    # outcome is decided collectively. No-op on one rank.
    def capture():
        st['live'] += 1
        st['peak'] = max(st['peak'], st['live'])
        with collective_guard('revolve_sweep checkpoint capture'):
            if store is not None:
                slot = store.alloc()
                store.write(slot, st['cur'], state_fields)
                return slot
            return (st['cur'], [_cap(f, st['cur']) for f in state_fields])

    def restore(snap):
        with collective_guard('revolve_sweep checkpoint restore'):
            if store is not None:
                st['cur'] = store.read_into(snap, state_fields)
            else:
                lvl, arrs = snap
                for f, a in zip(state_fields, arrs):
                    _res(f, lvl, a)
                st['cur'] = lvl

    def release(snap):
        if store is not None:
            store.free(snap)
        st['live'] -= 1

    def fwd_to(target):
        if target > st['cur']:
            op.apply(time_m=st['cur'], time_M=target - 1, dt=dt)
            st['recompute'] += target - st['cur']
            st['cur'] = target

    def rec(lo, hi, budget):
        # precondition: the fields hold F(lo) (st['cur'] == lo). Emits F(hi..lo) descending.
        if hi == lo:
            emit(lo)
            return
        if budget < 1 or hi - lo == 1:
            # base case: one checkpoint at lo, re-forward for each t. O((hi-lo)^2/2) recompute,
            # O(1) memory -- the degenerate quadratic path when the budget runs out.
            snap = capture()
            for t in range(hi, lo, -1):
                restore(snap)
                fwd_to(t)
                emit(t)
            restore(snap)
            emit(lo)
            release(snap)
            return
        mid = lo + (hi - lo) // 2
        snap = capture()                    # checkpoint F(lo); it survives the upper recursion
        fwd_to(mid)
        rec(mid, hi, budget - 1)            # -> one slot is held, so the upper half gets budget-1
        restore(snap)
        release(snap)                       # back at F(lo), slot handed back
        rec(lo, mid - 1, budget)            # ... so the lower half gets the full budget again

    for f in state_fields:
        f.data[:] = 0.0
    st['cur'] = 0
    rec(0, int(nt), int(c))
    if stats is not None:
        stats.update(peak=st['peak'], recompute=st['recompute'])
    return st


# ============================================================================
# ELECTROMAGNETIC MATERIALS AND THE SPONGE LAYER, shared by the two EM engines
#
# MaterialGrid holds the electrical properties of the ground (permittivity eps in F/m,
# permeability mu in H/m, conductivity sigma in S/m) at every grid node, and
# sponge_damping_profile builds the graded artificial conductivity (S/m) of a sponge absorbing
# layer. Both electromagnetic engines use them: Maxwell (maxwell/) and the telegrapher equation
# (telegrapher/). They live in this shared file so that the telegrapher engine does not depend
# on the Maxwell engine (toolbox split, user ruling 2026-10-23). They were moved here unchanged
# from maxwell/forward_utils.py, which still offers them under the same names.
# ============================================================================

@dataclass # Maxwell-specific material grid (epsilon, mu, sigma) for 3D FDTD simulations
class MaterialGrid():
    """The electrical properties of the ground: permittivity, permeability and conductivity
    at every grid node.

    These three numbers decide how a radar wave travels: its speed v = 1/sqrt(mu*eps) (m/s),
    its wave impedance sqrt(mu/eps) (Ohm, which sets reflections at contrasts), and its loss
    (sigma). Each property is either one number for the whole model (homogeneous) or an array
    of shape (nx, ny, nz), indexed (x, y, z) like the grid.

    Parameters
    ----------
    epsilon : float or ndarray (nx, ny, nz)
        Permittivity eps in F/m, i.e. eps_r * eps_0 with eps_0 = 8.854e-12 F/m. Dry sand has
        eps_r of about 4, wet sand about 25, water about 81.
    mu : float or ndarray (nx, ny, nz)
        Permeability in H/m. Almost always mu_0 = 1.2566e-6 H/m (non-magnetic ground).
    sigma : float or ndarray (nx, ny, nz)
        Conductivity in S/m; 0 for a lossless medium. Typical soils are 1e-4 to 1e-1 S/m.
    spacing : tuple of 3 floats
        Node spacing (dx, dy, dz) in m. Must equal the Grid's spacing.
    origin : tuple of 3 floats
        Coordinates of node (0, 0, 0) in m. Default (0, 0, 0). Must equal the Grid's origin.
    shape : tuple of 3 ints, keyword only
        Needed ONLY when all three properties are single numbers (then nothing else carries
        the size). Otherwise it is read from the array(s) and must not contradict them.

    Attributes
    ----------
    velocity : ndarray (nx, ny, nz)
        Lossless wave speed 1/sqrt(mu*eps) in m/s (computed on access).
    uniform_fields : tuple of str
        The properties that were given as single numbers.

    Examples
    --------
    A 2-D profile, dry sand over wet sand (the constructor also prints a short summary)::

        import numpy as np
        eps = np.full((50, 1, 40), 4 * 8.854e-12)     # dry sand, eps_r = 4 ...
        eps[:, :, 20:] = 25 * 8.854e-12               # ... over wet sand, eps_r = 25
        m = MaterialGrid(epsilon=eps, mu=1.2566e-6, sigma=0.0, spacing=(0.02, 0.02, 0.02))
        m.shape                  # (50, 1, 40)
        m.uniform_fields         # ('mu', 'sigma')
        m.velocity[0, 0, 0]      # 1.499e8 m/s, c/2 in the dry sand

    Why it is done this way
    -----------------------
    Whether you pass a number or an array is a declaration: the library never looks inside an
    array to decide that it is constant. A single number lets the engine treat the property as
    a constant in the update and never allocate an array for it, which saves memory and time
    (mu = mu_0 and sigma = 0 cost nothing). An array that happens to be constant is still
    treated as an array, because that is what you asked for. A number is stored as a 0-d NumPy
    array (``.shape == ()``); ``is_uniform(name)`` tells you which it is, ``as_array(name)``
    gives a full-shape array either way (for a number a read-only view that costs no memory,
    for an array the stored, writable array itself), and ``materialize(name)`` turns a number
    into a real, writable array (needed only to paint a metal wall).

    Pitfalls
    --------
    * Give eps in F/m, not the relative permittivity: eps_r = 9 must be passed as
      9 * 8.854e-12. Passing 9 makes the waves about 3e5 times too slow, and the time-step
      check then usually passes with a far too large dt for the real material.
    * The engine pads a COPY of the materials with the absorbing layer; your object keeps
      its shape.
    """
    epsilon: np.ndarray # Permittivity (F/m, = eps_r * 8.854e-12) -- scalar (homogeneous) or (nx, ny, nz) array
    mu: np.ndarray # Permeability (H/m; 1.2566e-6 for non-magnetic ground) -- scalar or (nx, ny, nz) array
    sigma: np.ndarray # Conductivity (S/m; 0 = lossless) -- scalar or (nx, ny, nz) array
    spacing: Tuple[float, float, float] # (dx, dy, dz) in meters
    origin: Tuple[float, float, float] = field(default=(0.0, 0.0, 0.0)) # (x0, y0, z0) in meters
    # Required ONLY when epsilon, mu and sigma are all scalars.
    shape: Optional[Tuple[int, int, int]] = field(default=None, kw_only=True)

    #: the property names this container carries, in a fixed order
    FIELDS = ('epsilon', 'mu', 'sigma')

    ## Validation upon initialization
    def __post_init__(self):
        for name in self.FIELDS:
            setattr(self, name, np.asarray(getattr(self, name)))

        tensor_shapes = {}
        for name in self.FIELDS:
            shp = getattr(self, name).shape
            if shp == ():
                continue                      # scalar => homogeneous, no shape to contribute
            if len(shp) != 3:
                raise ValueError(
                    f"{name} must be either a scalar (homogeneous) or a 3-D tensor "
                    f"(heterogeneous); got shape {shp}.")
            tensor_shapes[name] = shp

        if tensor_shapes:
            distinct = set(tensor_shapes.values())
            if len(distinct) > 1:
                raise ValueError(
                    "heterogeneous (tensor) material fields must all share one shape; got "
                    + ", ".join(f"{k}={v}" for k, v in tensor_shapes.items()) + ".")
            inferred = distinct.pop()
            if self.shape is not None and tuple(int(v) for v in self.shape) != inferred:
                raise ValueError(
                    f"shape={tuple(self.shape)} contradicts the tensor fields, which are "
                    f"{inferred}. Omit shape= when any field is a tensor.")
            self.shape = tuple(int(v) for v in inferred)
        else:
            if self.shape is None:
                raise ValueError(
                    "epsilon, mu and sigma are all scalars, so the grid size cannot be "
                    "inferred from them -- pass shape=(nx, ny, nz).")
            self.shape = tuple(int(v) for v in self.shape)
            if len(self.shape) != 3:
                raise ValueError(f"shape must be (nx, ny, nz); got {self.shape}.")

        self.spacing = tuple(float(v) for v in self.spacing)
        self.origin = tuple(float(v) for v in self.origin)
        # Print the shape and spacing for debugging
        uniform = self.uniform_fields
        mpi_print(f"MaterialGrid initialized with shape: {self.shape}"
                  + (f" (homogeneous: {', '.join(uniform)})" if uniform else ""))
        mpi_print(f"MaterialGrid spacing: {self.spacing}")
        mpi_print(f"MaterialGrid origin: {self.origin}")

    # ---------------------------------------------------------------- uniformity
    def is_uniform(self, name: str) -> bool:
        """True when ``name`` was declared homogeneous (given as a scalar)."""
        if name not in self.FIELDS:
            raise ValueError(f"unknown material field {name!r}; expected one of {self.FIELDS}.")
        return np.asarray(getattr(self, name)).ndim == 0

    @property
    def uniform_fields(self) -> Tuple[str, ...]:
        """The subset of ('epsilon', 'mu', 'sigma') that was declared homogeneous."""
        return tuple(n for n in self.FIELDS if self.is_uniform(n))

    def as_array(self, name: str) -> np.ndarray:
        """A full-shape view of ``name``, whether it is stored uniform or not.

        A uniform field is expanded with ``np.broadcast_to``, which allocates nothing
        and returns a READ-ONLY view -- use :meth:`materialize` if you need to write.
        """
        arr = np.asarray(getattr(self, name))
        return arr if arr.ndim else np.broadcast_to(arr, self.shape)

    def materialize(self, *names: str) -> None:
        """Expand uniform fields into real writable full-shape arrays, in place.

        Only for operations that must WRITE into a material array (PEC shell painting).
        It throws away the memory saving for that field, so call it on the narrowest
        set of names that need it -- with no arguments it expands all three.
        """
        for name in (names or self.FIELDS):
            arr = np.asarray(getattr(self, name))
            if arr.ndim == 0:
                dtype = arr.dtype if arr.dtype.kind == 'f' else np.float32
                setattr(self, name, np.full(self.shape, arr[()], dtype=dtype))

    @property
    def velocity(self) -> np.ndarray:
        """The radar wave speed v = 1/sqrt(mu * eps) in m/s at every node, shape (nx, ny, nz).

        This is the speed without losses: sigma attenuates and slightly disperses the wave but
        does not enter this formula. In air v = c = 3.0e8 m/s; in a soil with eps_r = 9 it is
        c/3 = 1.0e8 m/s. When mu and eps are both single numbers the result is a read-only
        full-shape view that costs no memory.

        The stability (CFL) check of ``Grid`` and the time-to-depth conversion read only this
        property, so every engine's materials answer "how fast is the wave here" the same way.

        Pitfalls
        --------
        * A node with eps <= 0 or mu <= 0 reads NaN on purpose (1/sqrt(0) would read +inf, and
          two negative numbers would multiply into a valid-looking speed); the CFL check then
          refuses the model.
        * Always computed in float64, whatever the stored precision, so that max(velocity)
          equals the older 1/sqrt(min(mu*eps)) to the last bit for float64 materials.
        """
        eps = np.asarray(self.epsilon, dtype=np.float64)
        mu = np.asarray(self.mu, dtype=np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            v = 1.0 / np.sqrt(mu * eps)
        invalid = (eps <= 0.0) | (mu <= 0.0)
        if np.any(invalid):
            v = np.array(np.broadcast_to(v, self.shape), dtype=np.float64)
            v[np.broadcast_to(invalid, self.shape)] = np.nan
            return v
        return v if v.ndim else np.broadcast_to(v, self.shape)

    def save(self, filename: str, overwrite: bool = False):
        """Save eps, mu, sigma, spacing, origin and shape to ``filename`` as a NumPy .npz archive.

        The file name is used exactly as given (an old ".pt" name still works), but the content
        is always .npz. An existing file raises FileExistsError unless ``overwrite=True``.
        """
        # Check for existing file to avoid overwrite
        if os.path.exists(filename) and not overwrite:
            raise FileExistsError(f"File '{filename}' already exists. Save aborted to prevent overwriting.")
        elif os.path.exists(filename) and overwrite:
            warnings.warn(f"Overwriting existing file '{filename}'.")

        # Ensure directory exists
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)
        
        with open(filename, 'wb') as f:
            np.savez(
                f,
                epsilon=self.epsilon,
                mu=self.mu,
                sigma=self.sigma,
                origin=np.asarray(self.origin, dtype=np.float64),
                spacing=np.asarray(self.spacing, dtype=np.float64),
                # Uniform fields are stored as 0-d arrays, so the shape can no longer be
                # read off them; carry it explicitly. Archives written before this key
                # existed always have tensor fields, so load() can still infer it.
                shape=np.asarray(self.shape, dtype=np.int64)
            )
        mpi_print(f"MaterialGrid saved to {filename}")

    @classmethod
    def load(cls, filename: str, device: Optional[Union[str, object]] = None):
        """Read a MaterialGrid written by :meth:`save` (or an old pickled .pt file, converted
        to NumPy with a warning).

        Files without 'spacing' or 'origin' get (1, 1, 1) m and (0, 0, 0). ``device`` is kept
        for old callers and ignored (a warning is given for anything but None or 'cpu').
        """
        if not Path(filename).exists():
            raise FileNotFoundError(f"File not found: {filename}")

        if device not in (None, 'cpu'):
            warnings.warn(
                "MaterialGrid.load ignores 'device' because materials are NumPy arrays.",
                stacklevel=2
            )

        try:
            with np.load(filename, allow_pickle=False) as data:
                if not {'epsilon', 'mu', 'sigma'}.issubset(set(data.files)):
                    raise ValueError("Missing required keys for MaterialGrid in NumPy archive.")

                epsilon = np.asarray(data['epsilon'])
                mu = np.asarray(data['mu'])
                sigma = np.asarray(data['sigma'])

                if 'spacing' in data.files:
                    grid_spacing = tuple(float(v) for v in data['spacing'].tolist())
                else:
                    grid_spacing = (1.0, 1.0, 1.0)

                if 'origin' in data.files:
                    grid_origin = tuple(float(v) for v in data['origin'].tolist())
                else:
                    grid_origin = (0.0, 0.0, 0.0)

                # Only needed when every field is uniform; when any is a tensor the
                # constructor infers the shape and would reject a contradicting one.
                grid_shape = None
                if 'shape' in data.files and epsilon.ndim == mu.ndim == sigma.ndim == 0:
                    grid_shape = tuple(int(v) for v in data['shape'].tolist())

                return cls(
                    epsilon=epsilon,
                    mu=mu,
                    sigma=sigma,
                    spacing=grid_spacing,
                    origin=grid_origin,
                    shape=grid_shape
                )
        except Exception as npz_exc:
            # Backward-compatible fallback for legacy pickled .pt files. If the file is not a
            # legacy pickle either, report the ORIGINAL npz failure -- the pickle error that
            # would otherwise surface says nothing about what is actually wrong with the file.
            try:
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
            except Exception as pickle_exc:
                raise OSError(
                    f"Cannot read '{filename}' as .npz ({npz_exc!r}) nor as a legacy pickle "
                    f"({pickle_exc!r})."
                ) from npz_exc

            def _to_numpy(x):
                if hasattr(x, 'detach'):
                    return x.detach().cpu().numpy()
                return np.asarray(x)

            warnings.warn(
                (
                    "Loaded a legacy serialized MaterialGrid file and converted to NumPy arrays. "
                    "Consider re-saving with MaterialGrid.save to migrate format."
                ),
                stacklevel=2
            )

            legacy = {k: _to_numpy(data[k]) for k in ('epsilon', 'mu', 'sigma')}
            legacy_shape = data.get('shape')
            return cls(
                **legacy,
                spacing=tuple(float(v) for v in data.get('spacing', (1.0, 1.0, 1.0))),
                origin=tuple(float(v) for v in data.get('origin', (0.0, 0.0, 0.0))),
                shape=(tuple(int(v) for v in legacy_shape)
                       if legacy_shape is not None
                       and all(legacy[k].ndim == 0 for k in ('epsilon', 'mu', 'sigma'))
                       else None)
            )
    
    def Grid(self) -> Grid:
        """A Grid with this model's shape, spacing and origin, and a placeholder time axis
        (nt = 1, dt = 0.0). Set nt and dt before using it for a simulation."""
        return Grid(
            shape=self.shape,
            spacing=self.spacing,
            nt=1,
            dt=0.0,
            origin=self.origin
        )

    def pad_pml(self, pml_params: "PMLParams"):
        """Grow the model outward by ``pml_params.width`` cells on each face in
        ``pml_params.faces`` (in place), to make room for an absorbing layer or a metal wall.

        The new cells copy the material of the nearest model cell (edge replication), so a wave
        enters the layer without seeing a contrast. A single-number property stays a single
        number. The engine calls this on its own copy; you normally do not.

        Parameters
        ----------
        pml_params : PMLParams (or any object with ``width`` and ``faces``)
            Width in cells, and faces among 'x-', 'x+', 'y-', 'y+', 'z-', 'z+'.

        Pitfalls
        --------
        * ``origin`` is DECREASED by width*spacing on every padded '-' face, the same shift
          ``Grid.pad_pml`` and ``AcquisitionPhysicalSpace.pad_pml`` apply to their origin: the
          padded ``origin`` is the absolute position of the new first node, so
          ``origin + index * spacing`` stays the physical position of a cell after padding
          (GRID_ORIGIN_ABSOLUTE, user ruling 2026-10-20; the shift was + before 2026-10-21).
        """
        width = pml_params.width
        faces = pml_params.faces

        mpi_print(f"Padding MaterialGrid with PML width={width} on faces={faces}...")
        mpi_print(f"Original shape: epsilon={self.epsilon.shape}, mu={self.mu.shape}, sigma={self.sigma.shape}" )

        # Determine padding amount for each side of the 3 dimensions
        # Dimension 1 (x)
        pad_d1_before = width if 'x-' in faces else 0
        pad_d1_after  = width if 'x+' in faces else 0
        
        # Dimension 2 (y)
        pad_d2_before = width if 'y-' in faces else 0
        pad_d2_after  = width if 'y+' in faces else 0
        
        # Dimension 3 (z)
        pad_d3_before = width if 'z-' in faces else 0
        pad_d3_after  = width if 'z+' in faces else 0

        # NumPy equivalent of replicate padding is mode='edge'.
        pad_width = (
            (pad_d1_before, pad_d1_after),
            (pad_d2_before, pad_d2_after),
            (pad_d3_before, pad_d3_after),
        )
        # A homogeneous field replicate-padded is the same constant, so there is nothing
        # to do for it -- it stays 0-d and stays free.
        for name in self.FIELDS:
            arr = getattr(self, name)
            if arr.ndim:
                setattr(self, name, np.pad(arr, pad_width=pad_width, mode='edge'))
        self.shape = tuple(int(n + before + after)
                           for n, (before, after) in zip(self.shape, pad_width))
        
        # Update the origin: - width * spacing on each padded '-' face (the shared padding rule,
        # GRID_ORIGIN_ABSOLUTE; see the Pitfalls above)
        dx, dy, dz = self.spacing
        if 'x-' in faces:
            self.origin = (self.origin[0] - width * dx, self.origin[1], self.origin[2])
        if 'y-' in faces:
            self.origin = (self.origin[0], self.origin[1] - width * dy, self.origin[2])
        if 'z-' in faces:
            self.origin = (self.origin[0], self.origin[1], self.origin[2] - width * dz)

        mpi_print(f"Padded shape: {self.shape} (epsilon={self.epsilon.shape}, "
                  f"mu={self.mu.shape}, sigma={self.sigma.shape})")
        mpi_print(f"Padded origin: {self.origin}")

    def unpad_pml(self, pml_params: "PMLParams"):
        """Undo :meth:`pad_pml` with the same ``pml_params``: cut the padded cells off again
        and move ``origin`` forward by width*spacing on each '-' face (in place), undoing pad_pml."""
        width = pml_params.width
        faces = pml_params.faces

        mpi_print(f"Removing PML padding with width={width} from faces={faces}...")
        mpi_print(f"Current shape: epsilon={self.epsilon.shape}, mu={self.mu.shape}, sigma={self.sigma.shape}")

        # Determine the amount of padding to remove from each side
        # Dimension 1 (x)
        pad_d1_before = width if 'x-' in faces else 0
        pad_d1_after  = width if 'x+' in faces else 0
        
        # Dimension 2 (y)
        pad_d2_before = width if 'y-' in faces else 0
        pad_d2_after  = width if 'y+' in faces else 0
        
        # Dimension 3 (z)
        pad_d3_before = width if 'z-' in faces else 0
        pad_d3_after  = width if 'z+' in faces else 0

        end_d1 = self.shape[0] - pad_d1_after if pad_d1_after > 0 else self.shape[0]
        end_d2 = self.shape[1] - pad_d2_after if pad_d2_after > 0 else self.shape[1]
        end_d3 = self.shape[2] - pad_d3_after if pad_d3_after > 0 else self.shape[2]

        crop = (slice(pad_d1_before, end_d1), slice(pad_d2_before, end_d2),
                slice(pad_d3_before, end_d3))
        # Cropping a homogeneous field leaves the same constant -- only tensors are sliced.
        for name in self.FIELDS:
            arr = getattr(self, name)
            if arr.ndim:
                setattr(self, name, arr[crop])
        
        # Revert the origin shift: pad_pml SUBTRACTED width * spacing on each '-' face (the new
        # first node lies outside the model), so add it back (GRID_ORIGIN_ABSOLUTE, 2026-10-21).
        dx, dy, dz = self.spacing
        
        new_x = self.origin[0] + (width * dx) if 'x-' in faces else self.origin[0]
        new_y = self.origin[1] + (width * dy) if 'y-' in faces else self.origin[1]
        new_z = self.origin[2] + (width * dz) if 'z-' in faces else self.origin[2]
        
        self.origin = (new_x, new_y, new_z)
        
        # Keep the internal shape attribute synced
        self.shape = (end_d1 - pad_d1_before, end_d2 - pad_d2_before, end_d3 - pad_d3_before)

        mpi_print(f"Unpadded shape: {self.shape} (epsilon={self.epsilon.shape}, "
                  f"mu={self.mu.shape}, sigma={self.sigma.shape})")
        mpi_print(f"Restored origin: {self.origin}")

    def resample(self, target_shape: Tuple[int, int, int], method: str = 'trilinear') -> None:
            """Change the number of nodes to ``target_shape`` while keeping the model's physical
            size, interpolating eps, mu and sigma (in place).

            The spacing is rescaled so that the distance from the first to the last node,
            (n - 1) * d, stays the same on every axis: d_new = d * (n_old - 1) / (n_new - 1). An
            axis of length 1 keeps its spacing. Single-number properties are unchanged.

            Parameters
            ----------
            target_shape : tuple of 3 ints
                The new (nx, ny, nz), all positive.
            method : str
                'nearest', 'trilinear' (default) or 'area'. 'area' is done as linear
                interpolation (SciPy has no area mode), with a warning.

            Raises
            ------
            ValueError
                A target shape that is not 3 positive integers, or an unknown method.

            Pitfalls
            --------
            * After resampling, the time step that was stable on the old grid may be unstable
              on a finer one; the engine re-checks it when it is built.
            """
            # 1. Input Validation
            if len(target_shape) != 3 or any(dim <= 0 for dim in target_shape):
                raise ValueError(f"target_shape must be a tuple of 3 positive integers. Got: {target_shape}")
            
            valid_methods = ['nearest', 'trilinear', 'area']
            if method not in valid_methods:
                raise ValueError(f"Unsupported interpolation method '{method}'. Must be one of {valid_methods}.")

            mpi_print(f"Resampling MaterialGrid from {self.shape} to {target_shape} using '{method}'...")

            if method == 'nearest':
                order = 0
            elif method == 'trilinear':
                order = 1
            else:
                # SciPy has no direct 'area' mode for 3D zoom.
                order = 1
                warnings.warn(
                    "method='area' is approximated with linear interpolation in SciPy.",
                    stacklevel=2
                )

            old_shape = tuple(int(v) for v in self.shape)
            zoom_factors = tuple(float(new_dim) / float(old_dim) for old_dim, new_dim in zip(old_shape, target_shape))

            # 2. Update physical spacing so the MODEL DOES NOT CHANGE SIZE.
            #
            # The span that must survive is the NODE span (n-1)*d, because that is the
            # convention everything else here uses: ``SpatialGrid.extent`` is (n-1)*spacing
            # and the Devito grid is built with ``extent=(s-1)*spacing``. SciPy's ``zoom``
            # agrees -- with grid_mode=False it is node-aligned and keeps the first and the
            # last sample exactly, which is verified in the gate.
            #
            # This used to read ``d * old/new`` (the CELL span n*d), which contradicted the
            # node-aligned interpolation sitting right below it: the samples stayed put while
            # the coordinates they were labelled with shrank. Measured on 9 -> 5 nodes at
            # d = 0.5: the node span went 4.0 -> 3.6, a silent 10% squeeze. The error is
            # (new/(new-1)) * ((old-1)/old), so it hides on big grids (0.06% at 1550 -> 775)
            # and bites on small ones -- the worst possible failure profile.
            def _rescaled(space, old_dim, new_dim):
                if old_dim < 2 or new_dim < 2:
                    return float(space)     # a singleton axis has no node span to preserve
                return float(space * ((old_dim - 1) / (new_dim - 1)))

            self.spacing = tuple(
                _rescaled(space, old_dim, new_dim)
                for space, old_dim, new_dim in zip(self.spacing, old_shape, target_shape)
            )

            # 3. Apply interpolation to all material properties
            # Resampling a homogeneous field yields the same constant; only tensors are zoomed.
            for name in self.FIELDS:
                arr = getattr(self, name)
                if arr.ndim:
                    setattr(self, name,
                            zoom(arr, zoom=zoom_factors, order=order, mode='nearest'))

            # 5. Update state
            self.shape = tuple(int(v) for v in target_shape)
            mpi_print(f"Resampling complete. New spacing: {self.spacing}")


def sponge_damping_profile(grid: "Grid", materials: "MaterialGrid", width: int, faces: list, power: float, R0: float) -> np.ndarray:
    """
    Artificial electric conductivity (S/m) of a sponge layer on the outer ``width`` cells of
    each face in ``faces``, shape grid.shape.

    Physics
    -------
    Extra conductivity damps a wave; graded smoothly it does so without a strong reflection at
    the layer's inner edge. At depth i = 1 .. width cells into the layer (measured from the
    inner edge) the value is

        sigma(i) = sigma_max * (i / width)**power,
        sigma_max = (power + 1) * ln(1/R0) / (2 * eta * width * spacing)

    with the local wave impedance eta = sqrt(mu / eps) (Ohm) taken at each cell, so the damping
    adapts to the local material. Contributions of different faces add up in the corners.

    Parameters
    ----------
    grid : Grid
        The ALREADY padded grid (this function does not pad).
    materials : MaterialGrid
        eps (F/m) and mu (H/m) on the padded grid.
    width : int
        Layer thickness in cells.
    faces : list of str
        Faces with a layer, e.g. ['x-', 'z+'].
    power : float
        Grading exponent, typically 2 to 4.
    R0 : float
        Design reflection coefficient, e.g. 1e-5.

    Returns
    -------
    ndarray, float32, shape grid.shape
        The sponge conductivity in S/m; 0 outside the layers.

    Notes for maintainers
    ---------------------
    Original description: a completely local 3-D sigma_max(x,y,z) from the actual heterogeneous
    (epsilon, mu), "eliminating both entrance reflections and bottom-bouncing". The grid is padded
    centrally by Grid.pad_pml in the Maxwell engine (maxwell/forward.py); the interior keeps its own sigma.
    """
    mpi_print(f"Generating 3D Adaptive Sponge profile for faces {faces} (width={width}, R0={R0:.1e})...")

    damping = np.zeros(grid.shape, dtype=np.float32)

    if width == 0 or not faces:
        return damping

    # 1. Dynamically calculate the 3D local background wave impedance
    # eta(x,y,z) = sqrt(mu(x,y,z) / epsilon(x,y,z))
    # as_array, not the raw fields: a property declared homogeneous is stored 0-d, and the
    # face slicing below needs a 3-D eta. broadcast_to makes it 3-D at zero cost.
    eta_3d = np.sqrt(materials.as_array('mu') / materials.as_array('epsilon'))

    dx, dy, dz = grid.spacing

    # 2. Pre-compute the local sigma_max 3D matrix for each dimension
    # Theoretical formula: sigma_max_3d = -((power + 1) * ln(R0)) / (2 * eta_3d * d)
    def get_sigma_max_3d(spacing):
        physical_depth = width * spacing
        return -((power + 1.0) * math.log(R0)) / (2.0 * eta_3d * physical_depth)

    sigma_max_x = get_sigma_max_3d(dx)
    sigma_max_y = get_sigma_max_3d(dy)
    sigma_max_z = get_sigma_max_3d(dz)

    # 3. Helper: Generate the 1D attenuation shape curve (from 0 to 1)
    depths = np.arange(1, width + 1, dtype=np.float64)     # spatial depth axis: fp64
    shape_curve = (depths / width) ** power  # Shape: [width]

    # --- X-Axis Damping ---
    if 'x-' in faces:
        curve = np.flip(shape_curve, axis=0).reshape(-1, 1, 1)  # Shape: [width, 1, 1]
        # True conductivity = 3D max conductivity * 1D attenuation shape
        damping[:width, :, :] += sigma_max_x[:width, :, :] * curve

    if 'x+' in faces:
        curve = shape_curve.reshape(-1, 1, 1)
        damping[-width:, :, :] += sigma_max_x[-width:, :, :] * curve

    # --- Y-Axis Damping ---
    if 'y-' in faces:
        curve = np.flip(shape_curve, axis=0).reshape(1, -1, 1)
        damping[:, :width, :] += sigma_max_y[:, :width, :] * curve

    if 'y+' in faces:
        curve = shape_curve.reshape(1, -1, 1)
        damping[:, -width:, :] += sigma_max_y[:, -width:, :] * curve

    # --- Z-Axis Damping ---
    if 'z-' in faces:
        curve = np.flip(shape_curve, axis=0).reshape(1, 1, -1)
        damping[:, :, :width] += sigma_max_z[:, :, :width] * curve

    if 'z+' in faces:
        curve = shape_curve.reshape(1, 1, -1)
        damping[:, :, -width:] += sigma_max_z[:, :, -width:] * curve

    mpi_print(f"Adaptive Sponge profile generated. Max conductivity applied: {np.max(damping):.4e} S/m")
    
    return damping
