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

"""The FORWARD executor of the acoustic Devito engine (architecture 2026-07-13).

Everything that marches the acoustic wave equation FORWARD in time: the CPML
solver, its source/receiver/streaming machinery (the acoustic engine's own
variants -- convergence onto devito_utils is tracked work), the chunked
effective-boundary band save, and the run_forward entry point.

Layering contract: imports the physics layer (acoustic/forward_utils.py), containers,
devito_utils and mpi_init -- NEVER the adjoint executor and NEVER the user layer.
"""

import math
import os
import time
import warnings
import numpy as np
from typing import Optional, Tuple, Union
from GeoHawk.simulations.injection_coloring import ColoredSparse
from tqdm import tqdm
from devito import (
    Buffer, ConditionalDimension, Constant, Grid as DevitoGrid, Eq, Function, Ge, Inc, Le, NODE,
    Operator, SpaceDimension, SparseTimeFunction, SubDomain, TimeFunction, norm, solve)
from examples.seismic import PointSource, Receiver, TimeAxis
from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm, get_mpi_rank, mpi_print
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, Grid, SharedWaveform, PMLParams as _PMLParams_base,
    WavefieldParams as _Wavefield_params_base, WavefieldSliceParams as _Wavefield_slices_base,
    _as_numpy)
from GeoHawk.simulations.common.forward_utils import strip_line_mask
from GeoHawk.simulations.devito_utils import (
    AsyncChunkReader, AsyncChunkWriter, build_dft_accumulators, build_receiver_terms,
    build_slice_chunk_buffers, build_source_terms, harvest_dft_accumulators,
    local_field_decomposition, local_global_columns, mpi_gather_receiver_data,
    record_rank_local_boxes, run_and_stream, shared_waveform_injection, source_payload_dtype)
from GeoHawk.simulations.common.forward_utils import (
    BandSeed, PackedCheckpointStore, band_mpi_layout, capture_checkpoint_levels, checkpoint_levels,
    fill_band_manifest, replay_checkpoint_segments, resolve_band_width, run_chunked_band_save)
from GeoHawk.simulations.devito_utils import gaussian_source_functions
from GeoHawk.simulations.acoustic.forward_utils import (
    DEFAULT_PERIODIC_FLUSH_INTERVAL, MaterialGrid, PMLParams, WavefieldParams,
    WavefieldSliceParams, acoustic_forward_eqs, boundary_wavefield_mask,
    build_acoustic_cpml_workspace, compute_cpml_1d_arrays_acoustic,
    correct_receiver_time_registration, seed_initial_pressure, validate_simulation_inputs)
from GeoHawk.simulations.devito_utils import InteriorSubDomain, PMLSubDomain
from GeoHawk.simulations.common.forward_utils import revolve_sweep


def stitch_wavefield(directory, base_filename, comp, num_ranks,
                     decomp_topology, output_path, axis=None, s_idx=None):
    """Stitch per-rank .npy wavefield files into a single global memmap (MPI-aware)."""
    topo = list(decomp_topology)
    ndim = len(topo)
    is_slice = axis is not None

    rank_data = {}
    for r in range(num_ranks):
        if is_slice:
            fname = f"{base_filename}_{comp}_{axis}{s_idx}_rank{r}.npy"
        else:
            fname = f"{base_filename}_{comp}_rank{r}.npy"
        rank_data[r] = np.load(os.path.join(directory, fname), mmap_mode='r')

    def get_rank_id(pos):
        rank = 0
        for i in range(ndim):
            stride = 1
            for j in range(i + 1, ndim):
                stride *= topo[j]
            rank += pos[i] * stride
        return rank

    if is_slice:
        axis_map = {'x': 0, 'y': 1, 'z': 2}
        active_dims = [i for i in range(ndim) if i != axis_map[axis]]
    else:
        active_dims = list(range(ndim))

    dim_sizes = {}
    for level, dim in enumerate(active_dims):
        spatial_axis = level + 1
        sizes = []
        for i in range(topo[dim]):
            pos = [0] * ndim
            pos[dim] = i
            sizes.append(rank_data[get_rank_id(pos)].shape[spatial_axis])
        dim_sizes[level] = sizes

    nt = rank_data[0].shape[0]
    global_shape = [nt] + [sum(dim_sizes[level]) for level in range(len(active_dims))]
    out = np.lib.format.open_memmap(output_path, mode='w+', dtype=rank_data[0].dtype,
                                    shape=tuple(global_shape))

    def copy_chunks(level, pos, offsets):
        if level == len(active_dims):
            chunk = rank_data[get_rank_id(pos)]
            slices = [slice(None)]
            for lv in range(len(active_dims)):
                slices.append(slice(offsets[lv], offsets[lv] + chunk.shape[lv + 1]))
            out[tuple(slices)] = chunk[:]
            return
        dim = active_dims[level]
        offset = 0
        for i in range(topo[dim]):
            p = list(pos); p[dim] = i
            new_offsets = list(offsets); new_offsets[level] = offset
            copy_chunks(level + 1, p, tuple(new_offsets))
            offset += dim_sizes[level][i]

    copy_chunks(0, [0] * ndim, tuple([0] * len(active_dims)))
    out.flush()


def gather_receiver_data(receivers, receivers_devito, active_dims):
    """Gather MPI-distributed receiver data (onto every rank since O130), then apply acoustic's time correction.

    The gathering itself is the shared :func:`devito_utils.mpi_gather_receiver_data` -- this was
    a verbatim copy of it until 2026-08-14, including the coordinate-matching reorder that audit
    item #19 replaced with an index-based one; the copy is exactly how a fix lands in one engine
    and not the other. What is genuinely acoustic-specific is the +1-sample ``p.forward`` time
    registration (see :func:`correct_receiver_time_registration`), applied here on top.

    After this shift, row k of a trace holds the pressure at time k*dt (p^k). Not every engine
    does this: the variable-density engine returns its traces unshifted (row k = p^{k+1}; see
    ``acoustic_vd_equations_devito_CPML`` in acoustic_vd/forward_propagators.py), so traces of
    the two engines differ by one sample."""
    out = mpi_gather_receiver_data(receivers, receivers_devito, active_dims)
    for comp in receivers_devito:
        out.waveforms[comp] = correct_receiver_time_registration(out.waveforms[comp])
    return out


# build_source_terms / build_receiver_terms DEDUP (2026-07-15): the acoustic engine used its own
# copies; the shared devito_utils versions are drop-in for the acoustic point/gaussian source
# (sign=+1 -> expr = src*scale into target.forward, exactly acoustic's convention; receivers
# interpolate .forward). Imported above and re-exported (kept in __all__ for compatibility).


# REMOVED 2026-08-02: acoustic's LOCAL run_and_stream copy. It was a pre-verb-era fork that
# could only stream to disk (no storage='memory'), took ONE params object per kind, and could not
# be driven by the shared chunked-slice machinery -- the last structural difference between this
# engine and the other three. The engine now calls devito_utils.run_and_stream like everybody
# else; the flush cadence it owned (DEFAULT_PERIODIC_FLUSH_INTERVAL / params.periodic_flush_interval)
# is handed over through dFD['periodic_flush_interval'] at the call site. Git history has the copy.
def run_forward_save_band_chunked(ws, eqs, grid, sources, dFD, bw, sim_dtype):
    """has_boundary FORWARD: the high-performance effective-boundary band save.

    The model-zone band points are sampled as a Devito receiver (`SparseTimeFunction`,
    `interpolate(p.forward)`) INSIDE the operator -> the whole time loop runs as ONE op.apply
    per chunk (no per-step host round-trip). The band stays device-resident `(n_chunk, n_band)`,
    is pulled once per chunk, and written to disk ASYNCHRONOUSLY (overlapped with the next chunk's
    GPU compute) with back-pressure -> three-layer memory all bounded (GPU/host independent of nt).

    Source: the library forward has a point source in ABSOLUTE time, but the chunked re-apply uses
    block-relative time, so each chunk loads its absolute source segment into the relative slots
    (`src.data[1:steps+1]=waveform[g:g+steps]`). State continuation across chunks carries p (2 frames)
    and the CPML memory phi/psi (1 frame); A is recomputed (no history). All of this is bit-exact
    (verified by the proto_receiver_* prototypes). Writes band + 2 seeds + manifest to `bw`.
    """
    p = ws['p']
    devito_grid = ws['devito_grid']
    vel2, dt2 = ws['vel2'], ws['dt2']
    nt = grid.nt
    pml_width = dFD.get('pml_width', 0)
    band_width = resolve_band_width(bw, int(dFD.get('FD_space_order', 2)), engine='acoustic')
    n_chunk = int(bw.n_chunk)
    max_pending = int(bw.max_pending)

    ad = tuple(ws['active_dims'])                            # 1D/2D/3D: band on the collapsed grid
    active_shape = tuple(int(grid.shape[i]) for i in ad)
    active_spacing = tuple(float(grid.spacing[i]) for i in ad)
    mask = (strip_line_mask(active_shape, pml_width, bw.strip_extension, bw.strip_inset)   # O19 ext + O21 inset
            if getattr(bw, 'band_kind', 'shell') == 'strip'
            else boundary_wavefield_mask(active_shape, pml_width, band_width))
    idx = np.argwhere(mask)
    n_band = int(len(idx))
    coords = (idx * np.array(active_spacing, dtype=np.float64)).astype(np.float64)

    # --- band receiver (sampled inside the op) + optional chunk-source ---
  # NODE-ALIGNED (coords = index*spacing), so the dtype must MATCH THE GRID, not be
  # pinned to fp64: what governs the interpolation weight is CONSISTENCY with the grid's
  # own origin/spacing arithmetic, not coordinate precision. Measured at spacing 0.05,
  # band sample vs the node's own value -- matched 32/32: exact below ~512 cells;
  # MIXED fp64-coords-on-an-fp32-grid: 1e-6..1e-5 at every size. (A mechanical fp64
  # hardening on 2026-08-13 put these objects in the mixed column; reverted here. The
  # hardening is still right for sources/receivers at ARBITRARY physical positions --
  # a different regime, where more coordinate precision is strictly better.)
    band_rec = SparseTimeFunction(dtype=sim_dtype, name='band_rec', grid=devito_grid, npoint=n_band, nt=n_chunk + 1)  # sparse-dtype: exempt
    band_rec.coordinates.data[:] = coords
    # MPI (2026-08-15). devito splits a sparse function's points into contiguous GLOBAL-INDEX
    # blocks, one per rank, and `band_rec.data` is this rank's block -- so each rank stores and
    # later re-injects exactly its own band columns and NOTHING has to cross ranks. What must
    # not happen is writing that local block into a global-width buffer, which is how this path
    # died before: `could not broadcast (100,352) into (100,704)`.
    _blo, _bhi = local_global_columns(band_rec)
    n_band_local = _bhi - _blo
    vol_scale = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2])
    op_terms = list(eqs)
    chunk_src = None
    src_full = None
    if sources is not None:
        npoint = sources.locations.shape[0]
        chunk_src = PointSource(dtype=np.float64, name='bsrc', grid=devito_grid,
                                time_range=TimeAxis(start=0, step=grid.dt, num=n_chunk + 1),
                                npoint=npoint)
        chunk_src = ColoredSparse(chunk_src)   # O133: coloured injection (deterministic sums)
        chunk_src.coordinates.data[:] = _as_numpy(sources.locations)[:, ad]
        src_full = _as_numpy(sources.waveforms['p'], dtype=source_payload_dtype(sources, sim_dtype))  # (nt, npoint)
        op_terms += chunk_src.inject(field=p.forward, expr=chunk_src * (dt2 * vel2 * vol_scale))
    op_terms += band_rec.interpolate(expr=p.forward)                          # rec[t] = L_{g+t}
    op = Operator(op_terms, name='AcousticForwardSaveBand')

    # The marching skeleton (memmap + async writes + block loop) is the SHARED driver;
    # only the closures below are acoustic-specific (2nd-order-in-time conventions:
    # source/pull rows [1:steps+1], apply 1..steps, 3-slot p ring + phi/psi carry).
    state = {}

    def _load_sources(g, steps):
        if chunk_src is not None:                       # absolute source segment -> relative slots
            chunk_src.data[:] = 0.0
            chunk_src.data[1:steps + 1, :] = src_full[g:g + steps, :]

    def _zero_receivers():
        band_rec.data[:] = 0.0

    def _apply(steps):
        op.apply(time_m=1, time_M=steps, dt=grid.dt)

    def _pull_band(steps):
        recd = np.asarray(band_rec.data)[1:steps + 1].astype(sim_dtype).copy()   # device->host, own buffer
        return recd[:, None, :]                                                   # (k, n_comp=1, n_band)

    def _carry_state(steps, more):
        # continuation state (newest two p frames + newest phi/psi)
        state['last_new'] = p.data[(steps + 1) % 3].copy()   # L_{g+steps}
        state['last_sec'] = p.data[steps % 3].copy()         # L_{g+steps-1}
        slab = ws.get('psi_layout') == 'slab'
        if not slab:
            phi_c = {a: ws['phi'][a].data[(steps + 1) % 2].copy() for a in ws['labels']}
            psi_c = {a: ws['psi'][a].data[(steps + 1) % 2].copy() for a in ws['labels']}
        if more:
            p.data[:] = 0.0
            p.data[0] = state['last_sec']
            p.data[1] = state['last_new']
            for a in ws['labels']:
                ws['A'][a].data[:] = 0.0
                if 'P' in ws:                       # stored-Pw: recomputed each step, reset like A
                    ws['P'][a].data[:] = 0.0
                if not slab:
                    ws['phi'][a].data[:] = 0.0
                    ws['phi'][a].data[1] = phi_c[a]
                    ws['psi'][a].data[:] = 0.0
                    ws['psi'][a].data[1] = psi_c[a]
            # slab phi/psi are SINGLE-buffer in-place recursions: their newest value IS
            # the array content, so the correct carry is to leave them untouched.

    run_chunked_band_save(
        grid=grid, bw=bw, sim_dtype=sim_dtype, n_comp=1, n_band=n_band_local,
        load_sources=_load_sources, zero_receivers=_zero_receivers, apply_chunk=_apply,
        pull_band=_pull_band, carry_state=_carry_state,
        # level 0 = the initial state. Marching starts at g=0 so the FIRST computed level (1)
        # carries source sample 0 -- a Blackman-Harris endpoint is ~6.6e-5, NOT zero; the
        # historical g=1 start silently dropped it (caught 2026-07-31 by the truth gate).
        # level0_row DROPPED (2026-08-15): it masked the GLOBAL-shaped mask against a field
        # array that is rank-LOCAL under MPI (`boolean index did not match ... 39 vs 77`), and
        # it was redundant anyway -- run_chunked_band_save already zero-fills level 0, and a
        # band forward starts from rest, so level 0 IS zeros (verified on a single-rank store).
        desc="Forward save-band (chunked)")
    last_new, last_sec = state['last_new'], state['last_sec']

    # --- reconstruction seeds (shared contract, seed_levels=2): ONE file, layout
    #     (seed_levels, n_comp, *padded_shape); [0] = newest level p^nt, [1] = p^{nt-1} ---
    bw.seed_trim = int(dFD.get('pml_width', 0))
    BandSeed.capture([[last_new], [last_sec]], ('p',), sim_dtype, 2,
                     trim=bw.seed_trim).save(bw.seed_path())
    fill_band_manifest(
        bw,
        components=('p',),                              # engine pins the component set
        seed_levels=2,                                  # 2nd-order-in-time: two seed levels
        variant='acoustic_cpml',
        engine='acoustic',                              # store identity (O15)
        fd_order=int(dFD.get('FD_space_order', 2)),
        band_width=band_width,
        strip_extension=int(getattr(bw, 'strip_extension', 0)),   # O19 (0 for a shell)
        strip_inset=int(getattr(bw, 'strip_inset', 0)),           # O21 (0 for a shell)
        # GLOBAL band_points plus the per-rank column ranges (band_mpi_layout). Recording the
        # LOCAL count here -- which is what this line did for one afternoon -- makes a 2-rank
        # store look exactly like a complete store with half the points.
        **band_mpi_layout(_blo, _bhi),
        dtype=np.dtype(sim_dtype),
        shape=tuple(int(s) for s in grid.shape),
        spacing=tuple(float(s) for s in grid.spacing),
        origin=tuple(float(o) for o in grid.origin),
        nt=int(nt), dt=float(grid.dt),
        pml_width=int(pml_width), pml_faces=list(dFD.get('pml_faces', [])),
        grid_fid=dFD.get('Grid_fid'), materialgrid_fid=dFD.get('MaterialGrid_fid'),
        source_fid=dFD.get('source_fid'))
    mpi_print(f"  effective boundary saved: {n_band} band pts x {nt + 1} levels -> {bw.band_path()}")


def acoustic_equations_devito_CPML(dFD: dict, grid: Grid, materials: MaterialGrid,
                                   sources: AcquisitionPhysicalSpace = None,
                                   receivers: AcquisitionPhysicalSpace = None,
                                   record_wavefield_params: WavefieldParams = None,
                                   record_wavefield_slices_params: WavefieldSliceParams = None,
                                   boundary_wavefield_params=None,
                                   frequency_wavefield_params=None,
                                   sim_dtype=np.float32):
    """3D constant-density acoustic FDTD (2nd-order in time) with CPML.

    ONE forward pass can emit ANY combination of outputs: receiver data (``receivers``),
    full-volume snapshots (``record_wavefield_params``), 2D slices
    (``record_wavefield_slices_params``), and the effective-boundary band for source-wavefield
    reconstruction / RTM (``boundary_wavefield_params`` -> band + seeds + manifest on disk).
    NOTE: requesting ``boundary_wavefield_params`` REQUIRES a point source (sources set,
    source_type='point') -- else it raises and records nothing -- because the boundary store is
    only reconstructable to machine precision by re-injecting that same point source in reverse.

    Staggered split-Laplacian form (Yang et al. 2016, Eqs. 8/13-15), generalized to
    3D. Pressure ``p`` lives on the node grid; per axis the first-derivative pass
    ``Aw = d_w p`` lands a half-cell away (staggered in w), and the second pass
    ``Pw = d_w Aw`` lands back on the node. CPML memory variables Phi_w (first pass)
    and Psi_w (second pass) are updated only on the PML SubDomains; the interior runs
    the cheap plain stencil. Outside the PML kappa=1 and Phi/Psi=0, so the scheme
    reduces to d2p/dt2 = v^2 * lap(p).
    """
    t_start = time.time()
    rank = get_mpi_rank()

    # The grid is ALWAYS a length-3 shape; axes of length 1 are invariant and collapsed out of the
    # Devito grid by build_acoustic_cpml_workspace (1D/2D/3D from one program). Require at least one
    # active axis.
    if len(grid.shape) != 3 or all(s <= 1 for s in grid.shape):
        raise ValueError(f"Expected a 3-length grid shape with >=1 active axis, got {tuple(grid.shape)}.")

    # --- Density guard: this solver is constant-density only. ---
    if not materials.is_constant_density:
        raise NotImplementedError(
            "acoustic_equations_devito_CPML supports CONSTANT density only "
            "(a non-uniform density tensor was supplied).")

    valid_components = {'p'}
    for acq in (sources, receivers):
        if acq is not None:
            for comp in acq.waveforms.keys():
                if comp not in valid_components:
                    raise ValueError(f"Acoustic acquisition supports only {valid_components}, got '{comp}'.")

    # --- Boundary-wavefield recording requires a POINT source. The saved boundary store exists
    #     ONLY to be reconstructed later by the backward reconstruction, which reaches machine
    #     precision ONLY by symmetrically RE-INJECTING the same point source in reverse. So if a
    #     boundary store is requested, the forward MUST be driven by a point source -- otherwise
    #     the boundary would be un-reconstructable, so we refuse to record it and stop. ---
    if boundary_wavefield_params is not None:
        if sources is None or dFD.get('source_type', 'point') != 'point':
            raise ValueError(
                "boundary_wavefield recording requires a POINT source (sources must be set and "
                "source_type='point'): the boundary store is only reconstructable to machine "
                "precision when the forward is driven by the same point source the reverse "
                "re-injects. No boundary_wavefield was recorded." + f" Got source_type={dFD.get('source_type', 'point')!r}: a source footprint (O107) is not undone by this reverse route.")

    # --- Shared workspace (grid + subdomains + vel2 + CPML arrays + fields) ---
    ws = build_acoustic_cpml_workspace(dFD, grid, materials, sources, sim_dtype)
    devito_grid = ws['devito_grid']
    p = ws['p']
    dt2, vel2 = ws['dt2'], ws['vel2']
    time_range = ws['time_range']

    # Optional standing-wave initial condition (boundary-free convergence/dispersion
    # benchmarks). No-op unless dFD['initial_field'] is provided.
    seed_initial_pressure(p, grid, dFD, sim_dtype)

    # ---------------------------------------------------------------
    # E0. Effective-boundary band save (high-performance receiver + chunk + async disk path).
    #     Uses STORED-Pw forward eqs (NOT pinline) so the reverse reconstruction's in-op band
    #     overwrite stays bit-exact reversible. Writes band + seeds + manifest; returns.
    # ---------------------------------------------------------------
    if boundary_wavefield_params is not None:
        if record_wavefield_params is not None or record_wavefield_slices_params is not None:
            raise NotImplementedError(
                "boundary_wavefield_params (chunked band save) does not support simultaneous "
                "full/slice snapshots (the chunked driver does not retain intermediate full frames).")
        if receivers is not None:
            raise NotImplementedError(
                "boundary_wavefield_params (chunked band save) does not yet record receivers; "
                "run the obs-data forward separately, or extend the chunked driver.")
        if frequency_wavefield_params is not None:
            raise ValueError(
                "boundary_extractions (chunked band save) cannot be combined with frequency_wavefield_extractions "
                "in one run: the chunked driver bypasses the ordinary march. Run them "
                "separately. (Until 2026-08-13 this combination was silently dropped on "
                "some engines -- audit S2#8; the contract is honour or refuse.)")
        # the band path needs the stored-Pw equation set; ask the BUILDER for it (six-key
        # contract, 2026-08-14) rather than re-deriving equations beside the workspace
        ws = build_acoustic_cpml_workspace(dFD, grid, materials, sources, sim_dtype,
                                           stored_pw=True)
        run_forward_save_band_chunked(ws, ws['eqs'], grid, sources, dFD,
                                      boundary_wavefield_params, sim_dtype)
        mpi_print(f"Total acoustic CPML simulation runtime: {time.time() - t_start:.4f} s")
        return None

    # Forward CPML equations for normal modelling (pinline divergence, ~1.23x faster);
    # the workspace already carries them (six-key contract).
    eqs = ws['eqs']

    # ---------------------------------------------------------------
    # E. Sources and receivers
    # ---------------------------------------------------------------
    field_map = {'p': p}
    ad = tuple(ws['active_dims'])              # 1D/2D/3D from one program
    scaling_for = lambda comp: dt2 * vel2     # p^{n+1} += dt^2 v^2 f / dV
    src_term = build_source_terms(sources, field_map, devito_grid, time_range,
                                   grid, dFD, scaling_for, sim_dtype, name_prefix='',
                                   active_dims=ad, sign=+1.0, stagger_compensate=False)
    rec_term, receivers_devito = build_receiver_terms(receivers, field_map, devito_grid, time_range,
                                                      active_dims=ad)

    # ---------------------------------------------------------------
    # F. Compile and run
    # ---------------------------------------------------------------
    mpi_print("Compiling 3D acoustic CPML Operator...")
    _slc_eqs = build_slice_chunk_buffers(dFD, record_wavefield_slices_params, field_map,
                                         devito_grid, list(ad), sim_dtype)
    # ON-THE-FLY DFT: read-only Inc accumulators appended to the SAME stencil -- the field
    # update is untouched, so a run with this channel marches bit-identically to one without.
    # ``pad`` is what lets the DFT channel anchor a STRIDED accumulator on the model grid
    # rather than on the padded array; without it a stride > 1 is refused rather than
    # silently shifted by (pml_width mod stride) cells.
    _pw, _pf = int(dFD.get('pml_width', 0) or 0), tuple(dFD.get('pml_faces', ()) or ())
    _pad = tuple((_pw if f'{ax}-' in _pf else 0, _pw if f'{ax}+' in _pf else 0)
                 for ax in ('x', 'y', 'z'))
    _dft_eqs, _dft_handles = build_dft_accumulators(frequency_wavefield_params, field_map,
                                                    devito_grid, grid, sim_dtype, pad=_pad)
    dFD['_dft_active'] = bool(_dft_eqs)   # the tail of run_and_stream must finish the march
    op = Operator(eqs + src_term + rec_term + _slc_eqs + _dft_eqs)
    if dFD.get('QC_save_compiled_code', False) and rank == 0:
        with open("compiled_acoustic_operator_3D_CPML.c", "w") as f:
            f.write(str(op.ccode))

    # flush cadence: the acoustic params carry it (the local run_and_stream used to read it);
    # the shared implementation takes it from dFD.
    _flush_iv = DEFAULT_PERIODIC_FLUSH_INTERVAL
    for _wp in ((record_wavefield_params if isinstance(record_wavefield_params, (list, tuple))
                 else [record_wavefield_params]) +
                (record_wavefield_slices_params if isinstance(record_wavefield_slices_params, (list, tuple))
                 else [record_wavefield_slices_params])):
        if _wp is not None and getattr(_wp, 'periodic_flush_interval', None):
            _flush_iv = int(_wp.periodic_flush_interval)
            break
    dFD = {**dFD, 'periodic_flush_interval': _flush_iv}
    run_and_stream(op, grid, devito_grid, field_map, list(ad),
                    record_wavefield_params, record_wavefield_slices_params,
                    source_wavefield_params=None, dFD=dFD, sim_dtype=sim_dtype,
                    receivers=receivers, autotune=('aggressive', 'runtime'))

    if _dft_handles:
        sink = dFD.get('_memory_sink')
        harvested = harvest_dft_accumulators(_dft_handles, frequency_wavefield_params, grid)
        if sink is not None:
            sink['frequency_streams'] = None if harvested is None else [harvested]

    mpi_print(f"Total acoustic CPML simulation runtime: {time.time() - t_start:.4f} s")

    if receivers is not None:
        return gather_receiver_data(receivers, receivers_devito, list(ad))
    return None


def run_forward(dFD, grid, materials, sources, receivers,
                record_wavefield_params=None, record_wavefield_slices_params=None,
                boundary_wavefield_params=None, frequency_wavefield_params=None,
                sim_dtype=np.float32):
    """Single entry point of the acoustic forward executor (one PDE variant today)."""
    return acoustic_equations_devito_CPML(
        dFD=dFD, grid=grid, materials=materials, sources=sources, receivers=receivers,
        record_wavefield_params=record_wavefield_params,
        record_wavefield_slices_params=record_wavefield_slices_params,
        boundary_wavefield_params=boundary_wavefield_params,
        frequency_wavefield_params=frequency_wavefield_params, sim_dtype=sim_dtype)


def checkpoint_source_wavefield(dFD, grid, materials, sources, sim_dtype, c=None,
                                save_times=None, rec_idx=None, reverse_step_callback=None,
                                rec_acq=None, cp=None, capture_only=False,
                                checkpoint_backend='ram', checkpoint_dir=None):
    """ROUTE 'checkpoint': hand out the forward SOURCE (pressure) wavefield in DESCENDING order from
    a handful of checkpoints plus forward recompute (Griewank & Walther 2000 / Symes 2007), 1D/2D/3D.

    NOT reverse-time stepping: every emitted frame is a FORWARD recompute, so it is bit-identical to
    the forward. The acoustic pressure is time_order=2, so the checkpointed state is the FULL p ring
    (two live frames) plus the CPML memory phi/psi (A/P are recomputed each step from p, so they need
    no checkpoint). Storage host-RAM full states (backend agnostic); recompute ~O(nt log nt).

    Returns {'frames' {t: p^t}, 'trace', 'checkpoint_budget', 'peak_checkpoints',
    'recompute_steps'}."""
    if sources is None:
        raise ValueError("source reconstruction needs sources= (the source the forward used).")
    nt = int(grid.nt)
    ws = build_acoustic_cpml_workspace(dFD, grid, materials, sources, sim_dtype)
    eqs = ws['eqs']                         # pinline forward (same as normal modelling)
    p, dt2, vel2 = ws['p'], ws['dt2'], ws['vel2']
    dg, labels = ws['devito_grid'], ws['labels']
    ad = tuple(ws['active_dims'])
    vol = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2])

    # the recompute operator = the acoustic forward with the SAME source (global-time PointSource)
    time_range = TimeAxis(start=0, step=grid.dt, num=nt)
    src_terms = []
    payload_dtype = source_payload_dtype(sources, sim_dtype)   # O108
    for comp, wav in sources.waveforms.items():
        if isinstance(wav, SharedWaveform):          # O106: same coupling, no (nt, npoint) array
            src_terms += shared_waveform_injection(
                wav.astype(payload_dtype), _as_numpy(sources.locations)[:, ad].astype(np.float64), dg,
                f'ck{comp}', p.forward, dt2 * vel2 * vol, wav_name=f'ck_{comp}')
            continue
        cs = PointSource(dtype=np.float64, name=f'ck_{comp}', grid=dg, time_range=time_range,
                         npoint=np.asarray(sources.locations).shape[0])
        cs = ColoredSparse(cs)   # O133: coloured injection (deterministic sums)
        cs.coordinates.data[:] = _as_numpy(sources.locations)[:, ad]
        cs.data[:] = _as_numpy(wav, dtype=payload_dtype)
        src_terms += cs.inject(field=p.forward, expr=cs * (dt2 * vel2 * vol))
    rec_term, receivers_devito = ([], None)
    if rec_acq is not None:
        rec_term, receivers_devito = build_receiver_terms(rec_acq, {'p': p}, dg, time_range,
                                                          active_dims=ad)
    op = Operator(eqs + src_terms + rec_term, name='AcousticCheckpointFwd',
                  opt=('advanced', dFD.get('devito_opt_options', {}) or {}))

    # state that fully determines a leapfrog restart: the p ring + the stateful CPML memory
    state_fields = [p] + list(ws['cpml_memory_fields'])
    aux_fields = [ws['A'][a] for a in labels] + ([ws['P'][a] for a in labels] if 'P' in ws else [])

    if c is None:
        c = max(1, int(np.ceil(np.log2(max(2, nt)))))
    save_set = {int(t) for t in (save_times or [])}
    probe_ijk = None if rec_idx is None else tuple(int(rec_idx[i]) for i in ad)

    # ---- SHARED STORE (2026-08-15). This engine kept its own host-RAM checkpoint storage until
    # today, and with it its own copy of the MPI local/global defect: revolve's host path reads
    # `np.asarray(f.data)` (rank-LOCAL) and restores with `f.data[:] = arr` (GLOBAL indices).
    # Converging onto PackedCheckpointStore fixes that, and brings backend='disk' with it.
    # time_frames=2 / time_modulo=3: acoustic is SECOND order, buffered `data[t % 3]`, so the
    # complete state is the PAIR (t, t-1) -- one frame would silently restart from half a state.
    # Every field is stored 'full' rather than psi-slabbed: which of phi/psi are provably zero
    # outside the PML has not been established for this engine, and guessing would corrupt a
    # restore without raising.
    _active_shape = tuple(np.asarray(p.data[0]).shape)
    _store = PackedCheckpointStore(
        n_slots=int(c) + 4, state_kinds=list(ws['state_kinds']),
        field_shape=_active_shape, pml_width=int(dFD.get('pml_width', 0)),
        pml_faces=tuple(dFD.get('pml_faces', [])), dtype=sim_dtype,
        backend=checkpoint_backend, directory=checkpoint_dir,
        decomposition=local_field_decomposition(state_fields[0], _active_shape),
        time_frames=2, time_modulo=3)
    # O136 P4b: inside a rank_local_memory_storage scope (a Jacobian builder asking for internal
    # storage), record where this rank's block of 'p' sits; the emitted frames are that block.
    # A no-op outside a scope; the public verb refuses MPI frames before reaching here.
    record_rank_local_boxes({'p': p}, ['p'])

    def _zero():
        for f in state_fields + aux_fields:
            f.data[:] = 0.0

    # (The unconditional "clean TRUTH pass" that used to run here was DELETED 2026-08-14 --
    # see the matching note in elastic_iso/forward_propagators.py. A reconstruction executor reconstructs; QC
    # that needs a forward reference is a separate caller that runs both verbs and compares.)

    frames = {}
    trace = np.full(nt + 1, np.nan, dtype=np.float64)

    def emit(t):
        if t in save_set:
            frames[t] = np.asarray(p.data[t % 3]).copy()
        if probe_ijk is not None:
            trace[t] = float(np.asarray(p.data[t % 3])[probe_ijk])
        if reverse_step_callback is not None:
            reverse_step_callback(t, np.asarray(p.data[t % 3]))

    stats = {}
    t0 = time.time()
    if capture_only:
        levels = checkpoint_levels(nt, c)
        _zero()
        capture_checkpoint_levels(op, state_fields, _store, levels, nt, grid.dt, cp=cp)
        mpi_print(f"  Acoustic checkpoint capture: {len(levels)} levels of nt={nt}, "
                  f"backend={checkpoint_backend}")
        return {'frames': {}, 'trace': trace,
                'receivers': (gather_receiver_data(rec_acq, receivers_devito, list(ad))
                              if rec_acq is not None else None),
                'checkpoint_budget': len(levels), 'peak_checkpoints': len(levels),
                'recompute_steps': 0}
    if cp is not None and getattr(cp, '_store', None) is not None:
        _zero()
        replay_checkpoint_segments(op, state_fields, cp, sorted(save_set), nt, grid.dt, emit,
                                   cover_all=(rec_acq is not None))
        stats = {'peak': len(cp._levels), 'recompute': 0}
    else:
        # O136 P4b (2026-10-07): hand revolve the rank-aware store built above. It was built since
        # 2026-08-15 but never passed, so this route still took revolve's host-copy fallback, which
        # captures rank-LOCAL data and restores it through devito's GLOBAL-index setter -- under MPI
        # the non-root ranks raised and rank 0 hung in a halo exchange (O136 inventory note A).
        # The store restores through each rank's local view; at one rank it restores the same two
        # p frames (t, t-1) and the memory fields that the host copy did (the third p slot is
        # overwritten before it is read by the leapfrog), so the frames are bitwise unchanged
        # (gate G7/G8 of evidence_O136_P4b).
        revolve_sweep(op, state_fields, nt, int(c), grid.dt, emit, store=_store, stats=stats)
    mpi_print(f"  Acoustic checkpointing (revolve, host full-state): c={c}, peak {stats['peak']} live, "
              f"recompute {stats['recompute']} steps (nt={nt}), active_dims={ad}; {time.time()-t0:.2f} s")
    rec_out = (gather_receiver_data(rec_acq, receivers_devito, list(ad))
               if rec_acq is not None else None)
    return {'frames': frames, 'trace': trace, 'receivers': rec_out,
            'checkpoint_budget': int(c), 'peak_checkpoints': stats['peak'],
            'recompute_steps': stats['recompute']}


__all__ = [
    'run_forward', 'acoustic_equations_devito_CPML', 'checkpoint_source_wavefield',
]
