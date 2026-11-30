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

"""The FORWARD executor of the telegrapher Devito engine (architecture 2026-07-13).

Scalar damped-wave equation  mu*eps*E_tt + mu*sigma*E_t - Lap(E) = S,  absorbed by an
artificial-conductivity sponge (pml_R0 target). Dimension-generic (1D/2D/3D via active_dims).
Owns the solver + the run_forward entry point.

Layering contract: imports the physics layer (telegrapher/forward_utils.py), containers, devito_utils
and mpi_init -- NEVER the adjoint executor and NEVER the user layer.
"""

import os
import time
import numpy as np
from GeoHawk.simulations.injection_coloring import ColoredSparse
from tqdm import tqdm
from devito import (
    Grid as DevitoGrid, Eq, Function, Operator, SparseTimeFunction, TimeFunction, solve)
from GeoHawk.mpi_init import collective_guard, get_mpi_rank, mpi_print
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, Grid, WavefieldParams, WavefieldSliceParams, _as_numpy)
from GeoHawk.simulations.common.forward_utils import strip_line_mask
try:
    from examples.seismic import TimeAxis, PointSource
except ImportError:                     # pragma: no cover
    TimeAxis = PointSource = None
from GeoHawk.simulations.devito_utils import (
    AsyncChunkReader, AsyncChunkWriter, _rebuild_acquisition, build_dft_accumulators,
    build_receiver_terms, build_slice_chunk_buffers, build_source_terms, harvest_dft_accumulators,
    initial_field, local_field_decomposition, mpi_gather_receiver_data, record_rank_local_boxes,
    run_and_stream, source_payload_dtype)
from GeoHawk.simulations.common.forward_utils import (
    BandSeed, PackedCheckpointStore, boundary_band_mask, capture_checkpoint_levels,
    checkpoint_levels, fill_band_manifest, replay_checkpoint_segments, resolve_band_width,
    run_chunked_band_save)
from GeoHawk.simulations.common.forward_utils import MaterialGrid, sponge_damping_profile
from GeoHawk.simulations.telegrapher.forward_utils import (
    build_telegrapher_workspace, injection_scaling)


def telegrapher_equation_devito_damp_BC(dFD: dict, grid: Grid, materials: MaterialGrid,
                                sources: AcquisitionPhysicalSpace=None, 
                                receivers: AcquisitionPhysicalSpace=None, 
                                record_wavefield_params: WavefieldParams=None, 
                                source_wavefield_params: WavefieldParams=None,
                                record_wavefield_slices_params: WavefieldSliceParams=None,
                                frequency_wavefield_params=None,
                                sim_dtype=np.float32) -> None:
    """
    Solves the 3D telegrapher's equation using Devito with simple damping boundary conditions.
    The telegrapher's equation is given by:
        mu * epsilon * d^2E/dt^2 + mu * sigma * dE/dt - Laplacian(E) = S

    where E is the electric field, mu is the magnetic permeability, epsilon is the electric permittivity, sigma is the conductivity, and S is the source term.  
    The damping boundary condition is implemented by adding an artificial conductivity profile (sigma) that increases towards the boundaries of the domain, effectively absorbing outgoing waves and minimizing reflections.
    Its strength is set from a TARGET reflection coefficient ``dFD['pml_R0']`` (the same
    input convention as ``maxwell_equations_lossy``) via ``sponge_damping_profile``; the
    legacy ``dFD['sigma_max']`` key is no longer used. Because this is a scalar
    electric-loss-only sponge (not a matched/stretched-coordinate PML), the achieved
    reflection is somewhat higher than ``pml_R0`` (R0 is a design target).
    Parameters:
    - dFD: Dictionary containing all simulation parameters and file paths.
    - grid: Grid object defining the spatial and temporal discretization.
    - materials: MaterialGrid object containing the spatial distribution of material properties (epsilon, mu, sigma).
    - sources: AcquisitionPhysicalSpace object containing source locations and waveforms (optional).
    - receivers: AcquisitionPhysicalSpace object containing receiver locations and waveforms (optional).
    - record_wavefield_params: WavefieldParams object defining parameters for wavefield recording (optional).
    - source_wavefield_params: WavefieldParams object defining parameters for source wavefield recording (optional).

    Returns:
    - If receivers are provided: An AcquisitionPhysicalSpace object with the recorded waveforms at the receiver locations.
    - If no receivers are provided: None (the function will still run the simulation but won't return any recorded data).

    Note: 
    The function will print runtime information for each step of the simulation process, including the application of damping boundary conditions, PDE definition, IO processes, compilation, and execution.
    """

    t_start = time.time()
    rank = get_mpi_rank()

    # ---------------------------------------------------------
    # 0. Check inputs and print warnings for unsupported features in this implementation
    # ---------------------------------------------------------
    # Check if the user requested any invalid components in sources, receivers and wavefields
    valid_components = {'E'}

    # 1. Check Source components
    if sources is not None:
        for comp in sources.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"Invalid component '{comp}' in sources. Must be one of {valid_components}.")

    # 2. Check Receiver components
    if receivers is not None:
        for comp in receivers.waveforms.keys():
            if comp not in valid_components:
                raise ValueError(f"Invalid component '{comp}' in receivers. Must be one of {valid_components}.")

    # 3. Check Wavefield Recording components
    wavefield_params_list = [
        ('record_wavefield_params', record_wavefield_params),
        ('source_wavefield_params', source_wavefield_params),
        ('record_wavefield_slices_params', record_wavefield_slices_params)
    ]

    for name, wp in wavefield_params_list:
        if wp is not None:
            # Check the components requested for recording
            for comp in wp.components:
                if comp not in valid_components:
                    raise ValueError(f"Invalid component '{comp}' in {name}. Must be one of {valid_components}.")

    ###########################################################
    # --- A+B. Workspace (sponge + grid + materials + stencil) --------------
    # Single source of truth: telegrapher.forward_utils.build_telegrapher_workspace,
    # shared VERBATIM with the boundary-band saver. See the builder for the sponge
    # (pml_R0 design-target) and injection-scaling notes.
    ###########################################################
    ws = build_telegrapher_workspace(dFD, grid, materials, sim_dtype)
    devito_grid, active_dims = ws['devito_grid'], ws['active_dims']
    E, field_map, scaling_for = ws['E'], ws['field_map'], ws['scaling_for']
    mpi_print(f"Active dimensions: {active_dims}")
    t_A = time.time()
    mpi_print(f"Step A+B (workspace) runtime: {t_A - t_start:.6f} s")

    # 2.2 Define time axis (needs the sources' t0, so it stays with the solver)
    t0 = sources.t0 if sources is not None else 0.0
    mpi_print(f"Time axis: start={t0} seconds, dt={grid.dt} seconds, nt={grid.nt} steps")
    time_range = TimeAxis(start=t0, step=grid.dt, num=grid.nt)

    t_B = time.time()
    mpi_print(f"Step B runtime: {t_B - t_A:.6f} s")

    ###########################################################
    # --- C. IO Processes: Sources and Receivers in Devito ---
    ###########################################################
    src_term = build_source_terms(sources, field_map, devito_grid, time_range,
                                   grid, dFD, scaling_for, sim_dtype,
                                   active_dims=active_dims, sign=+1.0)
    # sample_forward=False: the telegrapher reads E at the CURRENT time level (one step earlier
    # than the Maxwell solvers, which read field.forward). Kept as-is so existing traces do not shift.
    rec_term, receivers_devito = build_receiver_terms(receivers, field_map, devito_grid, time_range,
                                                       active_dims=active_dims, sample_forward=False)

    t_C = time.time()
    mpi_print(f"Step C runtime: {t_C - t_B:.6f} s")
    ###########################################################
    # --- D. Compilation ---
    ########################################################### 
    mpi_print("Compiling and running Devito Operator for Telegrapher's Equation...")
    # Compile the Devito Operator with the PDE stencil and source/receiver terms
    opt_options = dFD.get('devito_opt_options', {})
    _slc_eqs = build_slice_chunk_buffers(
        dFD, record_wavefield_slices_params, field_map, devito_grid,
        locals().get('active_dims'), sim_dtype)
    # ON-THE-FLY DFT: read-only Inc accumulators appended to the SAME stencil -- the field
    # update is untouched, so a run with this channel marches bit-identically to one without.
    # the pad is what anchors a strided saved lattice on the MODEL grid rather than on
    # the padded array; without it a stride > 1 is refused rather than silently shifted
    # by (pml_width mod stride) cells. The telegrapher field is a SCALAR on the node, so
    # unlike Maxwell it needs no companion lattices -- only the anchor.
    _pw, _pf = int(dFD.get('pml_width', 0) or 0), tuple(dFD.get('pml_faces', ()) or ())
    _pad = tuple((_pw if f'{ax}-' in _pf else 0, _pw if f'{ax}+' in _pf else 0)
                 for ax in ('x', 'y', 'z'))
    _dft_eqs, _dft_handles = build_dft_accumulators(frequency_wavefield_params, field_map,
                                                    devito_grid, grid, sim_dtype, pad=_pad)
    dFD['_dft_active'] = bool(_dft_eqs)   # the tail of run_and_stream must finish the march
    op = Operator(ws['eqs'] + src_term + rec_term + _slc_eqs + _dft_eqs,
                  name='TelegrapherDampBC', opt=('advanced', opt_options))

    # Save the generated C code for debugging/visualization if the flag is set in dFD
    if dFD.get('QC_save_compiled_code', False) and rank == 0:
        c_code = str(op.ccode)
        with open("compiled_telegrapher_operator.c", "w") as f:
            f.write(c_code)
        mpi_print("Saved the compiled C code to 'compiled_telegrapher_operator.c' for debugging/visualization.")

    t_D = time.time()
    mpi_print(f"Step D runtime (Compilation): {t_D - t_C:.6f} s")

    ###########################################################
    # --- E. Execution ---
    ###########################################################

    # Optional plane-wave INITIAL CONDITION (field pre-load; for dispersion validation).
    # No-op unless dFD['initial_field'] is set.
    initial_field(field_map, grid, dFD, sim_dtype, active_dims=active_dims)

    # Run the operator (optionally streaming wavefield snapshots to memmaps) and
    # stitch the per-rank files into global arrays.  The helper returns the
    # post-execution timestamp so Step E (exec) and Step F (stitch) stay separable.
    t_E = run_and_stream(
        op, grid, devito_grid, field_map, active_dims,
        record_wavefield_params, record_wavefield_slices_params,
        source_wavefield_params, dFD, sim_dtype, receivers,
        autotune=dFD.get('devito_autotune', None),
    )

    if _dft_handles:
        _sink = dFD.get('_memory_sink')
        _harvested = harvest_dft_accumulators(_dft_handles, frequency_wavefield_params, grid)
        if _sink is not None:
            _sink['frequency_streams'] = None if _harvested is None else [_harvested]

    t_F = time.time()

    ###########################################################
    # --- G. Return Results ---
    ###########################################################  
    mpi_print("\n--- Runtime Summary ---")
    mpi_print(f"Step A+B (workspace):      {t_A - t_start:.6f} s")
    mpi_print(f"Step C (IO Processes):     {t_C - t_A:.6f} s")
    mpi_print(f"Step D (Compilation):      {t_D - t_C:.6f} s")
    mpi_print(f"Step E (Execution):        {t_E - t_D:.6f} s")
    mpi_print(f"Step F (Stitch):           {t_F - t_E:.6f} s")
    mpi_print(f"Total Runtime:             {t_F - t_start:.6f} s")
    mpi_print("-----------------------\n")

    if receivers is not None:
        return mpi_gather_receiver_data(receivers, receivers_devito, active_dims)
    else:
        return None


def telegrapher_forward_save_band_chunked(dFD, grid, materials, sources, bw, sim_dtype):
    """Effective-boundary band save for the telegrapher forward (Yang, Gao & Wang 2014 store;
    shared BoundaryBandParams contract). Mirrors the acoustic chunked saver -- the telegrapher is
    the SAME 2nd-order-in-time scalar case (E ring-buffered over 3 slots, seed_levels=2), only
    SIMPLER: the sponge absorber is stateless (a sigma Function), so the chunk continuation carries
    just the two newest E frames (no CPML phi/psi).

    Writes, per the shared contract:
      band.npy  (nt+1, n_comp=1, band_points)   the E shell at every level (levels 0,1 = initial state)
      seeds.npy (seed_levels=2, 1, *padded_shape)  [0] = E^nt, [1] = E^{nt-1}
      manifest  components=('E',), seed_levels=2, variant='telegrapher_damp'
    """
    # resolve (and, for band_kind='strip', REFUSE) before the workspace is built, so a refusal
    # happens before anything at all is written or allocated (second read, 2026-09-02).
    band_width = resolve_band_width(bw, int(dFD.get('FD_space_order', 2)), engine='telegrapher')
    ws = build_telegrapher_workspace(dFD, grid, materials, sim_dtype)
    E, devito_grid = ws['E'], ws['devito_grid']
    mu_func, eps_func = ws['mu_func'], ws['eps_func']
    ad = tuple(ws['active_dims'])
    nt = int(grid.nt)
    pml_width = int(dFD.get('pml_width', 0))
    n_chunk = int(bw.n_chunk)
    max_pending = int(bw.max_pending)

    active_shape = tuple(int(grid.shape[i]) for i in ad)
    active_spacing = tuple(float(grid.spacing[i]) for i in ad)
    mask = (strip_line_mask(active_shape, pml_width, bw.strip_extension, bw.strip_inset)   # O19 ext + O21 inset
            if getattr(bw, 'band_kind', 'shell') == 'strip'
            else boundary_band_mask(active_shape, pml_width, band_width))
    idx = np.argwhere(mask)
    n_band = int(len(idx))
    coords = (idx * np.array(active_spacing, dtype=np.float64)).astype(np.float64)

    # band receiver (sampled inside the op) + chunk source with the forward's OWN injection scaling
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
    vol_scale = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2])
    npoint = sources.locations.shape[0]
    chunk_src = PointSource(dtype=np.float64, name='bsrc', grid=devito_grid,
                            time_range=TimeAxis(start=0, step=grid.dt, num=n_chunk + 1), npoint=npoint)
    chunk_src = ColoredSparse(chunk_src)   # O133: coloured injection (deterministic sums)
    chunk_src.coordinates.data[:] = _as_numpy(sources.locations)[:, ad]
    src_full = _as_numpy(sources.waveforms['E'], dtype=source_payload_dtype(sources, sim_dtype))   # (nt, npoint)
    op_terms = list(ws['eqs'])
    op_terms += chunk_src.inject(field=E.forward,                                # sign=+1, RHS-S convention
                                 expr=chunk_src * ws['scaling_for']('E') * vol_scale)   # dt^2/P, as the forward
    op_terms += band_rec.interpolate(expr=E.forward)                             # rec[t] = E^{g+t}
    op = Operator(op_terms, name='TelegrapherForwardSaveBand')

    # The marching skeleton is the SHARED driver; the closures are the telegrapher's
    # 2nd-order conventions (same as acoustic), minus any CPML memory -- the sponge is
    # stateless, so continuation carries just the two newest E frames.
    state = {}

    def _load_sources(g, steps):
        chunk_src.data[:] = 0.0
        chunk_src.data[1:steps + 1, :] = src_full[g:g + steps, :]                # absolute -> relative slots

    def _zero_receivers():
        band_rec.data[:] = 0.0

    def _apply(steps):
        op.apply(time_m=1, time_M=steps, dt=grid.dt)

    def _pull_band(steps):
        recd = np.asarray(band_rec.data)[1:steps + 1].astype(sim_dtype).copy()
        return recd[:, None, :]                                                  # (k, n_comp=1, n_band)

    def _carry_state(steps, more):
        state['last_new'] = E.data[(steps + 1) % 3].copy()                       # E^{g+steps}
        state['last_sec'] = E.data[steps % 3].copy()                             # E^{g+steps-1}
        if more:                                                                 # continuation: 2 E frames only
            E.data[:] = 0.0
            E.data[0] = state['last_sec']
            E.data[1] = state['last_new']

    run_chunked_band_save(
        grid=grid, bw=bw, sim_dtype=sim_dtype, n_comp=1, n_band=n_band,
        load_sources=_load_sources, zero_receivers=_zero_receivers, apply_chunk=_apply,
        pull_band=_pull_band, carry_state=_carry_state,
        # Row 0 = the initial state E^0. Marching starts at g = 0 so that level 1 is COMPUTED
        # from source sample 0 (a BH window endpoint is ~6e-5, not exactly zero -- skipping it
        # leaves a ~1e-6 relative mismatch against the plain forward).
        level0_row=lambda: np.asarray(E.data[0])[mask][None, None, :].astype(sim_dtype).copy(),
        desc="Telegrapher save-band (chunked)")
    last_new, last_sec = state['last_new'], state['last_sec']

    bw.seed_trim = int(dFD.get('pml_width', 0))
    BandSeed.capture([[last_new], [last_sec]], ('E',), sim_dtype, 2,
                     trim=bw.seed_trim).save(bw.seed_path())
    fill_band_manifest(
        bw,
        components=('E',), seed_levels=2, variant='telegrapher_damp',
        engine='telegrapher',                           # store identity (O15)
        fd_order=int(dFD['FD_space_order']),
        band_width=band_width, band_points=n_band,
        strip_extension=int(getattr(bw, 'strip_extension', 0)),   # O19 (0 for a shell)
        strip_inset=int(getattr(bw, 'strip_inset', 0)),           # O21 (0 for a shell)
        dtype=np.dtype(sim_dtype),
        shape=tuple(int(x) for x in grid.shape),
        spacing=tuple(float(x) for x in grid.spacing),
        origin=tuple(float(o) for o in grid.origin),
        nt=nt, dt=float(grid.dt),
        pml_width=pml_width, pml_faces=list(dFD.get('pml_faces', [])),
        grid_fid=dFD.get('Grid_fid'), materialgrid_fid=dFD.get('MaterialGrid_fid'),
        source_fid=dFD.get('source_fid'))
    mpi_print(f"  telegrapher effective boundary saved: {n_band} band pts x {nt + 1} levels "
              f"-> {bw.band_path()}")


def run_forward(dFD, grid, materials, sources, receivers,
                record_wavefield_params=None, source_wavefield_params=None,
                record_wavefield_slices_params=None, boundary_wavefield_params=None,
                frequency_wavefield_params=None, sim_dtype=np.float32):
    """Single entry point of the telegrapher forward executor (one PDE variant: the sponge-damped
    scalar wave). Passing ``boundary_wavefield_params`` switches the run to the chunked
    effective-boundary save (it cannot be combined with receivers or wavefield snapshots), which
    is what the reconstruction verbs later consume."""
    if boundary_wavefield_params is not None:
        if sources is None:
            raise ValueError("boundary-band save needs the point source (it is re-injected "
                             "symmetrically by the future reconstruction).")
        if receivers is not None or record_wavefield_params is not None \
                or record_wavefield_slices_params is not None or source_wavefield_params is not None:
            raise ValueError("boundary_wavefield_params (chunked band save) cannot be combined with "
                             "receivers or wavefield snapshots (same rule as the other engines).")
        if frequency_wavefield_params is not None:
            raise ValueError(
                "boundary_extractions (chunked band save) cannot be combined with "
                "frequency_wavefield_extractions in one run: the chunked driver bypasses the "
                "ordinary march. Run them separately. (Silently dropped until 2026-08-13.)")
        import numpy as _np
        if _np.any(_as_numpy(materials.sigma) != 0) and not boundary_wavefield_params.allow_lossy:
            raise ValueError("boundary-band save supports material sigma==0 only (loss-free -> "
                             "time-reversible); set allow_lossy=True to relax (validated lossy only).")
        telegrapher_forward_save_band_chunked(dFD, grid, materials, sources,
                                              boundary_wavefield_params, sim_dtype)
        return None
    return telegrapher_equation_devito_damp_BC(
        dFD=dFD, grid=grid, materials=materials, sources=sources, receivers=receivers,
        record_wavefield_params=record_wavefield_params,
        source_wavefield_params=source_wavefield_params,
        record_wavefield_slices_params=record_wavefield_slices_params,
        frequency_wavefield_params=frequency_wavefield_params, sim_dtype=sim_dtype)


# =============================================================================
# =============================================================================
#   REVERSE-TIME / RECONSTRUCTION MACHINERY (merged from telegrapher_devito_adjoint.py,
#   2026-08-01 -- the precedent of the Maxwell engine's propagator file: ONE propagator
#   file per engine; the facade VERBS pick what they need. The old "_adjoint"
#   name was doubly wrong: adj() no longer exists, and reconstruction is G^-1,
#   not G^T (the engine's own terminology rules).
# =============================================================================
# =============================================================================

"""The REVERSE-TIME / RECONSTRUCTION half of the telegrapher propagators.

Serves four of the engine's five verbs: post-stack (exploding-reflector) RTM, and the three
source-wavefield reconstruction routes (band / checkpoint / hybrid -- the hybrid verb composes
the other two at the facade). Prestack RTM and the Born adjoint do not exist on this engine.

Layering contract: imports the physics layer (telegrapher/forward_utils.py), containers, devito_utils
and mpi_init -- NEVER the user layer.
"""


def checkpoint_source_wavefield(dFD, grid, materials, sources, sim_dtype, c=None,
                                save_times=None, rec_acq=None, cp=None, capture_only=False,
                                checkpoint_backend='ram', checkpoint_dir=None):
    """MONOLITHIC uniform checkpointing for the telegrapher (2026-08-01): ONE internal forward
    captures the COMPLETE state at ~uniform levels -- the sponge is STATELESS, so two E frames
    (E^L, E^{L-1}) ARE the state -- then replays each needed segment forward. Every emitted
    frame is a forward recompute: bit-identical to the plain forward. Returns
    {'frames': {t: E^t}, 'checkpoint_levels', 'states': None}. The states live in a rank-aware
    PackedCheckpointStore (O136 P4b); 'states' is kept as a key, always None, for old readers."""
    if sources is None or dFD.get('source_type', 'point') != 'point':
        raise ValueError("checkpoint_source_wavefield needs the SAME point source the forward used.")
    from GeoHawk.simulations.devito_utils import build_source_terms
    from examples.seismic import TimeAxis
    from devito import Operator
    ws = build_telegrapher_workspace(dFD, grid, materials, sim_dtype, sponge=True)
    E, ad = ws['E'], tuple(ws['active_dims'])
    nt = int(grid.nt)
    n_c = int(c) if c else max(1, int(np.ceil(np.sqrt(nt))))
    levels = sorted(set(int(round(i * nt / n_c)) for i in range(n_c)))
    time_range = TimeAxis(start=0, step=grid.dt, num=nt)
    # sign=+1.0: the telegrapher FORWARD injects with the POSITIVE convention (see
    # run_forward in telegrapher/forward_propagators.py); the shared default is -1.0 -- a mismatch NEGATES the whole
    # linear field (caught by the bit-identity gate: replay == -truth exactly).
    src_term = build_source_terms(sources, ws['field_map'], ws['devito_grid'], time_range,
                                   grid, dFD, ws['scaling_for'], sim_dtype, active_dims=ad,
                                   sign=+1.0)
    rec_term, receivers_devito = ([], None)
    if rec_acq is not None:
        # sample_forward=False MATCHES THE FORWARD EXECUTOR (line ~156): this engine samples E,
        # not E.forward. The default (True) is one time level off, which reads as "the traces
        # nearly match at a +1 shift" -- the same class of defect as the missing
        # stagger_compensate that made elastic's checkpoint traces disagree earlier today.
        rec_term, receivers_devito = build_receiver_terms(
            rec_acq, ws['field_map'], ws['devito_grid'], time_range, active_dims=ad,
            sample_forward=False)
    op = Operator(ws['eqs'] + src_term + rec_term, name='TelegrapherCheckpointFwd')

    # SHARED STORE (2026-08-15). Until today this engine kept its complete state in a private
    # `states` dict of (E[t], E[t-1]) pairs -- correct single-rank, but it read rank-LOCAL data
    # and restored through GLOBAL indices, the same MPI defect PackedCheckpointStore had.
    # time_frames=2 / time_modulo=3: second-order, `data[t % 3]`, state is the PAIR (t, t-1).
    _ashape = tuple(np.asarray(E.data[0]).shape)
    _store = PackedCheckpointStore(
        n_slots=len(levels) + 4, state_kinds=['full'], field_shape=_ashape,
        pml_width=0, pml_faces=(), dtype=sim_dtype,
        backend=checkpoint_backend, directory=checkpoint_dir,
        decomposition=local_field_decomposition(E, _ashape),
        time_frames=2, time_modulo=3)
    # O136 P4b: inside a rank_local_memory_storage scope (a Jacobian builder asking for internal
    # storage), record where this rank's block of 'E' sits; the emitted frames are that block.
    # A no-op outside a scope; the public verb refuses MPI frames before reaching here.
    record_rank_local_boxes({'E': E}, ['E'])

    if capture_only:
        lv = checkpoint_levels(nt, c)
        E.data[:] = 0.0
        capture_checkpoint_levels(op, [E], _store, lv, nt, grid.dt, cp=cp)
        mpi_print(f"  Telegrapher checkpoint capture: {len(lv)} levels of nt={nt}")
        return {'frames': {}, 'checkpoint_levels': lv, 'states': None,
                'receivers': (mpi_gather_receiver_data(rec_acq, receivers_devito, list(ad))
                              if rec_acq is not None else None)}
    if cp is not None and getattr(cp, '_store', None) is not None:
        E.data[:] = 0.0
        fr = replay_checkpoint_segments(
            op, [E], cp, [int(t) for t in (save_times or [])], nt, grid.dt,
            lambda t: np.asarray(E.data[t % 3]).copy(),
            cover_all=(rec_acq is not None))
        return {'frames': fr, 'checkpoint_levels': list(cp._levels), 'states': None,
                'receivers': (mpi_gather_receiver_data(rec_acq, receivers_devito, list(ad))
                              if rec_acq is not None else None)}
    # O136 P4b (2026-10-07): the monolithic route now keeps its states in the rank-aware
    # PackedCheckpointStore built above instead of a private `states` dict. The dict held
    # rank-LOCAL copies and seeded the replay through devito's GLOBAL-index setter
    # (`E.data[L % 3] = states[L][0]`), so under MPI the non-root ranks raised and rank 0 hung in
    # the replay's halo exchange (O136 inventory note C). The store writes and restores through
    # each rank's local view. The march and the level set are unchanged: the capture stops at the
    # last level exactly as the dict loop did (capture_checkpoint_levels would march on to nt-1),
    # and the store restores the pair (E^L, E^{L-1}) -- the third ring slot is overwritten by the
    # leapfrog before it is read -- so the frames are bitwise those of the dict path at one rank.
    E.data[:] = 0.0
    slot_of = {}
    current = 0
    for L in levels:
        if L > current:
            op.apply(time_m=current, time_M=L - 1, dt=grid.dt)
            current = L
        slot_of[L] = _store.alloc()
        _store.write(slot_of[L], L, [E])          # (E^L, E^{L-1}); E^{-1} = 0 at L = 0 (from rest)
    times = sorted(set(int(t) for t in (save_times or [])))
    if times and (times[0] < 0 or times[-1] > nt):
        raise ValueError(f"requested levels must be in [0, {nt}]; got {times}.")
    frames = {}
    seg_of = {t: max(l for l in levels if l <= t) for t in times}
    for L in sorted(set(seg_of.values())):
        # O136 P1 + P4b: the replay is seeded from the rank-aware store (P4b), which writes each
        # rank's own block through its local view -- the global-index write that failed on some
        # ranks (P1's measured hang) is gone. The collective verdict stays around the seed anyway:
        # it is rank-local work followed by op.apply (a halo exchange), so if it ever fails on
        # some ranks, all ranks raise together instead of the others waiting. No-op on one rank.
        with collective_guard('telegrapher checkpoint replay seed'):
            E.data[:] = 0.0
            _store.read_into(slot_of[L], [E])
        current = L
        for t in [t for t in times if seg_of[t] == L]:
            if t > current:
                op.apply(time_m=current, time_M=t - 1, dt=grid.dt)
                current = t
            frames[t] = np.asarray(E.data[t % 3]).copy()
    # 'states' is None on every path now (the store owns them; no caller read the dict).
    return {'frames': frames, 'checkpoint_levels': levels, 'states': None,
            'receivers': None}


__all__ = [
    'run_forward', 'telegrapher_equation_devito_damp_BC', 'checkpoint_source_wavefield',
    'telegrapher_forward_save_band_chunked',
]
