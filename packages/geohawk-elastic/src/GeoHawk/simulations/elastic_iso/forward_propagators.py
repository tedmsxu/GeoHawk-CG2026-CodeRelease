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

"""The FORWARD executor of the elastic Devito engine (architecture 2026-07-13).

One PDE variant today: 3D isotropic velocity-stress with six-face CPML (type1
staircase layout, plus_extra fix included), no free surface. This file owns the
solver, the source-injection conventions (force sources into the velocities,
explosive/moment sources into the diagonal stresses) and the run_forward
entry point. Mathematics: workspace ELASTIC_DEVITO_PDE.md.

Layering contract: imports the physics layer (elastic_iso/forward_utils.py), containers,
devito_utils and mpi_init -- NEVER the adjoint executor and NEVER the user layer.
"""

import time
import numpy as np
import os
from GeoHawk.simulations.injection_coloring import ColoredSparse
from devito import Operator
from GeoHawk.mpi_init import mpi_print
from GeoHawk.containers import _as_numpy
from tqdm import tqdm
from devito import SparseTimeFunction, TimeFunction
from GeoHawk.mpi_init import get_mpi_rank
from GeoHawk.simulations.devito_utils import (
    _rebuild_acquisition, build_dft_accumulators, build_receiver_terms, build_slice_chunk_buffers,
    build_source_terms, harvest_dft_accumulators, resolve_footprint, run_and_stream,
    source_payload_dtype, stagger_coordinate_shift)
from GeoHawk.simulations.common.forward_utils import (
    BandSeed, band_receivers, boundary_band_mask, fill_band_manifest, resolve_band_width,
    run_chunked_band_save)
from GeoHawk.simulations.force_splice import (
    force_spliced, mark_force_rows, order_step, require_force_splice)
from devito import Grid as DevitoGrid, Eq, Function, NODE
from GeoHawk.containers import WavefieldParams
from GeoHawk.simulations.common.forward_utils import (
    PackedCheckpointStore, capture_checkpoint_levels, checkpoint_levels,
    replay_checkpoint_segments)
from GeoHawk.simulations.common.forward_utils import revolve_sweep
from GeoHawk.simulations.devito_utils import (
    local_field_decomposition, material_at_stagger, mpi_gather_receiver_data,
    record_rank_local_boxes)
try:
    from examples.seismic import PointSource
except ImportError:                     # pragma: no cover
    PointSource = None
try:                                    # TimeAxis lives with the seismic examples
    from examples.seismic import TimeAxis
except ImportError:                     # pragma: no cover
    TimeAxis = None
from GeoHawk.simulations.elastic_iso.forward_utils import (
    BW_CI, BW_COMPS, FIELD_STAGGER, MOMENT_COMPONENTS, MOMENT_TARGET, SOURCE_COMPONENTS,
    _ACTIVE_FOR_LATTICE, build_elastic_cpml_workspace, build_staggered_material_functions,
    check_on_component_lattice, elastic_forward_eqs, refuse_off_lattice_for_differentiation,
    seed_elastic_plane_wave, validate_simulation_inputs)


def _vel_rows(F):
    """The velocity-row fields of one state (for require_force_splice)."""
    return [F[c] for c in ('vx', 'vy', 'vz') if c in F]


def elastic_equations_devito_CPML(dFD, grid, materials, sources, receivers,
                                  record_wavefield_params=None,
                                  record_wavefield_slices_params=None,
                                  frequency_wavefield_params=None,
                                  sim_dtype=np.float32):
    """One forward elastic run: build workspace + equations, wire sources/receivers,
    compile ONE Operator, execute (optionally streaming snapshots).

    SOURCE SCALING HAS ONE SOURCE OF TRUTH (2026-08-25): every injection site -- this forward,
    the band-save chunked forward and the checkpoint recompute -- takes ``ws['scaling_for']``.
    It used to be built here a second time, numerically equal but separately constructed, while
    the two reconstruction routes read the workspace's copy; and those routes are exact only
    while their scaling matches this one BIT-FOR-BIT (see the note at the chunk source below).
    Two expressions that merely happen to agree drift apart the moment one side is rewritten,
    and nothing would have reported it -- so they are now one expression, not two equal ones.

    Source conventions (ELASTIC_DEVITO_PDE.md section 6, sign=+1):
      'fx'/'fy'/'fz' : body force  -> v_i    += dt * buoyancy_i(x_s) * f(t) / dV
      'p'            : moment rate -> txx,tyy,tzz each -= dt * s(t) / dV  (stress glut)
    Receivers interpolate any of the 9 raw fields at .forward (velocities land on the
    n+1/2 level, stresses on n+1 -- the registration convention is audited in the QC).
    """
    validate_simulation_inputs(grid, materials, source=sources, receivers=receivers)
    ws = build_elastic_cpml_workspace(dFD, grid, materials, sim_dtype)
    eqs = ws['eqs']
    devito_grid, F, dt = ws['devito_grid'], ws['fields'], ws['dt']
    nt = grid.nt
    time_range = TimeAxis(start=0.0, num=nt, step=dt)
    ad = tuple(ws['active_dims'])                    # 1D/2D/3D: physical axes the grid carries

    src_terms = []
    _n_force = 0        # src_terms[:_n_force] are the VELOCITY-row (body force) injections
    if sources is not None:
        wf = dict(sources.waveforms)
        unknown = set(wf) - SOURCE_COMPONENTS
        if unknown:
            raise ValueError(f"Unknown source components {sorted(unknown)}; "
                             f"valid: {sorted(SOURCE_COMPONENTS)}.")
        # --- force sources: one velocity field each ---
        force = {c: wf[c] for c in ('fx', 'fy', 'fz') if c in wf}
        if force:
            fsrc = _rebuild_acquisition(sources,
                                 waveforms=force, dt=sources.dt, nt=sources.nt,
                                 dtype=sources.dtype,
                                 footprint=resolve_footprint(sources))   # O107: carried, so a route that did not map it is caught
            fmap = {'fx': F['vx'], 'fy': F['vy'], 'fz': F['vz']}
            src_terms += build_source_terms(fsrc, fmap, devito_grid, time_range,
                                            grid, dFD, ws['scaling_for'], sim_dtype,
                                            name_prefix='f', sign=+1.0, active_dims=ad,
                                            stagger_compensate=True)
            _n_force = len(src_terms)
        # --- explosive (isotropic moment-rate) source: all three diagonal stresses ---
        # STRESS-GLUT SIGN (ELASTIC_DEVITO_PDE.md section 6.2): a POSITIVE moment rate
        # s(t)=Mdot0 is an explosion -> compression -> NEGATIVE stress increment
        # (tau_kk -= dt*s/dV). Injecting +s instead gives an IMPLOSIVE first motion --
        # the analytic-Green gate caught exactly that (num = -ana, relL2 2 -> 2e-2).
        if 'p' in wf:
            psrc = _rebuild_acquisition(sources,
                                 waveforms={'p': wf['p']}, dt=sources.dt, nt=sources.nt,
                                 dtype=sources.dtype,
                                 footprint=resolve_footprint(sources))   # O107: carried, so a route that did not map it is caught
            for tag, fld in (('xx', F['txx']), ('yy', F['tyy']), ('zz', F['tzz'])):
                src_terms += build_source_terms(psrc, {'p': fld}, devito_grid, time_range,
                                                grid, dFD, ws['scaling_for'], sim_dtype,
                                                name_prefix=f'p{tag}', sign=-1.0, active_dims=ad,
                                                stagger_compensate=True)
        # --- general moment-rate tensor: each component drives ONE stress field -------------
        # Same convention as 'p' (scaling dt, sign -1 = stress glut); 'p' is the isotropic
        # special case. No factor of 2 on the off-diagonals -- see MOMENT_COMPONENTS.
        for comp in MOMENT_COMPONENTS:
            if comp not in wf:
                continue
            msrc = _rebuild_acquisition(sources,
                                 waveforms={comp: wf[comp]}, dt=sources.dt, nt=sources.nt,
                                 dtype=sources.dtype,
                                 footprint=resolve_footprint(sources))   # O107: carried, so a route that did not map it is caught
            src_terms += build_source_terms(msrc, {comp: F[MOMENT_TARGET[comp]]}, devito_grid,
                                            time_range, grid, dFD, ws['scaling_for'], sim_dtype,
                                            name_prefix='m', sign=-1.0, active_dims=ad,
                                            stagger_compensate=True)

    rec_terms, receivers_devito = [], None
    if receivers is not None:
        rec_terms, receivers_devito = build_receiver_terms(
            receivers, {k: F[k] for k in F}, devito_grid, time_range, active_dims=ad,
            stagger_compensate=True)

    _slc_eqs = build_slice_chunk_buffers(
        dFD, record_wavefield_slices_params, dict(F), devito_grid, ad, sim_dtype)
    # ON-THE-FLY DFT: read-only Inc accumulators appended to the SAME stencil. Each of the
    # 9 fields is transformed AT ITS OWN staggered position -- U(x,f) for vz lives where vz
    # lives -- exactly as the time-domain snapshots of that component do.
    _dft_eqs, _dft_handles = build_dft_accumulators(frequency_wavefield_params, dict(F),
                                                    devito_grid, grid, sim_dtype)
    dFD['_dft_active'] = bool(_dft_eqs)   # the tail of run_and_stream must finish the march
    # ONE INJECTION ORDER FOR A BODY FORCE (FORCE-ORDER-B, user ruling 2026-10-15): the force
    # enters the velocity BETWEEN the velocity and the stress update of the same step, so the
    # stresses feel it in that same step. See GeoHawk.simulations.force_splice.
    _terms = order_step(eqs, ws.get('eqs_velocity_end'), src_terms[:_n_force],
                        src_terms[_n_force:], dFD, "elastic forward")
    require_force_splice(_terms + rec_terms + _slc_eqs + _dft_eqs, _vel_rows(F),
                         "elastic forward", steps=[_terms])
    op = Operator(_terms + rec_terms + _slc_eqs + _dft_eqs, name='ElasticCPML',
                  opt=('advanced', dFD.get('devito_opt_options', {}) or {}))
    mpi_print(f"Elastic CPML forward: nt={nt}, dt={dt:.4e}, grid={grid.shape}, "
              f"so={ws['space_order']}, active_dims={ad}, "
              f"psi={sum(1 for k in ws['state_kinds'] if k != 'full')} memory variables")
    # Optional eigenmode INITIAL CONDITION (a state pre-load, not a source). No-op unless
    # dFD['initial_field'] is set; used by the discrete-dispersion identity gate, which starts
    # the solver on a mode the scheme supports exactly and asserts it stays that mode.
    if dFD.get('initial_field'):
        seed_elastic_plane_wave(ws, grid, dFD['initial_field'], sim_dtype)
    t0 = time.time()
    run_and_stream(op, grid, devito_grid, {k: F[k] for k in F}, ad,
                   record_wavefield_params, record_wavefield_slices_params,
                   None, dFD, sim_dtype, receivers,
                   autotune=dFD.get('devito_autotune', False))
    if _dft_handles:
        _sink = dFD.get('_memory_sink')
        _harvested = harvest_dft_accumulators(_dft_handles, frequency_wavefield_params, grid)
        if _sink is not None:
            _sink['frequency_streams'] = None if _harvested is None else [_harvested]
    mpi_print(f"Elastic forward done in {time.time()-t0:.2f} s")

    if receivers is not None and receivers_devito is not None:
        from GeoHawk.simulations.devito_utils import mpi_gather_receiver_data
        gathered = mpi_gather_receiver_data(receivers, receivers_devito, ad)
        return gathered if gathered is not None else receivers
    return None


def elastic_forward_save_band_chunked(eqs, ws, grid, sources, dFD, bw, sim_dtype, rec_idx=None,
                                      rec_comp='vz'):
    """FORWARD with EFFECTIVE-BOUNDARY SAVING (Yang, Gao & Wang 2014) -- the input the 'band'
    route of source-wavefield reconstruction needs. Mathematics: ELASTIC_DEVITO_PDE.md section 7.

    The CPML field-update equations are appended to, never modified: the band save is a READ-ONLY
    set of SparseTimeFunction.interpolate() terms, so the forward stays byte-for-byte the plain
    forward. What it adds is, at EVERY time level, a thin shell ("band") of all 9 fields, plus the
    final full frame of every field ("seeds"). The reverse run then marches the exact algebraic
    inverse and restores that shell each step -- which is what makes the interior reconstruct to
    round-off.

    Runs in blocks of ``bw.n_chunk`` levels so the band buffers stay device-resident
    ((n_chunk, n_band) per component) and are flushed to a disk memmap per block; the 27 stateful
    fields (9 primary + 18 psi) are carried across blocks. The elastic engine is LOSS-FREE
    (vp/vs/rho, no attenuation), so unlike the Maxwell band route there is no sigma>0 guard and no
    exp(sigma*T/eps) amplification to worry about -- the inverse is clean.

    ``rec_idx`` (padded-grid (i,j,k)) additionally records the forward seismogram of ``rec_comp``
    at that node with the SAME SparseTimeFunction sampling the reverse probe uses, so the forward
    and reconstructed traces overlay to machine precision. Read-only; forward stays bit-identical.
    """
    F = ws['fields']
    devito_grid = ws['devito_grid']
    state_fields = ws['state_fields']
    scaling_for = ws['scaling_for']
    dt = ws['dt']
    nt = grid.nt
    ad = tuple(ws['active_dims'])                    # 1D/2D/3D: band lives on the ACTIVE (collapsed) grid
    active_shape = tuple(int(grid.shape[i]) for i in ad)
    active_spacing = tuple(float(grid.spacing[i]) for i in ad)
    pml_width = int(dFD.get('pml_width', 0))
    band_width = resolve_band_width(bw, int(dFD.get('FD_space_order', 4)), engine='elastic')
    n_chunk = min(int(bw.n_chunk), nt)
    mask = boundary_band_mask(active_shape, pml_width, band_width)
    band_rec, n_band, _ = band_receivers(devito_grid, mask, active_spacing, n_chunk, 'ebfwd', BW_COMPS)
    # MATCH build_source_terms' convention EXACTLY (it uses the full 3D spacing product even on a
    # collapsed grid): the plain forward and the checkpoint route inject with 1/(dx*dy*dz), so the
    # band-save forward and the reverse undo must too, or the reconstruction is off by a dx factor.
    vol = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2])

    # Chunk-relative point sources, scaled EXACTLY as build_source_terms does
    # (scale = scaling_for(comp) * 1/dV): a 1-ULP mismatch destroys exact reversibility.
    chunk_src, src_full = {}, {}
    if sources is not None:
        if dFD.get('source_type', 'point') != 'point':
            raise ValueError("the elastic boundary band requires source_type='point' (the source is "
                             "undone symmetrically in reverse -> machine precision)." + f" Got source_type={dFD.get('source_type', 'point')!r}: a source footprint (O107) is not undone by this reverse route.")
        unknown = set(sources.waveforms) - SOURCE_COMPONENTS
        if unknown:
            raise ValueError(f"Unknown source components {sorted(unknown)}; valid: {sorted(SOURCE_COMPONENTS)}.")
        # STAGGER COMPENSATION -- non-negotiable: the plain forward injects through
        # build_source_terms(stagger_compensate=True), so an UNCOMPENSATED chunk source would put
        # the source half a cell away and the band-save forward would no longer be the forward.
        locs0 = _as_numpy(sources.locations, dtype=np.float64)[:, ad]
        payload_dtype = source_payload_dtype(sources, sim_dtype)      # O108
        for comp, wav in sources.waveforms.items():
            # 'p' drives three NODE fields, so txx represents them for the half-cell
            # compensation; a moment component drives ITS OWN field, which for a shear
            # component is staggered on two axes -- compensating with the wrong one would put
            # the chunk source half a cell from where the plain forward put it.
            if comp == 'p':
                tgt = F['txx']
            elif comp in MOMENT_TARGET:
                tgt = F[MOMENT_TARGET[comp]]
            else:
                tgt = F[{'fx': 'vx', 'fy': 'vy', 'fz': 'vz'}[comp]]
            locs = locs0 - stagger_coordinate_shift(tgt, devito_grid, ad)
            cs = PointSource(dtype=np.float64, name=f'ebsrc_{comp}', grid=devito_grid,
                             time_range=TimeAxis(start=0, step=dt, num=n_chunk),
                             npoint=locs.shape[0])
            cs = ColoredSparse(cs)   # O133: coloured injection (deterministic sums)
            cs.coordinates.data[:] = locs
            chunk_src[comp] = cs
            src_full[comp] = _as_numpy(wav, dtype=payload_dtype)

    # Source signs MIRROR elastic_equations_devito_CPML exactly (PDE doc section 6.1):
    #   force  'f*' -> +dt*b*f/dV into the matching velocity
    #   moment 'p'  -> -dt*s/dV into EACH diagonal stress (stress-glut: an explosion COMPRESSES)
    force_inj, stress_inj = [], []
    for comp, cs in chunk_src.items():
        if comp == 'p':
            for tgt in ('txx', 'tyy', 'tzz'):
                stress_inj += cs.inject(field=F[tgt].forward, expr=-cs * scaling_for('p') * vol)
        elif comp in MOMENT_TARGET:
            stress_inj += cs.inject(field=F[MOMENT_TARGET[comp]].forward,
                                    expr=-cs * scaling_for(comp) * vol)
        else:
            tgt = {'fx': 'vx', 'fy': 'vy', 'fz': 'vz'}[comp]
            force_inj += cs.inject(field=F[tgt].forward, expr=+cs * scaling_for(comp) * vol)
    # FORCE-ORDER-B: the force sits where the plain forward puts it (the same helper decides).
    # The band is still read right after the update equations and before the injections that
    # follow the whole step (the stress sources, and in the legacy order the force too), exactly
    # as before this package, so the legacy order is unchanged bit for bit.
    band_reads = []
    for comp in BW_COMPS:
        band_reads += band_rec[comp].interpolate(expr=F[comp].forward)
    _step = order_step(eqs, ws.get('eqs_velocity_end'), force_inj, stress_inj, dFD,
                       "elastic band-save forward", reads=band_reads)
    op_terms = list(_step)

    fwd_probe, fwd_trace = None, None
    if rec_idx is not None:
        fwd_probe = SparseTimeFunction(dtype=np.float64, name='ebfwd_probe', grid=devito_grid, npoint=1, nt=n_chunk)
        pc = np.array([[rec_idx[ad[k]] * active_spacing[k] for k in range(len(ad))]], dtype=np.float64)
        pc -= stagger_coordinate_shift(F[rec_comp], devito_grid, ad)          # same as the receivers
        fwd_probe.coordinates.data[:] = pc
        op_terms += fwd_probe.interpolate(expr=F[rec_comp].forward)

    require_force_splice(op_terms, _vel_rows(F), "elastic band-save forward", steps=[_step])
    op = Operator(op_terms, name='ElasticForwardSaveBand',
                  opt=('advanced', dFD.get('devito_opt_options', {}) or {}))

    for f in state_fields:
        f.data[:] = 0.0

    # The marching skeleton is the SHARED driver; the closures are the elastic leapfrog
    # conventions (same as Maxwell: source/pull rows [0:steps], apply 0..steps-1, slot-0
    # carry with the 18 single-buffer psi left untouched). Side gain of the driver: the
    # band now goes to disk through the ASYNC writer (same bytes, off the critical path)
    # -- elastic was the one engine still writing synchronously.
    def _load_sources(g, steps):
        for comp, cs in chunk_src.items():
            cs.data[:] = 0.0
            cs.data[0:steps, :] = src_full[comp][g:g + steps, :]

    def _zero_receivers():
        for comp in BW_COMPS:
            band_rec[comp].data[:] = 0.0
        if fwd_probe is not None:
            fwd_probe.data[:] = 0.0

    def _apply(steps):
        op.apply(time_m=0, time_M=steps - 1, dt=dt)

    def _pull_band(steps):
        # interpolate(expr=F.forward) at inner step t holds level g+t+1 -> rows [g+1, g+steps]
        buf = np.empty((steps, len(BW_COMPS), n_band), dtype=np.dtype(sim_dtype))
        for comp in BW_COMPS:
            buf[:, BW_CI[comp], :] = np.asarray(band_rec[comp].data)[0:steps]
        return buf

    def _carry_state(steps, more):
        newest = steps % 2
        # Carry the state. TimeFunctions (the 9 fields): move the newest frame to slot 0.
        # The 18 psi are single-buffer Functions -- their in-place CPML memory IS the current
        # state; zeroing them would corrupt the PML across the chunk seam.
        for f in state_fields:
            if isinstance(f, TimeFunction):
                cval = np.asarray(f.data[newest]).copy()
                f.data[:] = 0.0
                f.data[0] = cval

    fwd_trace = run_chunked_band_save(
        grid=grid, bw=bw, sim_dtype=sim_dtype, n_comp=len(BW_COMPS), n_band=n_band,
        load_sources=_load_sources, zero_receivers=_zero_receivers, apply_chunk=_apply,
        pull_band=_pull_band, carry_state=_carry_state,
        pull_probe=((lambda steps: np.asarray(fwd_probe.data)[0:steps, 0])
                    if rec_idx is not None else None),
        desc="Elastic forward save-band")

    bw.seed_trim = int(dFD.get('pml_width', 0))
    BandSeed.capture([[F[c].data[0] for c in BW_COMPS]], BW_COMPS, sim_dtype, 1,
                     trim=bw.seed_trim).save(bw.seed_path())
    fill_band_manifest(
        bw,
        components=tuple(BW_COMPS),             # engine pins the components (band order) --
                                                # MISSING until 2026-08-13: the manifest recorded
                                                # zero components while the band held nine, which
                                                # the new band-manifest check caught the first
                                                # time a bare BoundaryBandParams() was replayed
                                                # (the retired engine-tour example); acoustic/telegrapher/maxwell all
                                                # pinned theirs.
        seed_levels=1,                          # velocity-stress leapfrog: one frame/component
        engine='elastic',                       # store identity (O15)
        fd_order=int(dFD.get('FD_space_order', 4)),
        band_width=band_width, band_points=n_band,
        dtype=np.dtype(sim_dtype),
        shape=tuple(int(s) for s in grid.shape),
        spacing=tuple(float(s) for s in grid.spacing),
        origin=tuple(float(o) for o in grid.origin),
        nt=int(nt), dt=float(dt),
        pml_width=pml_width, pml_faces=tuple(dFD.get('pml_faces', [])),
        variant='cpml')
    mpi_print(f"  Elastic effective boundary saved: {n_band} band pts x {nt+1} levels x "
              f"{len(BW_COMPS)} comps -> {bw.band_path()}")
    return fwd_trace


def run_forward(dFD, grid, materials, sources, receivers,
                record_wavefield_params=None, record_wavefield_slices_params=None,
                boundary_wavefield_params=None, frequency_wavefield_params=None,
                sim_dtype=np.float32):
    """Single entry point of the elastic forward executor.

    ACQUISITIONS OFF A COMPONENT'S LATTICE ARE ACCEPTED HERE and treated by interpolation over
    the point's footprint -- a legitimate discretisation of the forward (O71, architect ruling
    (b), 2026-09-14). The paths that DIFFERENTIATE this forward with respect to the material
    refuse such a placement, because there the per-point material factor of the injection and
    the energy metric cancel only at the same point (``check_on_component_lattice`` for the
    measured reason). Which paths refuse: the streaming Born forward (force sources since O24,
    receivers since O71, through ``refuse_off_lattice_for_differentiation``); the elastic and VTI
    frequency-domain Jacobian builders (O70, both through their rho endpoint sampler ->
    ``_locate`` in the frequency Jacobian of this folder); the explicit time-domain instruments'
    receiver check (the isotropic and the VTI time-domain Jacobians); and, since O77,
    the streaming gradient: force sources through the same helper, receivers
    against the lattice of the component it injects the residual on (``data_component``). A record
    made here from an off-lattice survey is correct; its derivative through any of these paths is
    refused, naming the nearest lattice point.
    """
    if boundary_wavefield_params is not None:
        if record_wavefield_params is not None or record_wavefield_slices_params is not None:
            raise ValueError("boundary-band saving cannot be combined with wavefield snapshots: "
                             "the chunked band loop drops the intermediate frames.")
        if receivers is not None and dFD.get('band_probe_idx') is None:
            raise ValueError(
                "boundary_extractions (chunked band save) cannot be combined with sparse_extractions "
                "in one run: the chunked driver bypasses the ordinary march. Run them "
                "separately. (Until 2026-08-13 this combination was silently dropped on "
                "some engines -- audit S2#8; the contract is honour or refuse.)")
        if frequency_wavefield_params is not None:
            raise ValueError(
                "boundary_extractions (chunked band save) cannot be combined with frequency_wavefield_extractions "
                "in one run: the chunked driver bypasses the ordinary march. Run them "
                "separately. (Until 2026-08-13 this combination was silently dropped on "
                "some engines -- audit S2#8; the contract is honour or refuse.)")
        validate_simulation_inputs(grid, materials, source=sources, receivers=receivers)
        ws = build_elastic_cpml_workspace(dFD, grid, materials, sim_dtype)
        eqs = ws['eqs']
        t0 = time.time()
        out = elastic_forward_save_band_chunked(
            eqs, ws, grid, sources, dFD, boundary_wavefield_params, sim_dtype,
            rec_idx=dFD.get('band_probe_idx'), rec_comp=dFD.get('band_probe_comp', 'vz'))
        mpi_print(f"Elastic forward (save-band) done in {time.time()-t0:.2f} s")
        return out
    return elastic_equations_devito_CPML(
        dFD=dFD, grid=grid, materials=materials, sources=sources, receivers=receivers,
        record_wavefield_params=record_wavefield_params,
        record_wavefield_slices_params=record_wavefield_slices_params,
        frequency_wavefield_params=frequency_wavefield_params,
        sim_dtype=sim_dtype)


_FORCE_TARGET = {'fx': 'vx', 'fy': 'vy', 'fz': 'vz'}


# =============================================================================
# ROUTE 2 -- 'checkpoint': revolve; the values come from forward RECOMPUTE
# =============================================================================
def checkpoint_source_wavefield(dFD, grid, materials, sources, sim_dtype, c=None,
                                save_times=None, rec_idx=None, rec_comp='vz',
                                reverse_step_callback=None, checkpoint_backend='ram',
                                checkpoint_dir=None, checkpoint_full_psi=False,
                                rec_acq=None, cp=None, capture_only=False):
    """ROUTE 'checkpoint': hand out the forward SOURCE wavefield in DESCENDING order from a handful
    of checkpoints plus forward recompute (Griewank & Walther 2000 / Symes 2007).

    THIS IS NOT REVERSE-TIME STEPPING. Every emitted state is produced by RE-RUNNING the forward
    CPML operator from the nearest checkpoint, so it is bit-identical to the forward by
    construction -- no inverse, hence no error growth of any kind. What it costs is RECOMPUTE
    (~O(nt log nt) at the c = log2(nt) sweet spot) instead of the band route's O(nt) storage.

    The checkpointed state is the FULL integrator state: the 9 fields PLUS all 18 CPML psi. The psi
    are stateful (psi <- b*psi + c*d(field)); restoring the fields without them would restart the
    PML recursion from a wrong memory, and the recomputed frames would diverge inside the PML and
    then leak inward. By default psi are stored as PML FACE SLABS only -- lossless, because
    elastic_forward_eqs updates psi with Inc() on the PML staircase ONLY, so psi is exactly zero in
    the interior. ``checkpoint_full_psi=True`` stores whole psi volumes instead (same answer,
    fatter): the escape hatch if that invariant is ever broken.

    Returns {'frames', 'trace', 'checkpoint_budget', 'peak_checkpoints',
    'recompute_steps', 'storage_bytes'}. (A forward reference for QC is the CALLER's job --
    the built-in bit-identity reference for ``frames``.
    """
    if sources is None:
        raise ValueError("source reconstruction needs sources= (the source the forward used).")
    nt = int(grid.nt)
    ws = build_elastic_cpml_workspace(dFD, grid, materials, sim_dtype)
    eqs = ws['eqs']
    F, dg, dt = ws['fields'], ws['devito_grid'], ws['dt']
    sf, kinds, scaling_for = ws['state_fields'], ws['state_kinds'], ws['scaling_for']
    ad = tuple(ws['active_dims'])                    # 1D/2D/3D
    active_shape = tuple(int(grid.shape[i]) for i in ad)
    axis_index = {lab: i for i, lab in enumerate(ws['labels'])}   # physical label -> collapsed axis

    # the recompute operator IS the full forward (CPML on), source included and identically scaled
    time_range = TimeAxis(start=0.0, num=nt, step=dt)
    wf = dict(sources.waveforms)
    unknown = set(wf) - SOURCE_COMPONENTS
    if unknown:
        raise ValueError(f"Unknown source components {sorted(unknown)}; "
                         f"valid: {sorted(SOURCE_COMPONENTS)}.")
    src_terms = []
    force = {k: wf[k] for k in ('fx', 'fy', 'fz') if k in wf}
    if force:
        fsrc = _rebuild_acquisition(sources, waveforms=force,
                             dt=sources.dt, nt=sources.nt,
                                 dtype=sources.dtype,
                                 footprint=resolve_footprint(sources))   # O107: carried, so a route that did not map it is caught
        src_terms += build_source_terms(
            fsrc, {k: F[v] for k, v in _FORCE_TARGET.items()}, dg, time_range, grid, dFD,
            scaling_for, sim_dtype, name_prefix='ckf', sign=+1.0, active_dims=ad,
            stagger_compensate=True)
    _n_force = len(src_terms)       # src_terms[:_n_force] add to the velocities (FORCE-ORDER-B)
    if 'p' in wf:
        psrc = _rebuild_acquisition(sources, waveforms={'p': wf['p']},
                             dt=sources.dt, nt=sources.nt,
                                 dtype=sources.dtype,
                                 footprint=resolve_footprint(sources))   # O107: carried, so a route that did not map it is caught
        for tag, fld in (('xx', F['txx']), ('yy', F['tyy']), ('zz', F['tzz'])):
            src_terms += build_source_terms(
                psrc, {'p': fld}, dg, time_range, grid, dFD, scaling_for, sim_dtype,
                name_prefix=f'ckp{tag}', sign=-1.0, active_dims=ad, stagger_compensate=True)
    # The recompute IS the full forward, so it needs EVERY source channel the forward has.
    # A channel missing here is silent: the plain forward stays correct and only a checkpoint
    # reconstruction loses its source.
    for comp in MOMENT_COMPONENTS:
        if comp not in wf:
            continue
        msrc = _rebuild_acquisition(sources,
                             waveforms={comp: wf[comp]}, dt=sources.dt, nt=sources.nt,
                                 dtype=sources.dtype,
                                 footprint=resolve_footprint(sources))   # O107: carried, so a route that did not map it is caught
        src_terms += build_source_terms(
            msrc, {comp: F[MOMENT_TARGET[comp]]}, dg, time_range, grid, dFD, scaling_for,
            sim_dtype, name_prefix='ckm', sign=-1.0, active_dims=ad, stagger_compensate=True)
    # RECEIVERS (2026-08-15, levelling with maxwell). They ride the checkpoint operator itself,
    # which is correct here for a reason worth stating: the revolve sweep marches EVERY step at
    # least once, and a Receiver writes at its ABSOLUTE time index, so a step that gets recomputed
    # simply writes the same value again (the recompute is bit-identical -- that is the whole
    # premise of the method). The traces therefore come out complete and equal to a plain
    # forward's, which is exactly what the gate asserts.
    rec_term, receivers_devito = ([], None)
    if rec_acq is not None:
        # stagger_compensate=True is NOT optional and NOT cosmetic: the elastic fields live on a
        # staggered grid (vz sits half a cell off the node), so a receiver built without it samples
        # the wrong sub-cell position. Measured when it was missing here: traces ~10x the forward's
        # and 2 samples early, while the reconstructed FRAMES were bitwise identical -- i.e. the
        # reconstruction was perfect and only the probe was misplaced. The forward path has always
        # passed it (see build_receiver_terms in the fwd executor); this is the levelling.
        rec_term, receivers_devito = build_receiver_terms(rec_acq, F, dg, time_range,
                                                          active_dims=ad,
                                                          stagger_compensate=True)
    # FORCE-ORDER-B: the recompute IS the forward, so the force goes where the forward puts it.
    _step = order_step(eqs, ws.get('eqs_velocity_end'), src_terms[:_n_force],
                       src_terms[_n_force:], dFD, "elastic checkpoint recompute")
    require_force_splice(_step + rec_term, _vel_rows(F), "elastic checkpoint recompute",
                         steps=[_step])
    op = Operator(_step + rec_term, name='ElasticCheckpointFwd',
                  opt=('advanced', dFD.get('devito_opt_options', {}) or {}))

    if c is None:
        c = max(1, int(np.ceil(np.log2(max(2, nt)))))
    # `checkpoint_full_psi=True` promotes slab-extraction kinds ('psi', ax) to whole
    # volumes. A cpml_type2 SLAB psi cannot be promoted: its array IS the slab, and its
    # ('raw', shape) kind already stores every byte it owns -- 'full' would size the
    # segment from the field shape and shatter. raw therefore survives full_psi.
    state_kinds = ([('raw', k[1]) if isinstance(k, tuple) and k[0] == 'raw' else 'full'
                    for k in kinds]
                   if checkpoint_full_psi else list(kinds))
    store = PackedCheckpointStore(
        n_slots=int(c) + 4, state_kinds=state_kinds, field_shape=active_shape,
        pml_width=int(dFD.get('pml_width', 0)), pml_faces=tuple(dFD.get('pml_faces', [])),
        dtype=sim_dtype, backend=checkpoint_backend, directory=checkpoint_dir,
        plus_extra=int(dFD.get('cpml_plus_extra', 1)), axis_index=axis_index,
        decomposition=local_field_decomposition(sf[0], active_shape))

    save_set = {int(t) for t in (save_times or [])}
    probe_ijk = None if rec_idx is None else tuple(int(rec_idx[i]) for i in ad)   # collapsed index

    # ---- TWO-PHASE CAPTURE (2026-08-15, levelling onto maxwell's shape) -------------------
    # `fwd(checkpoint_extractions=[cp])` lands here: march once, write the store at each level,
    # attach it to `cp`. The reconstruction verb then REPLAYS instead of re-running the forward.
    if capture_only:
        levels = checkpoint_levels(nt, c)
        capture_checkpoint_levels(op, sf, store, levels, nt, dt, cp=cp)
        mpi_print(f"  Elastic checkpoint capture: {len(levels)} levels of nt={nt}, "
                  f"backend={checkpoint_backend}")
        return {'frames': {}, 'trace': None,
                'receivers': (mpi_gather_receiver_data(rec_acq, receivers_devito, list(ad))
                              if rec_acq is not None else None),
                'checkpoint_budget': len(levels), 'peak_checkpoints': len(levels),
                'recompute_steps': 0, 'storage_bytes': int(len(levels) * store.record_len
                                                           * np.dtype(sim_dtype).itemsize)}

    # (The unconditional "clean TRUTH pass" that used to run here -- a full extra forward whose
    # per-level frames were handed back as 'truth_frames' -- was DELETED 2026-08-14. A
    # reconstruction executor reconstructs; it does not also grade itself. QC that needs a
    # forward reference is a separate caller that runs the forward verb once, the reconstruction
    # verb once, and compares -- which is what maxwell's checkpoint path has always done, and
    # what the gates in test_elastic_reconstruction.py / test_elastic_dimensions.py now do.
    # Cost removed: one full forward per call, plus a dict of full-size frames in the return --
    # in the very method whose purpose is to keep memory off the nt axis.)

    # --- the revolve sweep: descending emission, values from forward recompute ---
    frames = {}
    trace = np.full(nt + 1, np.nan, dtype=np.float64)

    def emit(t):
        if t in save_set:
            frames[t] = {cc: np.asarray(F[cc].data[t % 2]).copy() for cc in BW_COMPS}
        if probe_ijk is not None:
            trace[t] = float(np.asarray(F[rec_comp].data[t % 2])[probe_ijk])
        if reverse_step_callback is not None:
            reverse_step_callback(t, {cc: np.asarray(F[cc].data[t % 2]) for cc in BW_COMPS})

    stats = {}
    t0 = time.time()
    # ---- TWO-PHASE REPLAY: a cp that already carries a captured store is replayed, never
    # re-captured. `cover_all` when receivers are asked for, so the trace has no holes.
    if cp is not None and getattr(cp, '_store', None) is not None:
        replay_checkpoint_segments(op, sf, cp, sorted(save_set), nt, dt, emit,
                                   cover_all=(rec_acq is not None))
        stats = {'peak': len(cp._levels), 'recompute': 0}
    else:
        revolve_sweep(op, sf, nt, int(c), dt, emit, store=store, stats=stats)
    vol = int(np.asarray(F['vz'].data[0]).size)
    itemsize = np.dtype(sim_dtype).itemsize
    storage_bytes = int(stats['peak'] * store.record_len * itemsize)
    full_bytes = stats['peak'] * len(sf) * vol * itemsize
    mpi_print(f"  Elastic checkpointing (revolve, backend={checkpoint_backend}): c={c} budget, "
              f"peak {stats['peak']} live ({storage_bytes / 1e6:.1f} MB; vs "
              f"{full_bytes / 1e6:.1f} MB full-state, "
              f"{full_bytes / max(1, storage_bytes):.1f}x smaller), recompute "
              f"{stats['recompute']} steps (fwd nt={nt}); emitted t={nt}..0 descending; "
              f"{time.time() - t0:.2f} s")
    store.close()
    # O136: the frames above are this rank's block of F; record where it sits (no-op outside a
    # rank-local scope -- and outside one, the verb has already refused frames under MPI).
    record_rank_local_boxes(F, BW_COMPS)
    rec_out = (mpi_gather_receiver_data(rec_acq, receivers_devito, list(ad))
               if rec_acq is not None else None)
    return {'frames': frames, 'trace': trace, 'receivers': rec_out,
            'checkpoint_budget': int(c), 'peak_checkpoints': stats['peak'],
            'recompute_steps': stats['recompute'], 'storage_bytes': storage_bytes}


__all__ = [
    'run_forward', 'elastic_equations_devito_CPML', 'checkpoint_source_wavefield',
]
