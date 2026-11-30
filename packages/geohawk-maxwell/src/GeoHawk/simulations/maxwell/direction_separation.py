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

"""Direction separation of the Maxwell (GPR) wavefield: splitting the recorded field into the
part that travels down (deeper, +z) and the part that travels up (shallower, -z).

What it is, physically
----------------------
A receiver records the sum of every wave passing it: the direct wave going down from the
antenna, and the reflections coming back up. For imaging it helps to have the two apart
(for example, an imaging condition that only correlates down-going source energy with
up-going receiver energy has fewer artefacts). The forward option ``source_hilbert=True`` of
``MaxwellDevito.forward_propagation`` does this split while the simulation runs.

How: the Hilbert transform shifts every frequency of a signal by 90 degrees. For a wave
travelling along z, a 90-degree shift in TIME and a 90-degree shift in DEPTH are the same
up to a sign, and the sign depends on the direction of travel. So

* run the simulation a second time, side by side, with the source wavelet replaced by its
  time-Hilbert transform: this gives U_H, the time-Hilbert transform of the ordinary field U
  (here U = Ey);
* apply a spatial Hilbert transform along depth, Hz[.], to U_H (a short filter, the FIR
  kernel ``hilbert_fir_kernel`` of devito_utils);
* then U_down = (U - Hz[U_H]) / 2 and U_up = (U + Hz[U_H]) / 2. For a wave going down,
  Hz[U_H] = -U, so U_down = U and U_up = 0; for a wave going up, Hz[U_H] = +U and the two
  swap.

The split is exact only for a plane wave travelling straight along z; it degrades with the
angle from vertical and close to the source. Earlier readings (not re-measured by the move
into this file): a pure +z plane wave gives |dUp|/|dU| = 0.002; the direct wave of a point
source leaks about 4-5 % into the wrong direction in the far field at normal incidence, much
more within one wavelength of the source and beyond about 70 degrees.

What is in this file
--------------------
build_hilbert_field_set     the second, "companion" field set U_H (same equations, Hilbert source)
build_direction_receivers   the Hz filter, U_down / U_up on the grid, and their receivers

and two private helpers used by the forward executor and the engine class: the injection of
the Hilbert-transformed source with the direction receivers, and the refusal of inputs the
companion fields cannot follow (a seeded starting field, a slice injection, no source).

Notes for maintainers
---------------------
* Moved here from maxwell/forward_utils.py, forward_propagators.py and forward.py by
  MAXWELL-HILBERT-SPLIT (user ruling 2026-10-21), as a pure move: the code is unchanged, the
  compiled operators are byte-identical. The generic FIR kernel stays in devito_utils.
* Forward modelling imports this file (the option belongs to the forward verb), so a release
  that ships Maxwell forward modelling must ship this file too.
* This file imports maxwell/forward_utils.py at module level; forward_utils.py imports
  build_hilbert_field_set INSIDE its two workspace builders, because a module-level import in
  that direction would be circular.
* Only the 3-D cpml_type1/2/3 executor implements the option; every other pde_type refuses
  ``source_hilbert`` by name in ``run_forward`` (forward_propagators.py).
"""
import numpy as np
from devito import Buffer, Eq, Function, TimeFunction
from examples.seismic import Receiver
from GeoHawk.containers import SharedWaveform, _as_numpy
from GeoHawk.simulations.devito_utils import (
    _rebuild_acquisition, build_source_terms, hilbert_fir_kernel, source_payload_dtype)
from GeoHawk.simulations.maxwell.forward_utils import (
    cpml_type1_field_eqs, cpml_type2_field_eqs, declare_type1_slab_psi)


# =============================================================================
# Hilbert-source DIRECTION DECOMPOSITION (Shen & Albertin 2015) -- Maxwell-specific,
# so it lives HERE (not in the physics-agnostic devito_utils). Only the FIR-kernel math
# (hilbert_fir_kernel) is agnostic and stays in devito_utils.
# =============================================================================

def build_hilbert_field_set(devito_grid, so_h, Ce_a, Ce_b, Ch_b,
                            kappa_inv, b_coeffs, c_coeffs, pml_sds, pml_field_regions, fd_order,
                            psi_layout='full', cs=None, time_buffer=2):
    """A second, independent set of Maxwell fields driven by the Hilbert-transformed source, used
    to split the recorded wavefield into its up-going and down-going parts.

    Running the same simulation with the source wavelet replaced by its Hilbert transform gives
    U_H, the time-Hilbert transform of the ordinary field U; combined with a spatial Hilbert
    transform along depth it separates the directions of travel (see
    :func:`build_direction_receivers`).

    Notes for maintainers
    ---------------------
    Builds the SECOND (Hilbert-source) type1 field set U_H used by the direction-decomposition
    scheme: 6 TimeFunctions + 12 single-buffer psi Functions, propagated with the SAME type1
    stencil/coeffs as the primary set but a LARGE space_order (``so_h`` = halo for the Hz FIR
    Hilbert), and ``fd_order`` forced to the primary field's order (so U_H = H_t[U]).

    SINGLE SOURCE OF TRUTH: called BOTH by the forward executor (maxwell_equations_devito_CPML_type1)
    and by build_maxwell_cpml_workspace_type1 (the reverse-tool workspace), so the two paths cannot
    drift. Returns ``(hilbert_eqs, field_map_H, state_fields_H)``."""
    x, y, z = devito_grid.dimensions
    # The companion set carries the SAME time buffer as the primary one. It must: the direction
    # decomposition reads S and S_H at the same instant, so a single-slot primary beside a
    # double-slot companion would compare two different times and nothing would raise.
    _save_H = Buffer(1) if int(time_buffer) == 1 else None
    Ex_H, Ey_H, Ez_H = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=so_h, staggered=s, save=_save_H)
                        for n, s in zip(['Ex_H', 'Ey_H', 'Ez_H'], [x, y, z])]
    Hx_H, Hy_H, Hz_H = [TimeFunction(name=n, grid=devito_grid, time_order=1, space_order=so_h, staggered=s, save=_save_H)
                        for n, s in zip(['Hx_H', 'Hy_H', 'Hz_H'], [(y, z), (x, z), (x, y)])]
    if psi_layout == 'slab':
        # cpml_type2 host: the companion's 12 psi are SLAB arrays too (debt (2) of
        # changelog (v), cleared 2026-08-19). Same traps, same middle-form Inc regions
        # as the primary set; fd_order keeps the propagation order at the primary
        # field's so that U_H = H_t[U] still holds.
        if cs is None:
            raise ValueError("psi_layout='slab' needs the layout='slab' setup dict (cs=).")
        acc_H, psi_stores_H, rec_of, inc_of, side_of = declare_type1_slab_psi(
            cs, name_suffix='_H', space_order=so_h)
        hilbert_eqs = cpml_type2_field_eqs(
            (Ex_H, Ey_H, Ez_H), (Hx_H, Hy_H, Hz_H), acc_H, rec_of, inc_of, side_of,
            Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs, fd_order=fd_order)
        field_map_H = {'Ex': Ex_H, 'Ey': Ey_H, 'Ez': Ez_H, 'Hx': Hx_H, 'Hy': Hy_H, 'Hz': Hz_H}
        state_fields_H = [Ex_H, Ey_H, Ez_H, Hx_H, Hy_H, Hz_H] + list(psi_stores_H)
        return hilbert_eqs, field_map_H, state_fields_H
    psi_hx_H = {'y': Function(name='psi_hxy_H', grid=devito_grid, space_order=so_h, staggered=(y, z)),
                'z': Function(name='psi_hxz_H', grid=devito_grid, space_order=so_h, staggered=(y, z))}
    psi_hy_H = {'x': Function(name='psi_hyx_H', grid=devito_grid, space_order=so_h, staggered=(x, z)),
                'z': Function(name='psi_hyz_H', grid=devito_grid, space_order=so_h, staggered=(x, z))}
    psi_hz_H = {'x': Function(name='psi_hzx_H', grid=devito_grid, space_order=so_h, staggered=(x, y)),
                'y': Function(name='psi_hzy_H', grid=devito_grid, space_order=so_h, staggered=(x, y))}
    psi_ex_H = {'y': Function(name='psi_exy_H', grid=devito_grid, space_order=so_h, staggered=x),
                'z': Function(name='psi_exz_H', grid=devito_grid, space_order=so_h, staggered=x)}
    psi_ey_H = {'x': Function(name='psi_eyx_H', grid=devito_grid, space_order=so_h, staggered=y),
                'z': Function(name='psi_eyz_H', grid=devito_grid, space_order=so_h, staggered=y)}
    psi_ez_H = {'x': Function(name='psi_ezx_H', grid=devito_grid, space_order=so_h, staggered=z),
                'y': Function(name='psi_ezy_H', grid=devito_grid, space_order=so_h, staggered=z)}
    hilbert_eqs = cpml_type1_field_eqs(
        (Ex_H, Ey_H, Ez_H), (Hx_H, Hy_H, Hz_H),
        (psi_ex_H, psi_ey_H, psi_ez_H), (psi_hx_H, psi_hy_H, psi_hz_H),
        Ce_a, Ce_b, Ch_b, kappa_inv, b_coeffs, c_coeffs,
        pml_sds, pml_field_regions, fd_order=fd_order)
    field_map_H = {'Ex': Ex_H, 'Ey': Ey_H, 'Ez': Ez_H, 'Hx': Hx_H, 'Hy': Hy_H, 'Hz': Hz_H}
    state_fields_H = [Ex_H, Ey_H, Ez_H, Hx_H, Hy_H, Hz_H,
                      psi_hx_H['y'], psi_hx_H['z'], psi_hy_H['x'], psi_hy_H['z'], psi_hz_H['x'], psi_hz_H['y'],
                      psi_ex_H['y'], psi_ex_H['z'], psi_ey_H['x'], psi_ey_H['z'], psi_ez_H['x'], psi_ez_H['y']]
    return hilbert_eqs, field_map_H, state_fields_H


def build_direction_receivers(receivers, Ey, Ey_H, zdim, so_h, dFD, devito_grid, time_range):
    """Record the down-going and the up-going part of Ey separately at the receivers.

    Physics
    -------
    With U = Ey and U_H its time-Hilbert transform (from :func:`build_hilbert_field_set`), and
    Hz[.] a spatial Hilbert transform along depth z (a short filter, the FIR kernel):

        U_down = (U - Hz[U_H]) / 2,     U_up = (U + Hz[U_H]) / 2

    Notes for maintainers
    ---------------------
    Receiver terms sampling the up/down-decomposed field at the receiver locations, via the
    Hilbert-source scheme (Shen & Albertin 2015 lineage):
        Ey_H = H_t[Ey]                    (propagated from the Hilbert source f_H)
        Hz[Ey_H] = spatial Hilbert of Ey_H along z (FIR convolution, in-propagation)
        U_down = 1/2 (Ey - Hz[Ey_H]),  U_up = 1/2 (Ey + Hz[Ey_H])
    Also records raw U (=Ey) and U_H (=Ey_H) for QC. The Hz FIR is evaluated only at the
    receiver points (interpolate expr), so no full-grid field or stored history is needed.
    Returns (dec_eqs, rec_term, {key: Receiver}); keys go straight into receivers.waveforms via
    mpi_gather_receiver_data. Maxwell-specific (Ey / Hz-along-z), hence in maxwell/direction_separation.py."""
    rec_term = []
    devs = {}
    if receivers is None:
        return [], rec_term, devs
    M = int(dFD.get('hilbert_fir_halflen', so_h // 2))
    M = max(1, min(M, so_h // 2))          # FIR half-length capped by the field halo (so_h//2)
    h = hilbert_fir_kernel(M)
    dz = zdim.spacing
    # FIR spatial Hilbert of U_H along z (even taps are exactly 0, skip them). This MUST be
    # applied ON THE GRID (an Eq over full fields), NOT inside the sparse receiver
    # interpolation: interpolate() does not preserve a field's own z-shift, so the FIR would
    # collapse to U_H * sum(h) = 0. So build full-grid Ey_down/Ey_up here and interpolate those.
    Hz_UH = sum(float(h[k + M]) * Ey_H.forward.subs({zdim: zdim + k * dz})
                for k in range(-M, M + 1) if h[k + M] != 0.0)
    Ey_down = Function(name='Ey_down', grid=devito_grid, space_order=so_h, staggered=Ey.staggered)
    Ey_up   = Function(name='Ey_up',   grid=devito_grid, space_order=so_h, staggered=Ey.staggered)
    dec_eqs = [Eq(Ey_down, 0.5 * (Ey.forward - Hz_UH)),
               Eq(Ey_up,   0.5 * (Ey.forward + Hz_UH))]
    exprs = {'Udown': Ey_down, 'Uup': Ey_up, 'U': Ey.forward, 'UH': Ey_H.forward}
    npoint = receivers.locations.shape[0]
    for key, expr in exprs.items():
        rec = Receiver(name=f'rec_{key}', grid=devito_grid, time_range=time_range, npoint=npoint)
        # MX-STAGGER: physical-position registration, as build_receiver_terms(stagger_compensate=True);
        # every expression here lives on Ey's staggering
        from GeoHawk.simulations.devito_utils import stagger_coordinate_shift
        rec.coordinates.data[:] = (np.asarray(_as_numpy(receivers.locations), dtype=np.float64)
                                   - stagger_coordinate_shift(Ey, devito_grid, (0, 1, 2)))
        rec_term += rec.interpolate(expr=expr)
        devs[key] = rec
    return dec_eqs, rec_term, devs


def _hilbert_source_and_direction_terms(sources, sim_dtype, grid, field_map_H, devito_grid, time_range,
                                        dFD, scaling_for, receivers, Ey, Ey_H, z, so_h):
    """The extra terms of a ``source_hilbert`` forward run: the Hilbert-transformed source injected
    into the companion fields, and the down-going / up-going receivers.

    The source wavelet f is replaced by f_H = Im(hilbert(f)) (scipy's analytic signal; its imaginary
    part is the 90-degree phase-shifted copy) and injected at the same places into the companion
    field set ``field_map_H`` (from :func:`build_hilbert_field_set`). Then
    :func:`build_direction_receivers` adds the full-grid U_down / U_up equations and the receivers
    that sample them.

    Notes for maintainers
    ---------------------
    Moved verbatim from the cpml_type1/2/3 executor (maxwell_equations_devito_CPML_type1 in
    forward_propagators.py) by MAXWELL-HILBERT-SPLIT; the only change is that the pieces are
    RETURNED and the executor appends them, in the same order as before (source terms first),
    so the compiled operator is byte-identical. Returns
    ``(src_term_H, dec_eqs, rec_term_dec, rec_dec_devito)``.
    """
    # Inject f_H = Im(hilbert(f)) into the U_H field set (same locations, Hilbert wavelet).
    # field_map_H / Ey_H come from build_hilbert_field_set (called by the executor before this).
    from scipy.signal import hilbert as _scipy_hilbert
    # O106: the Hilbert transform is linear in time, so a SharedWaveform's transform is the
    # same amplitudes on the transformed wavelet.
    payload_dtype = source_payload_dtype(sources, sim_dtype)      # O108
    wf_H = {c: (SharedWaveform(np.imag(_scipy_hilbert(np.asarray(w.wavelet, np.float64))).astype(payload_dtype),
                               w.amplitudes, w.num_points)
                if isinstance(w, SharedWaveform) else
                np.imag(_scipy_hilbert(_as_numpy(w).astype(np.float64), axis=0)).astype(payload_dtype))
            for c, w in sources.waveforms.items()}
    sources_H = _rebuild_acquisition(sources, waveforms=wf_H,
                            dt=grid.dt, nt=grid.nt)
    src_term_H = build_source_terms(sources_H, field_map_H, devito_grid, time_range,
                                    grid, dFD, scaling_for, sim_dtype, name_prefix='H', stagger_compensate=True)
    # In-propagation Hz FIR Hilbert -> up/down decomposition, sampled at the receivers.
    # dec_eqs are full-grid Eqs (Ey_down/Ey_up) appended to the operator; they read the
    # freshly-updated Ey.forward / Ey_H.forward (Devito orders by data dependency).
    dec_eqs, rec_term_dec, rec_dec_devito = build_direction_receivers(
        receivers, Ey, Ey_H, z, so_h, dFD, devito_grid, time_range)
    return src_term_H, dec_eqs, rec_term_dec, rec_dec_devito


def _refuse_source_hilbert_with_injections(plane_wave, initial_state, inject_slices, sources):
    """Refuse the inputs whose wavefield the Hilbert companion fields cannot follow.

    The companion fields are driven by the Hilbert transform of the SOURCE only. A seeded starting
    field (``wavefield_injections``) or a plane written in mid-run (``slice_injections``) enters
    the ordinary fields alone, and with no source there is nothing to transform; in all three
    cases U_down / U_up would be silently wrong, so the run stops with a ValueError instead.

    Notes for maintainers
    ---------------------
    Moved verbatim from ``MaxwellDevito.forward_propagation`` (maxwell/forward.py) by
    MAXWELL-HILBERT-SPLIT. Called there for the cpml_type1/2/3 executor only, at the same place
    as before, so the order of the refusals is unchanged.
    """
    # MAXWELL-SEED-HILBERT-REFUSE (user ruling 2026-10-21, option A: refuse by name).
    # source_hilbert marches a second, "companion" field set holding UH, the time-Hilbert
    # transform of the ordinary field U (= Ey); the down/up split Udown = (U - Hz[UH])/2,
    # Uup = (U + Hz[UH])/2 is only right if UH really is the Hilbert transform of U. Only the
    # SOURCE is copied into the companion. A starting field (seed) or a plane written in
    # mid-run (slice injection) goes into the ordinary fields alone, so UH misses it.
    # Measured on 3cf3881 (evidence_MAXWELL_SEED_HILBERT): the seed's or slice's part of UH
    # was exactly 0.0, and Udown and Uup each got half of U (0.50 of max|U| wrong for a one-way
    # plane wave). Only this executor (cpml_type1/2/3) implements source_hilbert. Every
    # other pde_type refuses source_hilbert itself in run_forward, and that message stays first.
    _why = ("the Hilbert companion fields that source_hilbert marches beside the ordinary "
            "ones are not {verb}, so UH would miss it and the direction split Udown/Uup "
            "would be wrong (each would get half of it)")
    if plane_wave is not None or initial_state is not None:
        raise ValueError(
            "source_hilbert=True cannot be combined with wavefield_injections (a seeded "
            "starting field: PlaneWaveInjection or WavefieldState): the seed is loaded into "
            "the ordinary fields only; " + _why.format(verb="seeded") + ". Run the seeded "
            "forward without source_hilbert, or split a source-driven run instead.")
    if inject_slices is not None:
        raise ValueError(
            "source_hilbert=True cannot be combined with slice_injections: the saved planes "
            "are written into the ordinary fields only; " + _why.format(verb="written")
            + ". Run the slice injection without source_hilbert.")
    if sources is None:
        raise ValueError(
            "source_hilbert=True needs a source (sparse_injections): the Hilbert companion "
            "fields are driven by the Hilbert transform of the source wavelet, and with no "
            "source there is nothing to transform, so Udown/Uup cannot be formed. Add "
            "sparse_injections or drop source_hilbert.")


__all__ = ['build_hilbert_field_set', 'build_direction_receivers']
