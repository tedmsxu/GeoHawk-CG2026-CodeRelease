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

"""Telegrapher post-stack reverse-time migration (RTM).
"""

import time
import numpy as np
from devito import Grid as DevitoGrid, Eq, Function, Operator, TimeFunction, solve
from GeoHawk.mpi_init import get_mpi_rank, mpi_print
from GeoHawk.containers import _as_numpy
from GeoHawk.containers import SimulationResult
try:
    from examples.seismic import TimeAxis, PointSource
except ImportError:                     # pragma: no cover
    TimeAxis = PointSource = None
from GeoHawk.simulations.devito_utils import (
    apply_source_geometry as _apply_source_geometry, merge_sparse_entries as _merge_sparse_entries,
    normalize_channel as _normalize_channel, _rebuild_acquisition, build_source_terms,
    source_payload_dtype)
from GeoHawk.simulations.common.poststack_rtm import (
    collect_poststack_recording, poststack_wavefield_plan)
from GeoHawk.simulations.telegrapher.forward_utils import injection_scaling
from GeoHawk.simulations.common.forward_utils import sponge_damping_profile


def telegrapher_poststack_rtm_devito(dFD, grid, materials, data, sim_dtype,
                                     image_components=('E',), velocity_scale=1.0,
                                     snapshots=None, slices=None):
    """Exploding-reflector post-stack RTM for the scalar telegrapher (mu*eps*E_tt + mu*sigma*E_t -
    Lap(E) = S). Time-reverse the recorded zero-offset section ``data`` ('E'), inject it at the
    receiver locations, and propagate FORWARD at HALF velocity; the step-nt frame is the image.

    HALF VELOCITY IS THE METHOD: v = 1/sqrt(mu*eps), so halving v means eps x4 (same as Maxwell).
    ``velocity_scale`` fine-tunes it (v *= velocity_scale -> eps /= velocity_scale**2).

    OUTPUTS -- returns {'image','snapshots','slices'}. The image is the frame at PROPAGATION step nt;
    ``snapshots`` (WavefieldParams) / ``slices`` (WavefieldSliceParams)
    request the wavefield at their time_snapshot_indexes (below nt = migration movie; above nt = free
    propagation past the record). We run only to the furthest requested step; ``image_components=None``
    skips the image. Only component 'E' is valid. See :func:`poststack_wavefield_plan`.

    The absorbing boundary is the SAME artificial-conductivity sponge as the forward (pml_R0 target);
    it keeps damping during the reverse march (fine for RTM boundaries)."""
    import copy
    rank = get_mpi_rank()
    nt = int(grid.nt)
    has_rec = (snapshots is not None) or (slices is not None)

    materials = copy.copy(materials)                                  # don't mutate the caller's model
    materials.epsilon = np.asarray(materials.epsilon) * (4.0 / float(velocity_scale) ** 2)  # v -> v/2

    # --- A. Sponge (artificial-conductivity absorbing layer), exactly as the forward builds it ---
    pml_R0 = dFD.get('pml_R0', dFD.get('pml_R_0', 1e-5))
    damping = sponge_damping_profile(grid=grid, materials=materials, width=dFD['pml_width'],
                                     faces=dFD['pml_faces'], power=dFD['pml_power'], R0=pml_R0)
    total_sigma = _as_numpy(materials.sigma) + _as_numpy(damping)

    # --- B. Devito grid + material Functions + the scalar telegrapher stencil ---
    active_dims = [i for i, s in enumerate(grid.shape) if s > 1]
    active_shape = tuple(grid.shape[i] for i in active_dims)
    active_spacing = tuple(grid.spacing[i] for i in active_dims)
    active_extent = tuple((s - 1) * d for s, d in zip(active_shape, active_spacing))
    devito_grid = DevitoGrid(shape=active_shape, extent=active_extent, dtype=sim_dtype)

    so = dFD['FD_space_order']
    eps_func = Function(name='epsilon', grid=devito_grid, space_order=so)
    eps_func.data[:] = _as_numpy(materials.epsilon.squeeze(), dtype=sim_dtype)
    mu_func = Function(name='mu', grid=devito_grid, space_order=so)
    mu_func.data[:] = _as_numpy(materials.mu.squeeze(), dtype=sim_dtype)
    sig_func = Function(name='sigma', grid=devito_grid, space_order=so)
    sig_func.data[:] = _as_numpy(np.squeeze(total_sigma), dtype=sim_dtype)

    E = TimeFunction(name='E', grid=devito_grid, time_order=dFD['FD_time_order'], space_order=so)
    pde = mu_func * eps_func * E.dt2 - E.laplace + mu_func * sig_func * E.dt
    stencil = Eq(E.forward, solve(pde, E.forward))
    field_map = {'E': E}
    scaling_for = lambda comp: injection_scaling(grid.dt, mu_func, eps_func, sig_func)   # dt^2/P, as the forward

    image_components, img_wanted, n_run = poststack_wavefield_plan(
        nt, image_components, snapshots, slices, field_map)

    # --- C. Time-reversed source, zero-padded past nt for a super-run ---
    L = max(n_run, nt)
    rev_wf = {}
    payload_dtype = source_payload_dtype(data, sim_dtype)      # O108
    for c, w in data.waveforms.items():
        arr = np.ascontiguousarray(_as_numpy(w)[::-1]).astype(payload_dtype)
        if L > arr.shape[0]:
            arr = np.concatenate([arr, np.zeros((L - arr.shape[0],) + arr.shape[1:], dtype=sim_dtype)], axis=0)
        rev_wf[c] = arr
    data_rev = _rebuild_acquisition(data, waveforms=rev_wf,
                                                         dt=grid.dt, nt=L)
    time_range = TimeAxis(start=0, step=grid.dt, num=L)
    src_term = build_source_terms(data_rev, field_map, devito_grid, time_range, grid, dFD,
                                   scaling_for, sim_dtype, active_dims=active_dims, sign=+1.0)
    op = Operator([stencil] + src_term, name='TelegrapherPoststackRTM',
                  opt=('advanced', dFD.get('devito_opt_options', {})))
    E.data[:] = 0.0

    t0 = time.time()
    if not has_rec:
        op.apply(time_m=0, time_M=n_run - 1, dt=grid.dt)
        image = ({c: np.asarray(field_map[c].data[n_run % field_map[c].data.shape[0]]).copy()
                  for c in image_components} if img_wanted else None)
        mpi_print(f"  Telegrapher post-stack RTM: half velocity, {n_run} steps, "
                  f"active_dims={active_dims}; {time.time()-t0:.2f} s")
        return {'image': image, 'snapshots': None, 'slices': None}

    result = collect_poststack_recording(op, grid, devito_grid, field_map, active_dims, nt,
                                         image_components, img_wanted, snapshots, slices,
                                         sim_dtype, dFD)
    mpi_print(f"  Telegrapher post-stack RTM: half velocity, {n_run} steps, "
              f"active_dims={active_dims}; {time.time()-t0:.2f} s")
    return result


class TelegrapherPoststackRTMMixin:
    """The post-stack reverse-time-migration verb of the Telegrapher engine.

    The engine class in ``forward.py`` inherits this class when this module is present, so
    ``engine.poststack_rtm(...)`` works exactly as if the method were written there.

    poststack_rtm   exploding-reflector migration of a zero-offset section
    """

    # --------------------------------------------------------------- poststack RTM verb
    def poststack_rtm(self, *, sparse_injections, wavefield_extractions=None,
                      slice_extractions=None, velocity_scale=1.0):
        """Exploding-reflector post-stack migration (verb form, 2026-07-31).
        ``sparse_injections`` = [the zero-offset 'E' section]; the image is the
        ``wavefield_extractions`` frame at PROPAGATION step nt (components=['E'])."""
        sp_in = _normalize_channel(sparse_injections, 'sparse_injections')
        wf_out = _normalize_channel(wavefield_extractions, 'wavefield_extractions', max_entries=1)
        sl_out = _normalize_channel(slice_extractions, 'slice_extractions', max_entries=1)
        if not sp_in:
            raise ValueError("poststack_rtm needs sparse_injections=[the zero-offset section].")
        data, _ = _merge_sparse_entries(sp_in, 'sparse_injections')
        snapshots = wf_out[0] if wf_out else None
        slices = sl_out[0] if sl_out else None
        if snapshots is None and slices is None:
            raise ValueError("poststack_rtm produces nothing without wavefield_extractions= or "
                             "slice_extractions= (the image = the frame at step nt).")
        _apply_source_geometry(dict(), data, engine='telegrapher', geometries=('point',),
                               gaussian=False)
        t0 = time.time()
        out = telegrapher_poststack_rtm_devito(
            dict(self._dFD), self.grid, self.materials, self._padded_acq(data), self.sim_dtype,
            image_components=(), velocity_scale=velocity_scale,
            snapshots=snapshots, slices=slices)
        res = SimulationResult(wall_time=time.time() - t0)
        if wf_out:
            res.wavefield_extractions = [out['snapshots']]
        if sl_out:
            res.slice_extractions = [out['slices']]
        return res


#: The class the engine assembly (common/capabilities.py) adds to the engine class.
MIXIN = TelegrapherPoststackRTMMixin


__all__ = [
    'telegrapher_poststack_rtm_devito',
]
