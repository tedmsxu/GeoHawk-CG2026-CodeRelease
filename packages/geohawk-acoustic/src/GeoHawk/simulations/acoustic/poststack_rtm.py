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

"""Acoustic post-stack reverse-time migration (RTM).
"""

import time
import numpy as np
from GeoHawk.simulations.injection_coloring import ColoredSparse
from devito import Operator
from examples.seismic import PointSource, TimeAxis
from GeoHawk.mpi_init import mpi_print
from GeoHawk.containers import _as_numpy
from GeoHawk.simulations.devito_utils import source_payload_dtype
from GeoHawk.simulations.devito_utils import (
    apply_source_geometry as _apply_source_geometry, merge_sparse_entries as _merge_sparse_entries,
    normalize_channel as _normalize_channel)
from GeoHawk.containers import SimulationResult
from GeoHawk.simulations.common.poststack_rtm import (
    collect_poststack_recording, poststack_wavefield_plan)
from GeoHawk.simulations.acoustic.forward_utils import build_acoustic_cpml_workspace


def acoustic_poststack_rtm_devito(dFD, grid, materials, data, sim_dtype,
                                  image_components=('p',), velocity_scale=1.0,
                                  snapshots=None, slices=None):
    """Exploding-reflector post-stack RTM (1D/2D/3D). Time-reverse the recorded zero-offset section
    ``data`` (pressure), inject it at the receiver locations, and propagate the acoustic CPML solver
    FORWARD at HALF velocity.

    HALF VELOCITY IS THE METHOD (v -> v/2, i.e. vel2 -> v^2/4): the recorded traveltime is two-way,
    the exploding reflector radiates one way, so at half velocity every reflector refocuses at its
    TRUE depth in the step-nt frame. ``velocity_scale`` fine-tunes it: v_mig = v * velocity_scale/2.

    OUTPUTS -- returns {'image','snapshots','slices'}. The migrated image is the frame at PROPAGATION
    step nt; ``snapshots`` (WavefieldParams) and ``slices``
    (WavefieldSliceParams) request the wavefield at their time_snapshot_indexes
    (below nt = migration movie; above nt = free propagation past the record). We run only to the
    furthest requested step; ``image_components=None`` skips the image. See the Maxwell engine and
    :func:`poststack_wavefield_plan` for the full convention.

    DISPERSION WARNING: halving the velocity halves every wavelength -> half the points-per-
    wavelength; a high FD order is usually needed (cf. the Maxwell anisotropy lesson)."""
    import copy
    nt = int(grid.nt)
    has_rec = (snapshots is not None) or (slices is not None)
    materials = copy.copy(materials)
    materials.velocity = np.asarray(materials.velocity) * (0.5 * float(velocity_scale))  # v -> v/2

    ws = build_acoustic_cpml_workspace(dFD, grid, materials, None, sim_dtype)
    eqs = ws['eqs']
    p, dt2, vel2 = ws['p'], ws['dt2'], ws['vel2']
    dg, labels = ws['devito_grid'], ws['labels']
    ad = tuple(ws['active_dims'])
    field_map = {'p': p}
    vol = 1.0 / (grid.spacing[0] * grid.spacing[1] * grid.spacing[2])

    image_components, img_wanted, n_run = poststack_wavefield_plan(
        nt, image_components, snapshots, slices, field_map)

    L = max(n_run, nt)
    time_range = TimeAxis(start=0, step=grid.dt, num=L)
    src_terms = []
    payload_dtype = source_payload_dtype(data, sim_dtype)      # O108
    for comp, w in data.waveforms.items():                 # acoustic data is pressure ('p')
        wav = np.ascontiguousarray(_as_numpy(w)[::-1]).astype(payload_dtype)
        if L > wav.shape[0]:                               # zero-pad past nt for super-run
            wav = np.concatenate([wav, np.zeros((L - wav.shape[0],) + wav.shape[1:], dtype=sim_dtype)], axis=0)
        cs = PointSource(dtype=np.float64, name=f'rtm_{comp}', grid=dg, time_range=time_range,
                         npoint=np.asarray(data.locations).shape[0])
        cs = ColoredSparse(cs)   # O133: coloured injection (deterministic sums)
        cs.coordinates.data[:] = _as_numpy(data.locations)[:, ad]
        cs.data[:] = wav
        # the SAME coupling the forward source uses: p^{n+1} += dt^2 v^2 f / dV
        src_terms += cs.inject(field=p.forward, expr=cs * (dt2 * vel2 * vol))

    op = Operator(eqs + src_terms, name='AcousticPoststackRTM',
                  opt=('advanced', dFD.get('devito_opt_options', {}) or {}))
    for f in [p] + [ws['A'][a] for a in labels] + list(ws['cpml_memory_fields']):
        f.data[:] = 0.0

    t0 = time.time()
    if not has_rec:
        op.apply(time_m=0, time_M=n_run - 1, dt=grid.dt)   # p mod-3 ring; final frame @ step n_run
        image = ({c: np.asarray(field_map[c].data[n_run % field_map[c].data.shape[0]]).copy()
                  for c in image_components} if img_wanted else None)
        mpi_print(f"  Acoustic post-stack RTM: half velocity (x{0.5*float(velocity_scale):.3f}), "
                  f"{n_run} steps, active_dims={ad}; {time.time()-t0:.2f} s")
        return {'image': image, 'snapshots': None, 'slices': None}

    result = collect_poststack_recording(op, grid, dg, field_map, ad, nt,
                                         image_components, img_wanted, snapshots, slices,
                                         sim_dtype, dFD)
    mpi_print(f"  Acoustic post-stack RTM: half velocity (x{0.5*float(velocity_scale):.3f}), "
              f"{n_run} steps, active_dims={ad}; {time.time()-t0:.2f} s")
    return result


class AcousticPoststackRTMMixin:
    """The post-stack reverse-time-migration verb of the acoustic engine.

    The engine class in ``forward.py`` inherits this class when this module is present, so
    ``engine.poststack_rtm(...)`` works exactly as if the method were written there.

    poststack_rtm   exploding-reflector migration of a zero-offset section
    """

    # --------------------------------------------------------------- poststack RTM verb
    def poststack_rtm(self, *, sparse_injections, wavefield_extractions=None,
                      slice_extractions=None, velocity_scale=1.0):
        """Exploding-reflector post-stack migration (verb form, 2026-07-31; twin of
        MaxwellDevito.poststack_rtm). ``sparse_injections`` = [the zero-offset pressure
        section] (its ``gaussian_sigma`` field = re-injection footprint); the image is the
        ``wavefield_extractions`` frame at PROPAGATION step nt (components=['p'])."""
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
        dFD = dict(self._dFD)
        # gaussian=False (audit 2026-08-13, S2#12): the acoustic RTM executor hand-builds its
        # PointSource and never reads source_type -- a footprint acquisition was once silently
        # injected as grid Diracs. Until this executor builds through build_source_terms (as
        # Maxwell's poststack does since O107), carrying a footprint here must REFUSE.
        _apply_source_geometry(dFD, data, engine='acoustic poststack_rtm',
                               geometries=('point',), gaussian=False)
        t0 = time.time()
        out = acoustic_poststack_rtm_devito(
            dFD, self.grid, self.materials, self._padded_acq(data), self.sim_dtype,
            image_components=(), velocity_scale=velocity_scale,
            snapshots=snapshots, slices=slices)
        res = SimulationResult(wall_time=time.time() - t0)
        if wf_out:
            res.wavefield_extractions = [out['snapshots']]
        if sl_out:
            res.slice_extractions = [out['slices']]
        return res


#: The class the engine assembly (common/capabilities.py) adds to the engine class.
MIXIN = AcousticPoststackRTMMixin


__all__ = [
    'acoustic_poststack_rtm_devito',
]
