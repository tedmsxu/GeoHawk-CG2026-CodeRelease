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

"""Elastic post-stack reverse-time migration (RTM).
"""

import time
import numpy as np
from devito import Operator
from GeoHawk.mpi_init import mpi_print
from GeoHawk.containers import _as_numpy
from GeoHawk.simulations.devito_utils import (
    _rebuild_acquisition, build_source_terms, run_and_stream, source_payload_dtype)
from GeoHawk.containers import SimulationResult
from GeoHawk.simulations.force_splice import order_step, require_force_splice
from GeoHawk.simulations.devito_utils import (
    apply_source_geometry as _apply_source_geometry, merge_sparse_entries as _merge_sparse_entries,
    normalize_channel as _normalize_channel)
from GeoHawk.containers import WavefieldParams
try:                                    # TimeAxis lives with the seismic examples
    from examples.seismic import TimeAxis
except ImportError:                     # pragma: no cover
    TimeAxis = None
from GeoHawk.simulations.elastic_iso.forward_utils import BW_COMPS, build_elastic_cpml_workspace
from GeoHawk.simulations.elastic_iso.forward_propagators import _vel_rows


def elastic_poststack_rtm_devito(dFD, grid, materials, data, sim_dtype,
                                 image_components=('p',), velocity_scale=1.0,
                                 snapshots=None, slices=None):
    """Exploding-reflector post-stack RTM. Time-reverse the recorded zero-offset section ``data``,
    inject it at the receiver locations, propagate the CPML elastic solver FORWARD at HALF velocity,
    and return the step-nt frame as the migration image.

    OUTPUTS -- returns {'image','snapshots','slices'}. The image is the frame at PROPAGATION step nt.
    ``snapshots``/``slices`` request the wavefield at their time_snapshot_indexes (below nt = movie;
    above nt = free propagation past the record); we run only to the furthest requested step;
    ``image_components=None`` skips the image. snapshots/slices support ONLY the 9 real fields --
    the derived 'p' is available for ``image_components`` but not for recording (request txx/tyy/tzz
    and combine). See :func:`poststack_wavefield_plan` for the convention.

    HALF VELOCITY IS THE METHOD, not an option. The recorded traveltime is TWO-WAY, while the
    exploding reflector radiates ONE way; halving the velocity makes the reverse-propagated
    wavefront cover the one-way path in the two-way time, so every reflector refocuses at its TRUE
    depth in the last frame. Propagate at the true velocity and the front runs on to twice the
    depth: that is a wavefield, not a migration. In the elastic engine "half velocity" means
    HALVING BOTH vp AND vs (lambda and mu are derived from them, so both fall by 4) -- an image
    built by halving only vp would misplace every S-related event.

    ``velocity_scale`` (default 1.0) fine-tunes the migration velocity: v_mig = v * velocity_scale/2
    (1.05 faster, 0.95 slower).

    ``data`` is an Acquisition whose waveform keys say HOW to inject (mirroring the Maxwell engine,
    where the key names the field):
      'p'                    -> the isotropic EXPLODING REFLECTOR: injected into the three diagonal
                                stresses with the forward's stress-glut sign. This is the physical
                                post-stack model and the default reading of a zero-offset section.
      'vx'|'vy'|'vz'         -> injected into that velocity field with the force-source coupling
                                (dt * buoyancy), i.e. exactly as the forward would drive it.
      't**'                  -> injected into that stress with the dt coupling.

    ``image_components`` may name any of the 9 fields, plus the derived 'p' = -(txx+tyy+tzz)/3
    (the pressure -- for an exploding-reflector image this is usually the component you want, and
    it is the DEFAULT; a single velocity component carries a radiation-pattern imprint the
    pressure does not).

    DISPERSION WARNING: halving the velocity halves every wavelength, so the points-per-wavelength
    of the migration grid halves too. The Maxwell engine had to go to FD order 22 for exactly this
    reason (judge by NUMERICAL ANISOTROPY, not single-direction phase error). The same applies here,
    and the shortest wavelength is set by vs, not vp.
    """
    import copy
    nt = int(grid.nt)
    has_rec = (snapshots is not None) or (slices is not None)
    materials = copy.copy(materials)                       # never mutate the caller's model
    vsc = float(velocity_scale)
    # Half velocity, expressed once for both material models: the isotropic class scales vp and
    # vs, the VTI class scales all five stiffnesses by the square -- which leaves epsilon, delta
    # and gamma invariant, so the migration sees the forward's anisotropy (D-14).
    materials.scale_velocity(0.5 * vsc)

    ws = build_elastic_cpml_workspace(dFD, grid, materials, sim_dtype)
    eqs = ws['eqs']
    F, dg, dt = ws['fields'], ws['devito_grid'], ws['dt']
    buoy = ws['buoy']
    ad = tuple(ws['active_dims'])                    # 1D/2D/3D: same one migration program

    # --- validate outputs. image may be 'p' (derived) or a real field; snapshots/slices real only. ---
    image_components = tuple(image_components) if image_components else ()
    _bad = lambda comps, ok_p: [c for c in comps if c not in (set(BW_COMPS) | ({'p'} if ok_p else set()))]
    b = _bad(image_components, True)
    if b:
        raise ValueError(f"image_components {b}: must be 'p' or one of {sorted(BW_COMPS)}.")
    user_idx = []
    for wp, label in ((snapshots, "snapshots"), (slices, "slices")):
        if wp is not None:
            bb = _bad(wp.components, False)
            if bb:
                raise ValueError(f"{label}.components {bb}: elastic snapshots/slices support only the "
                                 f"9 real fields {sorted(BW_COMPS)} ('p' is derived -- request "
                                 f"txx/tyy/tzz and combine).")
            user_idx += [int(i) for i in wp.time_snapshot_indexes]
    if user_idx and min(user_idx) < 0:
        raise ValueError("snapshots/slices time_snapshot_indexes must be >= 0.")
    img_wanted = bool(image_components)
    n_run = max(user_idx + ([nt] if img_wanted else [0]))
    if n_run <= 0:
        raise ValueError("nothing to compute: pass image_components, snapshots, or slices.")

    # the time-reversed section becomes the source, zero-padded past nt for a super-run
    L = max(n_run, nt)
    time_range = TimeAxis(start=0, step=dt, num=L)
    src_terms, vel_terms = [], []      # stress-row / velocity-row injections (FORCE-ORDER-B)
    payload_dtype = source_payload_dtype(data, sim_dtype)      # O108
    for comp, w in data.waveforms.items():
        rev = np.ascontiguousarray(_as_numpy(w)[::-1]).astype(payload_dtype)
        if L > rev.shape[0]:
            rev = np.concatenate([rev, np.zeros((L - rev.shape[0],) + rev.shape[1:], dtype=sim_dtype)], axis=0)
        one = _rebuild_acquisition(data, waveforms={comp: rev},
                         dt=grid.dt, nt=L)
        # Injection targets + couplings: the SAME couplings the forward source uses.
        if comp == 'p':
            for tag, tgt in (('xx', 'txx'), ('yy', 'tyy'), ('zz', 'tzz')):
                src_terms += build_source_terms(
                    one, {'p': F[tgt]}, dg, time_range, grid, dFD, lambda _c: dt, sim_dtype,
                    name_prefix=f'rtmp{tag}', sign=-1.0, active_dims=ad, stagger_compensate=True)
        elif comp in BW_COMPS:
            scale = (dt * buoy[comp[1]]) if comp.startswith('v') else dt
            _t = build_source_terms(
                one, {comp: F[comp]}, dg, time_range, grid, dFD, lambda _c, s=scale: s, sim_dtype,
                name_prefix='rtm', sign=+1.0, active_dims=ad, stagger_compensate=True)
            (vel_terms if comp.startswith('v') else src_terms).extend(_t)
        else:
            raise ValueError(f"post-stack RTM data component {comp!r} is neither 'p' nor one of "
                             f"the 9 fields {BW_COMPS}.")

    # FORCE-ORDER-B (user ruling Q5, 2026-10-15): recorded VELOCITY data are injected into the
    # velocity rows through the one splice point, like every other velocity-row injection (between
    # the velocity and the stress update). Measured (evidence_FORCE_ORDER_B/logs/rtm_order.log): a
    # vz-data image moves by about v_mig*dt (+0.10..0.12 cell on the probe) against the old order and
    # a point reflector's peak drops ~2 %; pressure / stress data ('p', t_ij) are placed exactly as
    # before, so a 'p' image is bit for bit unchanged.
    _rtm_step = order_step(eqs, ws.get('eqs_velocity_end'), vel_terms, src_terms, dFD,
                           "elastic poststack RTM")
    require_force_splice(_rtm_step, _vel_rows(F), "elastic poststack RTM", steps=[_rtm_step])
    op = Operator(list(_rtm_step), name='ElasticPoststackRTM',
                  opt=('advanced', dFD.get('devito_opt_options', {}) or {}))
    for f in ws['state_fields']:
        f.data[:] = 0.0

    def _image_from(frame_of):        # frame_of(realfield) -> that field's step-nt (or n_run) frame
        img = {}
        for c in image_components:
            if c == 'p':              # pressure = -(txx+tyy+tzz)/3
                img['p'] = -(np.asarray(frame_of('txx')) + np.asarray(frame_of('tyy'))
                             + np.asarray(frame_of('tzz'))) / 3.0
            else:
                img[c] = np.asarray(frame_of(c)).copy()
        return img

    t0 = time.time()
    if not has_rec:
        op.apply(time_m=0, time_M=n_run - 1, dt=dt)
        slot = n_run % 2
        image = _image_from(lambda c: F[c].data[slot]) if img_wanted else None
        mpi_print(f"  Elastic post-stack RTM: half velocity (x{0.5 * vsc:.3f}), {n_run} steps; "
                  f"image {tuple(image_components)}; {time.time() - t0:.2f} s")
        return {'image': image, 'snapshots': None, 'slices': None}

    # Recording path. Capture the REAL fields the image needs at step nt (memory, via the source
    # slot) -- for 'p' that is txx/tyy/tzz -- then derive the image. image == snapshot @ nt.
    needed = set()
    for c in image_components:
        needed |= ({'txx', 'tyy', 'tzz'} if c == 'p' else {c})
    image_wp = (WavefieldParams(
        components=sorted(needed), time_snapshot_indexes=[nt],
        spatial_step_interval=(1, 1, 1), storage='memory') if needed else None)
    sink = {}
    run_and_stream(op, grid, dg, dict(F), list(ad),
                   record_wavefield_params=snapshots, record_wavefield_slices_params=slices,
                   source_wavefield_params=image_wp, dFD={**dFD, 'is_forward': True},
                   sim_dtype=sim_dtype, receivers=None, memory_sink=sink)
    image = _image_from(lambda c: sink['source'][c][0]) if img_wanted else None
    mpi_print(f"  Elastic post-stack RTM: half velocity (x{0.5 * vsc:.3f}), {n_run} steps; "
              f"image {tuple(image_components)}; {time.time() - t0:.2f} s")
    _wfs = sink.get('wavefield_streams') or [None]
    _sls = sink.get('slice_streams') or [None]
    return {'image': image, 'snapshots': _wfs[0], 'slices': _sls[0]}


class ElasticPoststackRTMMixin:
    """The post-stack reverse-time-migration verb of the elastic engine.

    The engine class in ``forward.py`` inherits this class when this module is present, so
    ``engine.poststack_rtm(...)`` works exactly as if the method were written there.

    poststack_rtm   exploding-reflector migration of a zero-offset section
    """

    # --------------------------------------------------------------- poststack RTM verb
    def poststack_rtm(self, *, sparse_injections, wavefield_extractions=None,
                      slice_extractions=None, velocity_scale=1.0):
        """
        .. note::

           **VTI rock (ElasticVTIDevito): validated 2026-10-19** (spec ENGINE_SPLIT_ELASTIC v1.2,
           gates V1-V4 in ``tests/GeoHawk/simulations/test_vti_poststack_rtm.py``; 2-D, CPU,
           float64). The VTI engine class uses this same verb; ``scale_velocity`` halves the speed
           in every direction (all five stiffnesses by factor^2, which leaves epsilon/delta/gamma
           unchanged -- D-14). Checked: a degenerate VTI rock gives the isotropic image (bitwise
           with the same absorbing-layer speed), a flat reflector images at its true depth, a 10 %
           wrong speed moves it by the predicted amount, and epsilon visibly moves an
           offset-section image. Not checked: 3-D, GPU, tilted (TTI) rock. The isotropic behaviour
           is unchanged and remains covered by the golden A/B.
Exploding-reflector post-stack migration (verb form, 2026-07-31). ``sparse_injections``
        = [the zero-offset section] ('p' = isotropic exploding reflector, or a raw field name).
        The image = the ``wavefield_extractions`` frame at step nt. Component rule: RAW field
        entries (e.g. ['txx']) stream like snapshots; the DERIVED pressure ['p']
        (= -(txx+tyy+tzz)/3) exists only as the step-nt image -- an entry components=['p'] must
        have time_snapshot_indexes == [nt]."""
        sp_in = _normalize_channel(sparse_injections, 'sparse_injections')
        wf_out = _normalize_channel(wavefield_extractions, 'wavefield_extractions', max_entries=1)
        sl_out = _normalize_channel(slice_extractions, 'slice_extractions', max_entries=1)
        if not sp_in:
            raise ValueError("poststack_rtm needs sparse_injections=[the zero-offset section].")
        data, _ = _merge_sparse_entries(sp_in, 'sparse_injections',
            active_dims=tuple(k for k, n in enumerate(self.grid.shape) if int(n) > 1))
        for e in sp_in:
            _apply_source_geometry(dict(), e, engine='elastic', geometries=('point',), gaussian=False)
        entry = wf_out[0] if wf_out else None
        slices = sl_out[0] if sl_out else None
        if entry is None and slices is None:
            raise ValueError("poststack_rtm produces nothing without wavefield_extractions= or "
                             "slice_extractions= (the image = the frame at step nt).")
        nt = int(self.grid.nt)
        derived_p = entry is not None and tuple(entry.components) == ('p',)
        if derived_p and [int(t) for t in entry.time_snapshot_indexes] != [nt]:
            raise ValueError("the derived pressure image 'p' exists only at step nt; an entry "
                             "components=['p'] must have time_snapshot_indexes == [nt].")
        t0 = time.time()
        out = elastic_poststack_rtm_devito(
            dict(self._dFD), self.grid, self.materials, self._padded_acq(data), self.sim_dtype,
            image_components=(('p',) if derived_p else ()),
            velocity_scale=velocity_scale,
            snapshots=(None if derived_p else entry), slices=slices)
        res = SimulationResult(wall_time=time.time() - t0)
        if entry is not None:
            if derived_p:
                res.wavefield_extractions = [{'p': np.asarray(out['image']['p'])[None]}]
            else:
                res.wavefield_extractions = [out['snapshots']]
        if sl_out:
            res.slice_extractions = [out['slices']]
        return res


#: The class the engine assembly (common/capabilities.py) adds to the engine class.
MIXIN = ElasticPoststackRTMMixin


__all__ = [
    'elastic_poststack_rtm_devito',
]
