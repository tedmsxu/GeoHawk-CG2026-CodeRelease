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

"""Maxwell post-stack reverse-time migration (RTM).

Post-stack (exploding-reflector) migration is independent of the reconstruction: the
time-reversed zero-offset data are injected as sources and propagated FORWARD, which is
stable for any sigma. Notes for maintainers: an older version of this note said the
migration runs "nt//2 steps", takes "the LAST snapshot", and uses "a private setup builder
duplicating the CPML stencil"; the code now takes the frames the caller requests (the image
is the frame at step nt, see poststack_rtm) and builds its operator with
build_maxwell_cpml_workspace (open question to the architect, docs package of 2026-10-12).
"""

import numpy as np
import time
from devito import Operator
from examples.seismic import TimeAxis
from GeoHawk.mpi_init import mpi_print
from GeoHawk.containers import _as_numpy
from GeoHawk.simulations.devito_utils import (
    _rebuild_acquisition, build_source_terms, source_payload_dtype)
from GeoHawk.containers import SimulationResult
from GeoHawk.simulations.devito_utils import (
    apply_source_geometry as _apply_source_geometry, merge_sparse_entries as _merge_sparse_entries,
    normalize_channel as _normalize_channel)
from typing import Tuple
from GeoHawk.simulations.common.poststack_rtm import (
    collect_poststack_recording, poststack_wavefield_plan)
from GeoHawk.simulations.maxwell.forward_utils import build_maxwell_cpml_workspace
from GeoHawk.simulations.maxwell.forward_propagators import build_tm_cpml_workspace
from typing import TYPE_CHECKING

# Grid (the finite-difference mesh: shape, cell size, origin) and MaterialGrid (permittivity,
# permeability and conductivity of the ground at every node) are named only in the type hints
# of maxwell_poststack_rtm_devito below. The imports sit under TYPE_CHECKING, which is False
# whenever the program actually runs: they are read only by code checkers (the CI lint step
# `ruff --select F82`, editors), so they can tell what the hints refer to. Nothing changes at
# run time.
if TYPE_CHECKING:
    from GeoHawk.containers import Grid
    from GeoHawk.simulations.common.forward_utils import MaterialGrid


# (Student note: the module maxwell_devito_adjoint named below no longer exists; it was merged
# into the Maxwell engine's other files long ago.)
# PackedCheckpointStore MOVED out of the Maxwell engine (2026-07-14): it is pure geometry+storage,
# zero Maxwell physics, and the elastic engine needs the identical container. It now lives in
# common/forward_utils.py; maxwell/forward_propagators.py imports it and re-exports it, which
# is what replaced the old `from maxwell_devito_adjoint import PackedCheckpointStore`.


def maxwell_poststack_rtm_devito(dFD: dict, grid: "Grid", materials: "MaterialGrid",
                                 data: np.ndarray, sim_dtype: type,
                                 image_components: Tuple[str, ...] = ('Ez',),
                                 cpml_variant: str = 'type0',
                                 velocity_scale: float = 1.0,
                                 snapshots=None, slices=None) -> dict:
    """Migrate a zero-offset (stacked) GPR section by post-stack reverse-time migration.

    Physics
    -------
    Exploding-reflector idea (glossary: *exploding reflector*): pretend every reflector fires at
    t = 0 and the wave travels up to the surface at HALF the true speed; then the one-way time
    to the surface equals the recorded two-way time. To migrate, the recorded traces are played
    BACKWARD in time (last sample first) as sources at the antenna positions, and the normal CPML
    forward solver is run in a medium whose permittivity is multiplied by 4 (speed
    v = 1/sqrt(eps*mu), so 4*eps halves v). After nt steps the wave has "un-travelled" to the
    reflectors: the field at that moment is the image.

    Parameters
    ----------
    dFD, grid, materials, sim_dtype
        As for a forward run (module docstring, "Common arguments"). ``materials`` is the TRUE
        model; it is copied and its epsilon multiplied by 4 / velocity_scale**2 (your object is
        not changed). For a 2-D TM engine the TM workspace is used.
    data : AcquisitionPhysicalSpace
        The zero-offset section: PADDED antenna positions (m) and waveforms[comp] of shape
        (nt, n_traces), in time order (they are reversed here).
    image_components : tuple of str, default ('Ez',)
        Components whose final frame is returned as the image; None or () to skip the image.
        The default suits a 3-D run. A 2-D TM run has no Ez: its electric field is Ey (the
        field pointing out of the x-z plane, with Hx and Hz), so there pass ('Ey',) or () --
        an unknown name raises ValueError before anything runs. The engine's
        ``poststack_rtm`` verb always passes () and returns the image as an extraction.
    cpml_variant : str, default 'type0'
        Storage version of the 3-D CPML ('type0', 'type1' or 'type3'); same physics.
    velocity_scale : float, default 1.0
        Extra factor on the migration speed (v *= velocity_scale).
    snapshots : WavefieldParams, optional
        Full frames of the migration "movie" at chosen steps.
    slices : WavefieldSliceParams, optional
        2-D slices at chosen steps.

    Returns
    -------
    dict
        'image': {component: frame at step nt} (or None), 'snapshots', 'slices' (arrays when the
        storage is 'memory', None when streamed to disk). Frames are in V/m for E components.

    Pitfalls
    --------
    * The image amplitude is not a reflection coefficient; only the positions are meaningful.
    * Steps beyond nt keep propagating with no source, so the image de-focuses again.
    * The data must be TIME-ZERO CORRECTED before they come here (see ``poststack_rtm``,
      Pitfalls): this function plays the record backward exactly as given.

    Details
    -------
    Time-reverse the recorded data `data` (a zero-offset AcquisitionPhysicalSpace: locations on
    the receiver surface, waveforms[comp]=[nt,npts]), inject it at those locations as a source,
    and propagate the CPML Maxwell solver FORWARD at HALF velocity.

    HALF VELOCITY IS THE METHOD, not an option: the migration permittivity is scaled x4 so the
    velocity is HALVED (v = c/sqrt(eps)). The recorded traveltime is two-way, the exploding reflector
    travels one way, so at half velocity every reflector focuses back to its TRUE depth. ``velocity_scale``
    (DEFAULT 1.0) fine-tunes it (v *= velocity_scale -> eps /= velocity_scale**2).

    OUTPUTS -- returns a dict {'image', 'snapshots', 'slices'}. TIME INDEX CONVENTION: these are
    PROPAGATION STEPS of the reverse-time march, where **step nt is the migrated image** (the fully
    reverse-propagated t=0 wavefield). The image is, by definition, the snapshot at step nt.
      * ``image_components`` -> ``image`` = {comp: frame @ step nt}. Pass None/() to skip it (and to
        allow the run to stop before nt when only earlier snapshots are requested).
      * ``snapshots`` (WavefieldParams) -> full volumes at its time_snapshot_indexes.
      * ``slices`` (WavefieldSliceParams) -> 2D slices at its indexes.
    A requested index BELOW nt is a frame of the migration movie -- bit-identical to that step of a
    full-nt run (causality). A requested index ABOVE nt (e.g. nt+100) keeps propagating after the
    reversed record is exhausted (source zero-padded past nt) -> free propagation, the image
    de-focuses past its depth. We run ONLY as far as the furthest requested step.
    Each Wavefield param's ``storage`` picks 'disk_stream' (memmap on disk; nothing returned here) or
    'memory' (arrays returned under 'snapshots'/'slices').

    ``cpml_variant`` ('type0'|'type1'|'type3') selects the CPML implementation (identical forward
    physics to round-off). 'type1' uses single-buffer psi -> ~1.5x less GPU memory. 'type3' is
    type1's slab-psi physics with E/H carried on a SINGLE time slot (``save=Buffer(1)``), which
    drops one whole-grid copy of the fields. This list was stale the moment the dispatcher learned
    'type3': the argument is handed straight to build_maxwell_cpml_workspace(variant=...), so a
    caller could already pass a value this docstring said was invalid.
    'type3' is also what pde_type 'cpml_type3' (alias 'cpml') selects, through
    MaxwellDevito._VARIANT_OF_PDE_TYPE. (An older line here said no pde_type maps to 'type3'
    because no type3 forward executor existed; both have existed since 2026-09-29.) For a 2-D TM
    grid ``cpml_variant`` is not read: the TM workspace follows dFD['psi_layout'] and
    dFD['time_buffer'] (1 for 'tm_cpml_type3', alias 'tm')."""
    import copy
    nt = grid.nt
    has_rec = (snapshots is not None) or (slices is not None)

    materials = copy.copy(materials)                                  # don't mutate the caller's model
    materials.epsilon = np.asarray(materials.epsilon) * (4.0 / float(velocity_scale) ** 2)
    # 2-D TM migrates on the 3-field TM workspace (the 6-field builder would be handed a
    # collapsed material array and die on a shape broadcast). Everything below is
    # dimension-agnostic: it works off the workspace's own active_dims.
    if dFD.get('PDE_type', '') == 'maxwell_equations_CPML_TM_mode':
        ws = build_tm_cpml_workspace(dFD, grid, materials, sim_dtype)
    else:
        ws = build_maxwell_cpml_workspace(dFD, grid, materials, sim_dtype, variant=cpml_variant)
    devito_grid, field_map, scaling_for = ws['devito_grid'], ws['field_map'], ws['scaling_for']
    active_dims = list(ws.get('active_dims', [0, 1, 2]))

    image_components, img_wanted, n_run = poststack_wavefield_plan(
        nt, image_components, snapshots, slices, field_map)

    # Time-reversed source, zero-padded past nt when n_run > nt (no injection after the record ends).
    L = max(n_run, nt)
    rev_wf = {}
    payload_dtype = source_payload_dtype(data, sim_dtype, footprint_ok=True)   # O108; O107: injected via build_source_terms
    for c, w in data.waveforms.items():
        arr = np.ascontiguousarray(_as_numpy(w)[::-1]).astype(payload_dtype)
        if L > arr.shape[0]:
            pad = np.zeros((L - arr.shape[0],) + arr.shape[1:], dtype=sim_dtype)
            arr = np.concatenate([arr, pad], axis=0)
        rev_wf[c] = arr
    data_rev = _rebuild_acquisition(data, waveforms=rev_wf,
                                                         dt=grid.dt, nt=L)
    time_range = TimeAxis(start=0, step=grid.dt, num=L)
    src_term = build_source_terms(data_rev, field_map, devito_grid, time_range, grid, dFD,
                                   scaling_for, sim_dtype, active_dims=active_dims, stagger_compensate=True)
    op = Operator(ws['eqs'] + src_term, name='MaxwellPoststackRTM')
    for f in ws['state_fields']:
        f.data[:] = 0.0

    if not has_rec:
        # Pure-image (default) fast path: march to n_run (== nt when the image is wanted) and read
        # the final frame -- bit-identical to the pre-2026-07-15 single-frame behaviour.
        op.apply(time_m=0, time_M=n_run - 1, dt=grid.dt)
        image = ({c: np.asarray(field_map[c].data[n_run % field_map[c].data.shape[0]]).copy()
                  for c in image_components} if img_wanted else None)
        mpi_print(f"  Post-stack RTM: propagated {n_run} steps; image {tuple(image_components)}")
        return {'image': image, 'snapshots': None, 'slices': None}

    result = collect_poststack_recording(op, grid, devito_grid, field_map, active_dims, nt,
                                         image_components, img_wanted, snapshots, slices,
                                         sim_dtype, dFD)
    mpi_print(f"  Post-stack RTM: propagated {n_run} steps; image {tuple(image_components)}; "
              f"snapshots={'mem' if result['snapshots'] else ('disk' if snapshots is not None else '-')}; "
              f"slices={'mem' if result['slices'] else ('disk' if slices is not None else '-')}")
    return result


class MaxwellPoststackRTMMixin:
    """The post-stack reverse-time-migration verb of the Maxwell engine.

    The engine class in ``forward.py`` inherits this class when this module is present, so
    ``engine.poststack_rtm(...)`` works exactly as if the method were written there.

    poststack_rtm   exploding-reflector migration of a zero-offset section
    """

    # --------------------------------------------------------------- poststack RTM verb
    def poststack_rtm(self, *, sparse_injections, wavefield_extractions=None,
                      slice_extractions=None, velocity_scale=1.0, cpml_variant=None):
        """Migrate a zero-offset GPR section with the exploding-reflector method and return the image.

        Physics
        -------
        Imagine every reflector "exploding" at t = 0 and sending a wave straight up: the
        zero-offset section is what the surface would record, but in one-way time, i.e. at half
        the two-way travel time. Running the recorded section backwards in time, injected at the
        antenna positions, through a medium with HALF the true velocity (eps multiplied by 4)
        refocuses the energy on the reflectors. The field at the last propagation step is the
        image. Mechanically this is an ordinary forward simulation of the time-reversed data.

        Parameters
        ----------
        sparse_injections : list with one AcquisitionPhysicalSpace
            The recorded zero-offset section: ``locations`` (n_traces, 3) in m, ``waveforms``
            {component: (nt, n_traces)}. Its ``footprint`` / ``gaussian_sigma`` sets how each
            trace is re-injected (None = point stations).
        wavefield_extractions, slice_extractions : list with one entry each
            What comes back. The image is the frame at propagation step nt: ask for it with an
            entry whose ``time_snapshot_indexes`` contains nt. Earlier steps give the migration
            "movie", later ones keep propagating past the focus. 'memory' entries come back on
            ``res``; 'disk_stream' entries are written to disk.
        velocity_scale : float
            Migration velocity v_mig = v * velocity_scale / 2. Default 1.0 (exactly half the
            model velocity).
        cpml_variant : None or 'type0' | 'type1' | 'type3'
            Override the CPML storage generation for this migration only. None (default) keeps
            the pde_type's own (``_VARIANT_OF_PDE_TYPE``). 'type3' (fields on one time slot,
            least memory) is allowed here because this verb never reads an earlier time level.

        Returns
        -------
        SimulationResult
            ``wavefield_extractions[0]`` / ``slice_extractions[0]``: the requested frames.

        Raises
        ------
        ValueError
            No data, a non-point data geometry, or no extraction requested.

        Pitfalls
        --------
        * TIME ZERO. The exploding-reflector picture needs each echo centred on its two-way
          time. A simulated (or real) radar trace is not: the source wavelet peaks some time
          after t = 0 (1.5/f0 for the Ricker wavelet of the tutorials, f0 = peak frequency), and the
          Maxwell engine applies the source current half a time step late. We do NOT correct
          for this; the record is played backward exactly as given. Remove the delay yourself
          (the usual GPR "time-zero correction"): shift every trace earlier by
          n0 = round(delay / dt) samples and pad the end with zeros. If you forget it, the
          backward wave runs the extra delay too long and the frame at step nt is focused too
          deep and smeared. Because the solver is linear and starts from rest, the uncorrected
          record's frame at step nt - n0 equals the corrected image (to round-off). Worked
          example and measured depth error: tutorials/maxwell/poststack_rtm_tm.py, sections 5
          and 8.

        Notes for maintainers
        ---------------------
        * Re-injection footprint: the library's projection footprint since O107.
        * cpml_variant added 2026-09-28 for the glacier migration on type3 (user order); quote
          the generation with any timing or memory reading. An unknown name raises in the first
          statement of build_maxwell_cpml_workspace, before anything is built.
        * The older note here called type3 "not a registered pde_type"; it is registered now
          (PDE_TYPES): 'cpml_type3' and, since 2026-10-18, 'tm_cpml_type3'. Of the verbs only the band
          save and the frequency Jacobian refuse type3 (measured 2026-10-18).
        """
        sp_in = _normalize_channel(sparse_injections, 'sparse_injections')
        wf_out = _normalize_channel(wavefield_extractions, 'wavefield_extractions', max_entries=1)
        sl_out = _normalize_channel(slice_extractions, 'slice_extractions', max_entries=1)
        if not sp_in:
            raise ValueError("poststack_rtm needs sparse_injections=[the zero-offset section].")
        data, _ = _merge_sparse_entries(sp_in, 'sparse_injections')
        if getattr(data, 'geometry', 'point') != 'point':
            raise ValueError("poststack_rtm supports point-geometry data entries today.")
        snapshots = wf_out[0] if wf_out else None
        slices = sl_out[0] if sl_out else None
        if snapshots is None and slices is None:
            raise ValueError("poststack_rtm produces nothing without wavefield_extractions= or "
                             "slice_extractions= (the image = the frame at step nt; request it "
                             "as an extraction entry with nt in time_snapshot_indexes).")
        dFD = dict(self._dFD)
        # O107: the data entry's footprint (or gaussian_sigma alias) takes the library's one
        # mapping -- the projection footprint, default 'kaiser'. Until O107 this verb hand-wrote
        # a node-sampled, renormalised Gaussian here; that definition is gone, not kept as a mode
        # (architect ruling, 2026-10-04).
        _apply_source_geometry(dFD, data, engine='maxwell poststack_rtm', geometries=('point',))
        d = self._padded_acq(data)
        t0 = time.time()
        # None -> the pde_type's own generation (unchanged behaviour); a name -> handed straight
        # to the builder, whose first statement refuses anything it does not know.
        variant = self._variant if cpml_variant is None else cpml_variant
        out = maxwell_poststack_rtm_devito(
            dFD, self.grid, self.materials, d, self.sim_dtype,
            image_components=(), cpml_variant=variant,
            velocity_scale=velocity_scale, snapshots=snapshots, slices=slices)
        res = SimulationResult(wall_time=time.time() - t0)
        if wf_out:
            res.wavefield_extractions = [out['snapshots']]
        if sl_out:
            res.slice_extractions = [out['slices']]
        return res

    # Which CPML storage generation (see PDE_TYPES) the post-stack migration uses for each
    # pde_type. Its only user is poststack_rtm, which hands it to
    # build_maxwell_cpml_workspace(variant=...).
    #
    # WHY every pde_type must be listed (no default): with a default, a pde_type nobody had
    # thought about would silently run another generation. Nothing would warn, and every
    # correctness test would still pass, because the generations differ only in memory
    # layout, not in physics.
    #
    # Notes for maintainers: a former note here said 'cpml_type3' was deliberately NOT listed
    # because no type3 forward executor existed. Both have since changed: PDE_TYPES maps
    # 'cpml_type3' to the type1 executor with dFD['time_buffer'] = 1, and this table maps it
    # to 'type3'. The rule behind the old note still holds: an entry here must land together
    # with the matching forward executor, or a caller gets half the feature and green tests.
    _VARIANT_OF_PDE_TYPE = {
        'cpml_type0':    'type0',   # reference, double-buffer psi
        'cpml_type1':    'type1',   # full-grid single-buffer psi
        'cpml_type2':    'type1',   # slab psi -- same reverse-time family as type1
        'cpml_type3':    'type3',   # slab psi + single-slot E/H
        'tm_cpml_type1': 'type0',   # 2-D TM: both TM names reached the old else branch and
        'tm_cpml_type2': 'type0',   # so got 'type0'; behaviour preserved verbatim here
        'tm_cpml_type3': 'type3',   # 2-D TM single-slot E/H; the TM path reads dFD, not this tag
        'lossy':         'type0',   # sponge / hard walls: no CPML generation to select
        'no_bc':         'type0',
    }

    @property
    def _variant(self):
        """The CPML storage generation of this engine's pde_type, from ``_VARIANT_OF_PDE_TYPE``."""
        try:
            return self._VARIANT_OF_PDE_TYPE[self.pde_type]
        except KeyError:
            raise ValueError(
                f"pde_type={self.pde_type!r} has no declared CPML storage generation. "
                f"Declare it in MaxwellDevito._VARIANT_OF_PDE_TYPE in the SAME change that "
                f"adds it to PDE_TYPES -- it must not fall back to 'type0', because a "
                f"generation that is silently not the one requested runs fine, matches the "
                f"reference bit for bit, and reports nothing. "
                f"Declared: {sorted(self._VARIANT_OF_PDE_TYPE)}.") from None


#: The class the engine assembly (common/capabilities.py) adds to the engine class.
MIXIN = MaxwellPoststackRTMMixin


__all__ = [
    'maxwell_poststack_rtm_devito',
]
