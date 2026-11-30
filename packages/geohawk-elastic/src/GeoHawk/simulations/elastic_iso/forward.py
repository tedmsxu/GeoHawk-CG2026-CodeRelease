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

"""The USER LAYER of the elastic Devito engine (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md).

Same FIVE-VERB standard as MaxwellDevito / AcousticDevito:

    obj = ElasticDevito(grid=..., materials=...,          # materials: vp / vs / rho
                        space_order=4, pml=PMLParams(width=10, faces=(...)),
                        dtype='float64')
    res = obj.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])   # 'p' entry = explosive
    res = obj.forward_propagation(sparse_injections=[fsrc], sparse_extractions=[rec])  # 'fx/fy/fz' entry = force
    # the other verbs (post-stack RTM, the adjoint G^T, the three source-wavefield reconstruction
    # routes G^-1) come from the capability files of this folder (common/capabilities.py)

Isotropic velocity-stress (1D/2D/3D), six-face CPML, no free surface. The mathematics is
pinned in workspace ELASTIC_DEVITO_PDE.md; the stack underneath:

    mpi_init -> containers -> devito_utils -> forward_utils.py
             -> forward_propagators.py -> THIS FILE
"""

import argparse
import copy
import json
import time
import warnings
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Union
from GeoHawk.mpi_init import get_mpi_rank, mpi_print
from GeoHawk.simulations.cli_utils import require_control_file
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, BoundaryBandParams, CheckpointParams, Grid, PMLParams,
    SimulationResult, WavefieldParams, WavefieldSliceParams, _as_numpy)
from GeoHawk.simulations.common.forward_utils import (   # GRID_ORIGIN_ABSOLUTE
    to_placement_frame as _to_placement_frame,
    refuse_stations_outside_the_model as _refuse_stations_outside_the_model)
from GeoHawk.simulations.devito_utils import (
    apply_source_geometry as _apply_source_geometry, merge_sparse_entries as _merge_sparse_entries,
    normalize_channel as _normalize_channel,
    refuse_stations_outside_the_grid as _refuse_stations_outside_the_grid,
    resolve_wavefield_injections as _resolve_wavefield_injections,
    split_sparse_outputs as _split_sparse_outputs, check_grid_dispersion, parse_boundary_condition,
    refuse_global_snapshot_under_mpi, storage_request_dtype)
from GeoHawk.simulations.elastic_iso.forward_utils import (
    BW_CI, BW_COMPS, FIELD_STAGGER, MATERIAL_MODEL_ISOTROPIC, MaterialGrid, RECEIVER_COMPONENTS,
    SOURCE_COMPONENTS, build_elastic_cpml_workspace, compute_cpml_1d_arrays_elastic,
    elastic_forward_eqs, load_elastic_isotropic_material, validate_simulation_inputs)
from GeoHawk.simulations.elastic_iso.forward_propagators import (
    checkpoint_source_wavefield, elastic_equations_devito_CPML, run_forward)
from GeoHawk.simulations.elastic_iso.benchmark import elastic_analytic_explosion_3D
from GeoHawk.simulations.common.capabilities import engine_capabilities


PDE_TYPES = {
    # Explicit names pin a FIXED implementation forever; the alias 'cpml' FLOATS and
    # always resolves to the fastest member (naming ruling 2026-08-19, as in Maxwell).
    # type1 = full-grid single-buffer psi; type2 = SLAB psi (Functions on the
    # PMLSubDomains' own SubDimensions, per-axis middle-form Inc corrections).
    'cpml_type1': 'elastic_equations_CPML',
    'cpml_type2': 'elastic_equations_CPML',
}


PDE_TYPE_ALIASES = {'cpml': 'cpml_type2'}


_SLAB_PSI_TYPES = ('cpml_type2',)


#: Which engine class marches which material (ENGINE-SPLIT elastic, user ruling 2026-10-16): the material's
#: ENGINE_PACKAGE names its folder, this table the class to use there. Text for the refusal message only;
#: nothing is imported from it.
_ENGINE_CLASS_OF_PACKAGE = {
    'elastic_iso': 'GeoHawk.simulations.elastic_iso.forward.ElasticDevito',
    'elastic_vti': 'GeoHawk.simulations.elastic_vti.forward.ElasticVTIDevito',
}


class _ElasticEngineBody:
    """The forward modelling of the elastic engine, shared by the two engine classes ``ElasticDevito``
    (isotropic rock, this file) and ``ElasticVTIDevito`` (VTI rock, ``simulations/elastic_vti/forward.py``).

    Not an engine itself (ENGINE-SPLIT elastic, user ruling 2026-10-16): the update equations do not
    depend on the material family (they read the stiffness slots c11 ... c66 that both material classes
    provide), so the constructor and the forward verb are written once here. Each engine class adds the
    material class it accepts (``MATERIAL``) and its other verbs from its own folder.
    """

    def __init__(self, grid, materials, *, pde_type='cpml', space_order=4,
                 pml=None, boundary_condition=None, dtype='float32', cpml_plus_extra=1,
                 autotune=False, opt_options=None):
        # THE ENGINE CLASS DECIDES WHICH MATERIAL IT MARCHES (ENGINE-SPLIT elastic, user ruling 2026-10-16):
        # ElasticDevito takes the isotropic MaterialGrid, ElasticVTIDevito the MaterialGridVTI. The material
        # says which folder it belongs to (ENGINE_PACKAGE); the wrong one is refused here, by name.
        if getattr(materials, 'ENGINE_PACKAGE', None) != self.MATERIAL.ENGINE_PACKAGE:
            raise TypeError(
                f"{type(self).__name__} marches a {self.MATERIAL.__name__} only; got {type(materials).__name__}. "
                f"For that material use "
                f"{_ENGINE_CLASS_OF_PACKAGE.get(getattr(materials, 'ENGINE_PACKAGE', None), 'the engine class of its own package')}.")
        pde_type = PDE_TYPE_ALIASES.get(pde_type, pde_type)
        if pde_type not in PDE_TYPES:
            raise ValueError(f"pde_type={pde_type!r} unknown. Valid: {sorted(PDE_TYPES)}; "
                             f"the alias 'cpml' resolves to the fastest member "
                             f"(now 'cpml_type2').")
        self.pde_type = pde_type
        self.sim_dtype = np.dtype(dtype).type
        mpi_print(f"Requested simulation precision: {self.sim_dtype}")
        # Shared boundary API (PMLParams only; PEC is Maxwell-specific).
        pml = parse_boundary_condition(pml, boundary_condition)
        # Private padded copies: the engine NEVER mutates caller objects.
        self.grid = copy.deepcopy(grid)
        # GRID_ORIGIN_ABSOLUTE (user ruling 2026-10-20): station coordinates are ABSOLUTE, in the
        # frame of the grid the caller built; keep that grid's origin (before any padding) so
        # every verb can take it off the stations (common.forward_utils.to_placement_frame).
        self._model_origin = tuple(float(o) for o in self.grid.origin)
        self._model_shape = tuple(int(n) for n in self.grid.shape)   # B1: the physical model's node counts
        self.materials = copy.deepcopy(materials)
        self.pml = pml if pml is not None else PMLParams(width=0, faces=())
        # Order-aware CFL on the physical interior. `materials.velocity` is duck-typed: vp for
        # the isotropic model, the ANGULAR MAXIMUM of the qP phase velocity for VTI (for some
        # (epsilon, delta) that maximum sits at an oblique angle and exceeds both symmetry
        # directions, so a bound taken from vp0 or from max(c11,c33) is silently too permissive).
        self.grid.check_FDTD_stability_condition(self.materials, FD_space_order=int(space_order))
        # Becache-Fauqueux-Joly PML admissibility (D-13). This is the first place the PML FACES
        # are known, and a medium is not inadmissible on its own -- the medium-plus-boundary
        # combination is. NECESSARY, not sufficient: the long-run PML energy gate stays mandatory.
        self._check_pml_admissibility()
        if self.pml.width > 0 and len(self.pml.faces) > 0:
            self.grid.pad_pml(self.pml)
            self.materials.pad_pml(self.pml)
        self._dFD = {
            'PDE_type': PDE_TYPES[pde_type],
            'FD_space_order': int(space_order),
            'FD_time_order': 2,
            'dtype': self.sim_dtype,
            'pml_width': int(self.pml.width), 'pml_faces': list(self.pml.faces),
            'pml_R0': self.pml.R_0, 'pml_power': self.pml.power,
            'pml_a_max': self.pml.a_max, 'pml_n': self.pml.n,
            'pml_kappa_max': self.pml.kappa_max, 'pml_kappa_power': self.pml.kappa_power,
            'cpml_plus_extra': int(cpml_plus_extra), 'pml_params': self.pml,
            'psi_layout': ('slab' if pde_type in _SLAB_PSI_TYPES else 'full'),
            'devito_autotune': autotune,
            'source_type': 'point',
        }
        if opt_options is not None:
            self._dFD['devito_opt_options'] = opt_options

    def _check_pml_admissibility(self):
        """Refuse to build a PML around a medium that supports backward waves.

        Becache, Fauqueux & Joly (2003): in an anisotropic elastic medium a PML can be
        INTRINSICALLY unstable, independently of the discretisation, when for some mode and
        wavevector the components of phase and group velocity normal to the PML interface have
        opposite signs. The PML then amplifies rather than absorbs, and the blow-up appears only
        at late times -- a 2000-step production run will not reveal it.

        Only meaningful for a material that can answer the question (the isotropic model never
        violates it) and only when a PML is actually requested."""
        if self.pml.width <= 0 or not self.pml.faces:
            return
        if getattr(self.materials, 'allow_pml_unstable', False):
            return
        check = getattr(self.materials, 'becache_violation', None)
        if check is None:
            return
        normals = []
        for lab, vec in (('x', (1.0, 0.0, 0.0)), ('y', (0.0, 1.0, 0.0)), ('z', (0.0, 0.0, 1.0))):
            if f'{lab}-' in self.pml.faces or f'{lab}+' in self.pml.faces:
                normals.append(vec)
        if not normals:
            return
        v = check()
        if v['violated']:
            raise ValueError(
                f"the requested PML is Becache-Fauqueux-Joly INADMISSIBLE for this medium: mode "
                f"{v['mode']} at {np.degrees(v['theta']):.1f} deg from the symmetry axis has "
                f"phase and group velocity components of OPPOSITE sign normal to a PML face "
                f"(worst normalised product {v['worst']:.3e}), i.e. the medium supports backward "
                f"waves that the layer amplifies. This is a property of the CONTINUOUS problem; "
                f"no discretisation fixes it. Use a multi-axial PML or a sponge, reduce the "
                f"anisotropy, or set allow_pml_unstable=True on the material if you accept the "
                f"risk. Faces requested: {sorted(self.pml.faces)}.")

    def _padded_acq(self, acq):
        if acq is None:
            return None
        # GRID_ORIGIN_ABSOLUTE: absolute coordinates -> placement frame (take off the model
        # origin, then shift by the absorbing layer); the one conversion every engine shares.
        a = _to_placement_frame(acq, self._model_origin, (self.pml,), self.grid.spacing)
        _refuse_stations_outside_the_grid(a, self.grid, 'sparse entry')   # O122: no silent off-grid station
        # B1 (user ruling 2026-10-21): a station must lie inside the PHYSICAL model -- refused by name in
        # the absorbing layer (checked in absolute coordinates, after the grid check, so a station off the
        # grid altogether keeps that refusal and its wording).
        _refuse_stations_outside_the_model(
            acq, self._model_origin, self._model_shape, self.grid.spacing,
            self.pml.faces if (self.pml.width > 0 and len(self.pml.faces) > 0) else (), 'sparse entry')
        return a

    # ------------------------------------------------------------------ forward
    def forward_propagation(self, *, sparse_injections=None, wavefield_injections=None,
            sparse_extractions=None,
            wavefield_extractions=None, slice_extractions=None,
            boundary_extractions=None, checkpoint_extractions=None,
            frequency_wavefield_extractions=None):
        """Propagate FORWARD in time; returns a SimulationResult.

        Channel API (2026-07-30). ``sparse_injections`` [Acquisition]: each entry's PHYSICS is
        its waveform component keys (ELASTIC_DEVITO_PDE.md section 6) --
          'p'              isotropic moment-rate, injected into the three diagonal stresses
                           (pure P radiator; the old explosive_sources).
          'fx'/'fy'/'fz'   body force on that velocity component (radiates P and S; the old
                           force_sources).
          'Mxx'..'Myz'     the six components of a symmetric MOMENT-RATE tensor, each injected
                           into its own stress field as a stress glut (tau_ij -= dt*Mdot/dV).
                           'p' is the isotropic special case M = s*I, kept because it is what
                           an explosive source is; the two never disagree. Off-diagonals carry
                           NO factor of 2 (tau_xy is read by both the vx and the vy update, so
                           one injection already serves M_xy and M_yx) -- see
                           MOMENT_COMPONENTS. In a reduced dimension a component whose stress
                           drives no active velocity is a correct no-op, not an error.
                           Supported by the forward, the band-save forward and the checkpoint
                           recompute; the REVERSE (G^-1) march refuses them explicitly.
        One entry may carry both kinds; several entries need NOT share locations (the old
        co-location constraint is gone -- entries merge by column). ``sparse_extractions``
        [Acquisition] record any of the 9 raw fields vx vy vz txx tyy tzz txy txz tyz;
        per-entry results mirror on ``res.sparse_extractions``.

        ``wavefield_extractions`` / ``slice_extractions`` (one entry each per run) stream
        full volumes / 2D slices. ``boundary_extractions`` (one entry) saves the
        effective-boundary store that the band reconstruction (and the hybrid
        one) consumes: a thin shell of all 9 fields at EVERY time level, plus the final full frame
        ("seeds"). The field-update equations are untouched (the save is a read-only
        interpolate), so the forward stays bit-identical -- but it cannot be combined with
        wavefield/slice extraction (the chunked band loop drops the intermediate frames).

        ``wavefield_injections`` (one PlaneWaveInjection, kind='eigenmode' or 'cosine') starts
        the run from a plane-wave state instead of rest: 'eigenmode' seeds all nine fields from
        one complex amplitude each, 'cosine' seeds one field with amplitude*cos(k.x + phase).
        kind='plane_wave' (the two-field electromagnetic form) and kind='standing_mode' (Maxwell
        only) raise ValueError. A seeded run cannot be captured: together with
        ``boundary_extractions`` or ``checkpoint_extractions`` it raises ValueError, because
        those marches do not load the initial state (SEED-ON-CAPTURE-REFUSE, 2026-10-20).
        """
        sp_in = _normalize_channel(sparse_injections, 'sparse_injections')
        sp_out = _normalize_channel(sparse_extractions, 'sparse_extractions')
        wf_out = _normalize_channel(wavefield_extractions, 'wavefield_extractions', max_entries=1)
        sl_out = _normalize_channel(slice_extractions, 'slice_extractions', max_entries=1)
        bd_out = _normalize_channel(boundary_extractions, 'boundary_extractions', max_entries=1)
        cp_out = _normalize_channel(checkpoint_extractions, 'checkpoint_extractions',
                                    max_entries=1)
        wf_in = _normalize_channel(wavefield_injections, 'wavefield_injections', max_entries=1)
        # Resolved before the capture check below (SEED-ON-CAPTURE-REFUSE review r1, item A): an
        # entry this engine cannot seed at all (standing_mode, a recorded frame) is refused by its
        # own message first. Pure validation: a run without a capture is unchanged.
        plane_wave = _resolve_wavefield_injections(wf_in, engine='elastic')
        if plane_wave is not None and plane_wave.kind == 'standing_mode':
            # kind='standing_mode' is the Maxwell engine's (user ruling 2026-10-20); this
            # engine's seeder would otherwise misread it (MAXWELL_EH_PRELOAD).
            raise ValueError(f"{type(self).__name__}: PlaneWaveInjection(kind='standing_mode') "
                             f"is implemented for the Maxwell engine only (MaxwellDevito); "
                             f"the elastic engine does not seed it. For Maxwell runs see also "
                             f"WavefieldState.")
        if plane_wave is not None and plane_wave.kind == 'plane_wave':
            # ELASTIC-PLANEWAVE-REFUSE (user ruling A, 2026-10-21). kind='plane_wave' describes a
            # travelling wave by TWO fields tied by one impedance eta (the electromagnetic E/H
            # pair). An elastic plane wave involves up to nine fields (three particle velocities,
            # six stresses) and its polarization, so that form cannot express it; the elastic
            # seeder implements only 'eigenmode' and 'cosine'. Before this check the run stopped
            # inside the seeder with a bare KeyError: 'amplitudes'.
            raise ValueError(
                f"{type(self).__name__}: PlaneWaveInjection(kind='plane_wave') is not supported by "
                f"the elastic engine: its two-field form (component + partner tied by one "
                f"impedance eta) cannot describe an elastic wave, and the elastic seeder implements "
                f"only kind='eigenmode' and kind='cosine'. For a travelling wave use "
                f"kind='eigenmode' with omega and amplitudes={{field: complex amplitude}} for the "
                f"velocity and stress fields; for a single standing mode in one field use "
                f"kind='cosine'.")
        if wf_in and (cp_out or bd_out):
            # SEED-ON-CAPTURE-REFUSE (user ruling 2026-10-20, "refuse by name"). The checkpoint
            # branch below returns before wavefield_injections is read, and the band saver
            # (elastic_forward_save_band_chunked) never calls seed_elastic_plane_wave, so a seeded
            # capture used to return normally with the seed silently dropped (measured on
            # 017c6d0, isotropic and VTI: the checkpoint store and the band files were bitwise
            # identical with and without the seed). Honouring the seed there is a separate future
            # item.
            # The channel is normalised and resolved here, before the checkpoint branch.
            _capture = ' and '.join(n for n, v in (('boundary_extractions', bd_out),
                                                   ('checkpoint_extractions', cp_out)) if v)
            _kind = getattr(wf_in[0], 'kind', None)
            _what = (f"{type(wf_in[0]).__name__}(kind={_kind!r})" if _kind is not None
                     else type(wf_in[0]).__name__)
            # The elastic seeder understands kind='eigenmode' (one complex amplitude per field)
            # and kind='cosine' (one field, ELASTIC-COSINE-OMEGA); any other kind fails in a plain
            # run too (review r1, item A), so the advice says what such a run needs instead of
            # sending the caller to a call that also fails.
            _advice = (f"Run the seeded forward without {_capture}"
                       if _kind in ('eigenmode', 'cosine') else
                       f"This engine seeds only PlaneWaveInjection(kind='eigenmode') (one complex "
                       f"amplitude per field) or kind='cosine' (one field), so use one of those "
                       f"and run it without {_capture}")
            raise ValueError(
                f"{type(self).__name__}: wavefield_injections=[{_what}] cannot be combined with "
                f"{_capture}: the capture march does not load an initial field, so the store "
                f"would silently hold the wavefield of the sources alone. {_advice}; capturing a "
                f"seeded run is not supported.")
        # O113: a capture run's checkpoint / band store requests are checked at entry by the one rule (devito_utils.
        # storage_request_dtype): a snapshot request means what it means on the forward run
        # (None follows the engine, narrower is honoured on the way out, wider is refused);
        # a checkpoint or band store is kept at the engine's precision and any other request
        # is refused. Before O113 these routes ignored the dtype in both directions.
        for _cp in cp_out:
            storage_request_dtype(_cp, self.sim_dtype, 'checkpoint_extractions[0]', 'checkpoint')
        for _bw in bd_out:
            storage_request_dtype(_bw, self.sim_dtype, 'boundary_extractions[0]', 'band')
        fq_out = _normalize_channel(frequency_wavefield_extractions,
                                    'frequency_wavefield_extractions', max_entries=1)
        if cp_out:
            # TWO-PHASE CAPTURE (2026-08-15), the shape maxwell has always had: this forward
            # writes the complete state at each checkpoint level into the CheckpointParams, and
            # the checkpoint reconstruction later REPLAYS it instead of re-running the
            # forward. Refused in combination with the other extraction channels rather than
            # silently dropped -- a capture forward is its own run.
            busy = [n for n, v in (('wavefield_extractions', wf_out),
                                   ('slice_extractions', sl_out),
                                   ('boundary_extractions', bd_out),
                                   ('frequency_wavefield_extractions', fq_out)) if v]
            if busy:
                raise ValueError(
                    f"fwd(checkpoint_extractions=...) is a capture run and cannot be combined "
                    f"with {busy}; run the capture separately.")
            cp = cp_out[0]
            sources_c, _ = _merge_sparse_entries(sp_in, 'sparse_injections',
            active_dims=tuple(k for k, n in enumerate(self.grid.shape) if int(n) > 1))
            rec_c, rec_plan_c = _merge_sparse_entries(sp_out, 'sparse_extractions',
            active_dims=tuple(k for k, n in enumerate(self.grid.shape) if int(n) > 1))
            t0c = time.time()
            outc = checkpoint_source_wavefield(
                dict(self._dFD), self.grid, self.materials,
                self._padded_acq(sources_c), self.sim_dtype,
                save_times=None,
                c=cp.n_checkpoints, checkpoint_backend=cp.backend,
                checkpoint_dir=cp.directory, checkpoint_full_psi=cp.full_psi,
                cp=cp, capture_only=True,
                rec_acq=(self._padded_acq(rec_c) if sp_out else None))
            resc = SimulationResult(wall_time=time.time() - t0c)
            resc.checkpoint_extractions = [cp]
            if sp_out and outc.get('receivers') is not None:
                resc.sparse_extractions = _split_sparse_outputs(outc['receivers'], sp_out,
                                                                rec_plan_c)
            resc.meta.update({k: v for k, v in outc.items()
                              if k not in ('frames', 'trace', 'receivers')})
            return resc
        for e in sp_in:
            _apply_source_geometry(dict(), e, engine='elastic', geometries=('point',))
        sources, _ = _merge_sparse_entries(sp_in, 'sparse_injections',
            active_dims=tuple(k for k, n in enumerate(self.grid.shape) if int(n) > 1))
        receivers, rec_plan = _merge_sparse_entries(sp_out, 'sparse_extractions',
            active_dims=tuple(k for k, n in enumerate(self.grid.shape) if int(n) > 1))
        snapshots = wf_out[0] if wf_out else None
        slices = sl_out[0] if sl_out else None
        boundary_band = bd_out[0] if bd_out else None

        dFD = dict(self._dFD)
        _apply_source_geometry(dFD, sources, engine='elastic', geometries=('point',))   # O107: the real dFD
        if plane_wave is not None:
            # A STATE pre-load (mode='set' by definition). An 'eigenmode' entry carries one
            # complex amplitude per component, computed by the caller -- for the dispersion gate,
            # from its own independent Christoffel solve; a 'cosine' entry names one field.
            dFD['initial_field'] = plane_wave.to_dfd_spec()
        src = self._padded_acq(sources)
        rec = self._padded_acq(receivers)
        # dispersion guardrail: the SHORTEST wavelength is set by the SLOWEST speed = vs
        # `velocity_min` is the derived interface: vs for the isotropic model (vp where vs = 0),
        # and for VTI the angular MINIMUM of the qSV GROUP velocity, which under triplication
        # falls far below Vs0. Feeding the guardrail Vs0 there under-resolves the grid by that
        # factor and the artifacts look like geology.
        vs_guard = _as_numpy(self.materials.velocity_min)
        check_grid_dispersion(self.grid, vs_guard, src, FD_space_order=dFD['FD_space_order'])
        t0 = time.time()
        sink = {}
        dFD['_memory_sink'] = sink                 # per-entry 'memory' results come back here
        out = run_forward(
            dFD=dFD, grid=self.grid, materials=self.materials,
            sources=src, receivers=rec,
            record_wavefield_params=snapshots, record_wavefield_slices_params=slices,
            boundary_wavefield_params=boundary_band,
            frequency_wavefield_params=(fq_out[0] if fq_out else None),
            sim_dtype=self.sim_dtype)
        res = SimulationResult(wall_time=time.time() - t0,
                               boundary_extractions=(bd_out or None))
        if wf_out:
            res.wavefield_extractions = sink.get('wavefield_streams')
        if sl_out:
            res.slice_extractions = sink.get('slice_streams')
        if fq_out:
            res.frequency_wavefield_extractions = sink.get('frequency_streams')
        if out is not None and hasattr(out, 'waveforms'):
            res.sparse_extractions = _split_sparse_outputs(out, sp_out, rec_plan)
        elif out is not None:
            res.meta['forward_probe_trace'] = out      # band-save path returns the probe trace
        return res

    # PERMANENT alias (2026-08-23 rename; NAMING_CONVENTIONS.md rule 8): the canonical
    # verb name is forward_propagation -- terminology #1, "forward propagation" (G),
    # the symmetric partner of the exact adjoint propagation (G^T) verb. `fwd` stays
    # valid FOREVER for every existing test, workspace script and paper listing.
    fwd = forward_propagation


class ElasticDevito(_ElasticEngineBody, *engine_capabilities('elastic_iso')):
    """The elastic Devito engine -- user entry point (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md).

    Constructor takes REAL NAMED PARAMETERS (no config dict): a mistyped argument is
    a native TypeError. Base configuration (model / discretisation / boundary /
    precision / execution) lives here; per-propagation inputs belong to the verbs.
    Every verb executes directly and returns a SimulationResult.
    """

    #: The material this engine class marches (ENGINE-SPLIT elastic): an isotropic rock (vp, vs, rho).
    MATERIAL = MaterialGrid


# =============================================================================
# CLI: GH_elastic_devito <config.json> [--fwd TYPE]
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(
        description="GeoHawk elastic Devito engine. JSON sections: model / solver / fwd.")
    p.add_argument("config", help="path to the JSON control file")
    p.add_argument("--fwd", action='store_true', help="run the forward (default action)")
    return p.parse_args()


def main():
    args = parse_args()
    require_control_file(args.config, 'elastic')          # O2b: a deliberate refusal, not a traceback
    with open(args.config) as f:
        cfg = json.load(f)
    model = cfg.get('model', {})
    solver = dict(cfg.get('solver', {}))
    if 'pml' in solver:
        solver['pml'] = PMLParams(**solver['pml'])
    obj = ElasticDevito(grid=Grid.load(str(model['grid'])),
                        materials=MaterialGrid.load(str(model['materials'])), **solver)
    sec = dict(cfg.get('fwd', {}))
    out_path = sec.pop('receiver_output', None)
    Acq = AcquisitionPhysicalSpace
    # channel values in a JSON config are LISTS of paths, mirroring the API
    for key in ('sparse_injections', 'sparse_extractions'):
        if key in sec:
            sec[key] = [Acq.load(str(p)) for p in sec[key]]
    for key, cls in (('wavefield_extractions', WavefieldParams),
                     ('slice_extractions', WavefieldSliceParams)):
        if key in sec:
            sec[key] = [cls.load(str(p)) for p in sec[key]]
    res = obj.forward_propagation(**sec)
    if res.sparse_extractions is not None and out_path and get_mpi_rank() == 0:
        res.sparse_extractions[0].save(filename=str(out_path), overwrite=True)
        mpi_print(f"Receiver data saved to {out_path}")
    return res


if __name__ == "__main__":
    main()
