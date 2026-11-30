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

"""The USER LAYER of the telegrapher Devito engine (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md).

The telegrapher's equation -- the SCALAR damped electromagnetic wave

    mu * eps * d^2E/dt^2 + mu * sigma * dE/dt - Laplacian(E) = S

absorbed by an artificial-conductivity sponge -- is its OWN engine, parallel to
maxwell / acoustic / elastic (it used to be a MaxwellDevito pde_type). The forward verb:

    obj = TelegrapherDevito(grid=..., materials=..., space_order=4, pml=PMLParams(...))
    res = obj.forward_propagation(sparse_injections=[...], sparse_extractions=[...])  # forward in time
    res.sparse_extractions[0] / res.wall_time

Stack underneath:
    mpi_init -> containers -> devito_utils -> common/forward_utils.py (shared EM material + sponge)
             -> telegrapher/forward_utils.py -> telegrapher/forward_propagators.py -> THIS FILE
"""

import copy
import time
import json
import argparse
import numpy as np
from GeoHawk.mpi_init import get_mpi_rank, mpi_print
from GeoHawk.simulations.cli_utils import require_control_file
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, Grid, PMLParams, PlaneWaveInjection, SimulationResult,
    WavefieldParams, WavefieldSliceParams)
from GeoHawk.simulations.common.forward_utils import MaterialGrid, sponge_damping_profile
from GeoHawk.simulations.telegrapher.benchmark import TelegrapherGreenFunction3D
from GeoHawk.simulations.telegrapher.forward_utils import VALID_COMPONENTS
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
from GeoHawk.simulations.telegrapher.forward_propagators import (
    checkpoint_source_wavefield, run_forward, telegrapher_equation_devito_damp_BC)
from GeoHawk.simulations.common.capabilities import engine_capabilities


# user-facing pde_type -> internal solver key. One variant today: the sponge-damped scalar wave.
PDE_TYPES = {'damping': 'telegrapher_equation_damp_BC'}


class TelegrapherDevito(*engine_capabilities('telegrapher')):
    """The telegrapher Devito engine -- user entry point (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md).

    Constructor takes REAL NAMED PARAMETERS (no config dict). Base configuration (model /
    discretisation / boundary / precision) lives here; per-propagation inputs belong to the
    verbs. All five verbs are implemented on this engine (forward, post-stack RTM, and the
    three source-wavefield reconstruction routes).
    """

    def __init__(self, grid, materials, *, pde_type='damping', space_order=4,
                 pml=None, boundary_condition=None, dtype='float32', autotune=False,
                 opt_options=None, qc_damp_profile=False, qc_save_compiled_code=False):
        if pde_type not in PDE_TYPES:
            raise ValueError(f"pde_type={pde_type!r} unknown. Valid: {sorted(PDE_TYPES)}.")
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
        # Order-aware CFL bound on the physical interior (before padding).
        self.grid.check_FDTD_stability_condition(self.materials, FD_space_order=int(space_order))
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
            'pml_params': self.pml,
            'devito_autotune': autotune,
            'QC_damp_profile': qc_damp_profile, 'QC_save_compiled_code': qc_save_compiled_code,
            'source_type': 'point',
        }
        if opt_options is not None:
            self._dFD['devito_opt_options'] = opt_options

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
            sparse_extractions=None, wavefield_extractions=None, slice_extractions=None,
            boundary_extractions=None, checkpoint_extractions=None,
            frequency_wavefield_extractions=None):
        """Propagate FORWARD in time; returns a SimulationResult.

        Channel API (2026-07-30); the only sparse component is the scalar 'E'.
        ``sparse_injections`` [Acquisition] point sources; ``sparse_extractions`` [Acquisition]
        receivers (results mirror on ``res.sparse_extractions``); ``wavefield_extractions``
        (up to 2 per run -- the executor's two stream slots) / ``slice_extractions`` (1/run)
        full-volume / 2D-slice streams; ``boundary_extractions`` (1/run) the shared
        BoundaryBandParams effective-boundary store for later source reconstruction (the engine
        pins components=('E',) and seed_levels=2 -- the telegrapher is 2nd-order in time, so the
        seeds hold E at TWO levels). ``wavefield_injections`` = [PlaneWaveInjection] pre-loads
        the analytic plane-wave initial condition (state injection, mode='set'; dispersion
        validation) -- recorded-frame injection is not implemented for this engine and dies
        loudly. A seeded run cannot be captured: ``wavefield_injections`` together with
        ``boundary_extractions`` or ``checkpoint_extractions`` raises ValueError, because those
        marches do not load the initial field (SEED-ON-CAPTURE-REFUSE, 2026-10-20).

        ``frequency_wavefield_extractions`` (1/run) is the MONOCHROMATIC channel: a running
        DFT is added to the time loop so the run yields U(x, f) at the requested frequencies
        without storing the time history. Its accumulator is resident for the whole march --
        nothing streams -- see WavefieldFrequencyParams.
        """
        sp_in = _normalize_channel(sparse_injections, 'sparse_injections')
        wf_in = _normalize_channel(wavefield_injections, 'wavefield_injections', max_entries=1)
        sp_out = _normalize_channel(sparse_extractions, 'sparse_extractions')
        wf_out = _normalize_channel(wavefield_extractions, 'wavefield_extractions', max_entries=2)
        sl_out = _normalize_channel(slice_extractions, 'slice_extractions', max_entries=1)
        bd_out = _normalize_channel(boundary_extractions, 'boundary_extractions', max_entries=1)
        cp_out = _normalize_channel(checkpoint_extractions, 'checkpoint_extractions',
                                    max_entries=1)
        # O113: a capture run's checkpoint / band store requests are checked at entry by the one rule (devito_utils.
        # storage_request_dtype): a snapshot request means what it means on the forward run
        # (None follows the engine, narrower is honoured on the way out, wider is refused);
        # a checkpoint or band store is kept at the engine's precision and any other request
        # is refused. Before O113 these routes ignored the dtype in both directions.
        for _cp in cp_out:
            storage_request_dtype(_cp, self.sim_dtype, 'checkpoint_extractions[0]', 'checkpoint')
        for _bw in bd_out:
            storage_request_dtype(_bw, self.sim_dtype, 'boundary_extractions[0]', 'band')
        # Resolved before the capture check below (SEED-ON-CAPTURE-REFUSE review r1, item A): an
        # entry this engine cannot seed at all (standing_mode, a recorded frame) is refused by its
        # own message first, so the capture refusal's advice "run the seeded forward without the
        # capture" is only ever given for a seed that such a run would accept. Pure validation:
        # a run without a capture is unchanged.
        plane_wave = _resolve_wavefield_injections(wf_in, engine='telegrapher')
        if plane_wave is not None and plane_wave.kind == 'standing_mode':
            # kind='standing_mode' is the Maxwell engine's (user ruling 2026-10-20); this
            # engine's seeder would otherwise misread it (MAXWELL_EH_PRELOAD).
            raise ValueError(f"{type(self).__name__}: PlaneWaveInjection(kind='standing_mode') "
                             f"is implemented for the Maxwell engine only (MaxwellDevito); "
                             f"the telegrapher engine does not seed it. For Maxwell runs see also "
                             f"WavefieldState.")
        if wf_in and (cp_out or bd_out):
            # SEED-ON-CAPTURE-REFUSE (user ruling 2026-10-20, "refuse by name"). The checkpoint
            # branch below returns before wavefield_injections is even read, and the band saver
            # (telegrapher_forward_save_band_chunked) never calls the seeder, so a seeded capture
            # used to return normally with the seed silently dropped (measured on 017c6d0, with and
            # without an absorbing layer: the checkpoint store, its receiver trace and the band files
            # were bitwise identical with and without the seed). Honouring the seed there is a
            # separate future item.
            _capture = ' and '.join(n for n, v in (('boundary_extractions', bd_out),
                                                   ('checkpoint_extractions', cp_out)) if v)
            _what = (f"PlaneWaveInjection(kind={wf_in[0].kind!r})"
                     if isinstance(wf_in[0], PlaneWaveInjection) else type(wf_in[0]).__name__)
            raise ValueError(
                f"wavefield_injections=[{_what}] cannot be combined with {_capture}: the capture "
                f"march does not load an initial field, so the store would silently hold the "
                f"wavefield of the sources alone. Run the seeded forward without {_capture}; "
                f"capturing a seeded run is not supported.")
        if cp_out:
            # TWO-PHASE CAPTURE (2026-08-15), levelled onto maxwell. A capture forward is its own
            # run: combining it with the other extraction channels is refused, not dropped.
            cpc = cp_out[0]
            src_c, _ = _merge_sparse_entries(sp_in, 'sparse_injections')
            rec_c, rec_plan_c = _merge_sparse_entries(sp_out, 'sparse_extractions')
            t0c = time.time()
            outc = checkpoint_source_wavefield(
                dict(self._dFD), self.grid, self.materials,
                self._padded_acq(src_c), self.sim_dtype,
                c=cpc.n_checkpoints, save_times=None, cp=cpc, capture_only=True,
                checkpoint_backend=cpc.backend, checkpoint_dir=cpc.directory,
                rec_acq=(self._padded_acq(rec_c) if sp_out else None))
            resc = SimulationResult(wall_time=time.time() - t0c)
            resc.checkpoint_extractions = [cpc]
            if sp_out and outc.get('receivers') is not None:
                resc.sparse_extractions = _split_sparse_outputs(outc['receivers'], sp_out,
                                                                rec_plan_c)
            return resc
        fq_out = _normalize_channel(frequency_wavefield_extractions,
                                    'frequency_wavefield_extractions', max_entries=1)
        sources, _ = _merge_sparse_entries(sp_in, 'sparse_injections')
        receivers, rec_plan = _merge_sparse_entries(sp_out, 'sparse_extractions')
        snapshots = wf_out[0] if wf_out else None
        source_snapshots = wf_out[1] if len(wf_out) > 1 else None
        slices = sl_out[0] if sl_out else None
        boundary_band = bd_out[0] if bd_out else None
        dFD = dict(self._dFD)
        _apply_source_geometry(dFD, sources, engine='telegrapher', geometries=('point',))   # O107
        if plane_wave is not None:
            dFD['initial_field'] = plane_wave.to_dfd_spec()
        src = self._padded_acq(sources)
        # dispersion guardrail lives here (not the constructor): it needs the source spectrum.
        # Added 2026-08-13 (audit S3#27) -- maxwell and elastic have had it; the two engines
        # without it included the one where it matters most, since acoustic poststack RTM runs
        # at HALF velocity (v/2), which halves the wavelength and so halves points-per-wavelength
        # relative to the forward the caller sized the grid for. Under-resolution does not fail:
        # it makes reflections arrive late and ring, and the artifacts look like geology.
        check_grid_dispersion(self.grid, self.materials.velocity, src,
                              FD_space_order=dFD['FD_space_order'])

        rec = self._padded_acq(receivers)
        sink = {}
        dFD['_memory_sink'] = sink                 # per-entry 'memory' results come back here
        t0 = time.time()
        out = run_forward(
            dFD=dFD, grid=self.grid, materials=self.materials, sources=src, receivers=rec,
            record_wavefield_params=snapshots, source_wavefield_params=source_snapshots,
            record_wavefield_slices_params=slices,
            boundary_wavefield_params=boundary_band,
            frequency_wavefield_params=(fq_out[0] if fq_out else None),
            sim_dtype=self.sim_dtype)
        res = SimulationResult(wall_time=time.time() - t0,
                               boundary_extractions=(bd_out or None))
        if wf_out:
            # entry [1] rides the legacy source slot, whose memory data run_and_stream hands
            # back under sink['source'] rather than in 'wavefield_streams'. Until 2026-08-13
            # (audit S2#10) that key was never read here, so the second entry's data was
            # computed, copied and dropped -- res.<channel>[i] must mirror entry i.
            streams = list(sink.get('wavefield_streams') or [])
            if source_snapshots is not None:
                streams.append(sink.get('source'))
            res.wavefield_extractions = streams or None
        if sl_out:
            res.slice_extractions = sink.get('slice_streams')
        if fq_out:
            res.frequency_wavefield_extractions = sink.get('frequency_streams')
        if out is not None and hasattr(out, 'waveforms'):
            res.sparse_extractions = _split_sparse_outputs(out, sp_out, rec_plan)
        return res

    # PERMANENT alias (2026-08-23 rename; NAMING_CONVENTIONS.md rule 8): the canonical
    # verb name is forward_propagation -- terminology #1, "forward propagation" (G),
    # the symmetric partner of the exact adjoint propagation (G^T) verb. `fwd` stays
    # valid FOREVER for every existing test, workspace script and paper listing.
    fwd = forward_propagation


# =============================================================================
# CLI: GH_telegrapher_devito <config.json> [--fwd]
# Control file = model / solver / fwd, the same shape as every other column (the acoustic_vd
# entry is the reference). Until 2026-09-02 (O20) this entry had its own schema
# (model / pml / engine / sources / receivers) and wrote NOTHING -- a documented command line
# with no artefact; no test, example or driver in the tree used it (grep-counted at the change).
def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog='GH_telegrapher_devito',
        description="GeoHawk telegrapher (scalar damped EM wave) Devito engine. "
                    "JSON sections: model / solver / fwd.")
    p.add_argument("config", help="path to the JSON control file")
    p.add_argument("--fwd", action='store_true', help="run the forward (default action)")
    return p.parse_args(argv)


def main(argv=None):
    from GeoHawk.containers import WavefieldParams, WavefieldSliceParams
    args = parse_args(argv)
    require_control_file(args.config, 'telegrapher')          # O2b: a deliberate refusal, not a traceback
    with open(args.config) as f:
        cfg = json.load(f)
    model = cfg.get('model', {})
    solver = dict(cfg.get('solver', {}))
    if 'pml' in solver:
        solver['pml'] = PMLParams(**solver['pml'])
    obj = TelegrapherDevito(grid=Grid.load(str(model['grid'])),
                            materials=MaterialGrid.load(str(model['materials'])), **solver)
    sec = dict(cfg.get('fwd', {}))
    out_path = sec.pop('receiver_output', None)
    Acq = AcquisitionPhysicalSpace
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


if __name__ == '__main__':
    main()
