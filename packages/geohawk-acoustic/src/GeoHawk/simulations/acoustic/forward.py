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

# source: GeoHawk/simulations/acoustic/forward.py
#
# 3D constant-density acoustic FDTD (2nd-order in time, arbitrary-order in space)
# with a Convolutional Perfectly Matched Layer (CPML) absorbing boundary, built on
# Devito.
#
# Algorithm: Yang, Gao & Wang (2016), "RTM using effective boundary saving: A
# staggered grid GPU implementation", Computers & Geosciences 68:64-72, Section 4.1
# (Eqs. 8, 13-15), generalized from 2D (x,z) to 3D (x,y,z).
#
#   Split staggered-grid form (per axis w in {x,y,z}):
#       Aw = (1/kappa_w) * d_w p   + Phi_w        # first  derivative pass  (Aw at w-half node)
#       Pw = (1/kappa_w) * d_w Aw  + Psi_w        # second derivative pass  (Pw back on the node)
#       d2p/dt2 = v^2 * (Px + Py + Pz)            # 2nd-order leapfrog update of pressure p
#
#   CPML memory recursion (Eq. 14), nonzero only inside the PML:
#       Phi_w^n = b_w * Phi_w^{n-1} + (b_w - 1) * d_w p
#       Psi_w^n = b_w * Psi_w^{n-1} + (b_w - 1) * d_w Aw
#
#   Damping profile (Eq. 15, Collino-Tsogka):
#       d(u)  = d0 * (u/L)^power ,   d0 = -(power+1) * v * ln(R0) / (2 L)
#       b_w   = exp(-d(u) * dt) ,    c_w = b_w - 1          (kappa=1, alpha=0 basic CPML)
#
# This file is fully SELF-CONTAINED: it intentionally does NOT import from
# the Maxwell engine (simulations/maxwell/). It mirrors its architecture so a
# higher spatial FD order is enabled simply by raising dFD['FD_space_order'].


import os
import math
import time
import json
import warnings
import argparse
import numpy as np
import copy
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Union
from scipy.ndimage import zoom
from tqdm import tqdm
from devito import (
    Grid as DevitoGrid, Eq, Function, Inc, NODE, Operator, SparseTimeFunction, SubDomain,
    TimeFunction, configuration)
from examples.seismic import PointSource, Receiver, TimeAxis
from GeoHawk.mpi_init import GLOBAL_RANK, GLOBAL_SIZE, COMM as _comm, get_mpi_rank, mpi_print
from GeoHawk.simulations.cli_utils import require_control_file
from GeoHawk.containers import _as_numpy
from GeoHawk.containers import PMLParams as _PMLParams_base
from GeoHawk.simulations.common.forward_utils import (   # GRID_ORIGIN_ABSOLUTE
    to_placement_frame as _to_placement_frame,
    refuse_stations_outside_the_model as _refuse_stations_outside_the_model)
from GeoHawk.simulations.devito_utils import (
    AsyncChunkReader as _AsyncChunkReader, AsyncChunkWriter as _AsyncChunkWriter,
    apply_source_geometry as _apply_source_geometry, merge_sparse_entries as _merge_sparse_entries,
    normalize_channel as _normalize_channel,
    refuse_stations_outside_the_grid as _refuse_stations_outside_the_grid,
    split_sparse_outputs as _split_sparse_outputs, check_grid_dispersion, parse_boundary_condition,
    refuse_global_snapshot_under_mpi, storage_request_dtype)
from GeoHawk.containers import (
    AcquisitionPhysicalSpace, Grid, WavefieldParams as _Wavefield_params_base,
    WavefieldSliceParams as _Wavefield_slices_base)
from GeoHawk.containers import BoundaryBandParams, CheckpointParams, SimulationResult
from GeoHawk.simulations.acoustic.forward_utils import (
    DEFAULT_PERIODIC_FLUSH_INTERVAL, MaterialGrid, PMLParams, WavefieldParams,
    WavefieldSliceParams, acoustic_forward_eqs, build_acoustic_cpml_workspace,
    compute_cpml_1d_arrays_acoustic, validate_simulation_inputs)
from GeoHawk.simulations.acoustic.forward_propagators import (
    checkpoint_source_wavefield as _adj_checkpoint_source_wavefield,
    acoustic_equations_devito_CPML, run_forward)
from GeoHawk.simulations.acoustic.benchmark import acoustic_analytic_homogeneous_3D
from GeoHawk.simulations.common.capabilities import engine_capabilities


# Respect the environment variable if set, otherwise default to WARNING
configuration['log-level'] = os.environ.get('DEVITO_LOGGING', 'WARNING')


# The acoustic-private `boundary_wavefield_params` manifest class was REMOVED 2026-07-30:
# the band store now uses the SHARED containers.BoundaryBandParams (components=('p',),
# seed_levels=2 -- two seed time levels, because the scalar wave equation is 2nd-order in
# time). See BoundaryBandParams for the seeds-layout contract.


PDE_TYPES = {
    # Explicit names pin a FIXED implementation forever; the alias 'cpml' FLOATS and
    # always resolves to the fastest member (naming ruling 2026-08-19, as in Maxwell).
    # type1 = double-buffer full-grid phi/psi; type2 = single-buffer SLAB phi/psi with
    # whole-grid sweeps and per-axis Inc corrections (the gradient intermediate A stays
    # double-buffered in both -- it is stencil-read by the divergence pass).
    'cpml_type1': 'acoustic_equations_CPML',
    'cpml_type2': 'acoustic_equations_CPML',
}


PDE_TYPE_ALIASES = {'cpml': 'cpml_type2'}


_SLAB_PSI_TYPES = ('cpml_type2',)


class AcousticDevito(*engine_capabilities('acoustic')):
    """The acoustic Devito engine -- user entry point (docs/GEOHAWK_DEVITO_SIMULATION_ARCHITECTURE.md).

    Same verb standard as :class:`MaxwellDevito`: this file holds ``forward_propagation`` (alias
    ``fwd``); the other verbs (post-stack RTM, the exact adjoint G^T, the three source-wavefield
    reconstruction routes) come from the capability files of this folder, which
    ``engine_capabilities`` in common/capabilities.py adds to the class. One verb per propagation, never a mode argument (D18); each
    executes directly and returns a :class:`~GeoHawk.containers.SimulationResult`. The
    constructor takes REAL NAMED PARAMETERS (no config dict) -- a mistyped argument is a
    native TypeError.

    Example
    -------
        obj = AcousticDevito(grid=grid, materials=materials,   # materials: velocity/density
                             space_order=4, pml=PMLParams(width=10, faces=(...)),
                             dtype='float64')
        res = obj.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])  # -> res.sparse_extractions[0]
        res = obj.forward_propagation(sparse_injections=[src], boundary_extractions=[bw])  # -> band store on disk
    """

    def __init__(self, grid, materials, *, pde_type='cpml', space_order=4,
                 pml=None, boundary_condition=None, dtype='float32', cpml_plus_extra=1,
                 autotune=False, opt_options=None):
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
        self.pml = pml if pml is not None else PMLParams(width=1, faces=())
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
            'pml_a_max': self.pml.a_max, 'pml_n': self.pml.n,
            'pml_kappa_max': self.pml.kappa_max, 'pml_kappa_power': self.pml.kappa_power,
            'cpml_plus_extra': int(cpml_plus_extra), 'pml_params': self.pml,
            'psi_layout': ('slab' if pde_type in _SLAB_PSI_TYPES else 'full'),
            'devito_autotune': autotune,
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
    def forward_propagation(self, *, sparse_injections=None, sparse_extractions=None,
            wavefield_extractions=None, slice_extractions=None,
            boundary_extractions=None, checkpoint_extractions=None,
            frequency_wavefield_extractions=None):
        """Propagate FORWARD in time; returns a SimulationResult.

        Channel API (2026-07-30): LIST-valued channels of self-describing containers --
        ``sparse_injections`` [Acquisition] sources (point geometry, optional gaussian
        footprint), ``sparse_extractions`` [Acquisition] receivers (results mirror on
        ``res.sparse_extractions``), ``wavefield_extractions`` (1/run today -- single
        executor stream slot) / ``slice_extractions`` (1/run) full-volume / 2D-slice
        streams, ``boundary_extractions`` (1/run) the effective-boundary band store.

        ``frequency_wavefield_extractions`` (1/run, 2026-08-10) is the MONOCHROMATIC
        channel: a running DFT is added to the time loop and the run yields U(x, f) at
        the requested frequencies without ever storing the time history -- the input a
        frequency-domain method wants. Unlike the snapshot channels its accumulator is
        resident for the whole march (nothing can stream), so mind the RAM it reports;
        see WavefieldFrequencyParams for the transform convention.

        Engine constraint (inherited): a band-saving run cannot also record
        receivers -- run the observation forward separately.
        """
        sp_in = _normalize_channel(sparse_injections, 'sparse_injections')
        sp_out = _normalize_channel(sparse_extractions, 'sparse_extractions')
        wf_out = _normalize_channel(wavefield_extractions, 'wavefield_extractions', max_entries=1)
        sl_out = _normalize_channel(slice_extractions, 'slice_extractions', max_entries=1)
        bd_out = _normalize_channel(boundary_extractions, 'boundary_extractions', max_entries=1)
        cp_out = _normalize_channel(checkpoint_extractions, 'checkpoint_extractions',
                                    max_entries=1)
        fq_out = _normalize_channel(frequency_wavefield_extractions,
                                    'frequency_wavefield_extractions', max_entries=1)
        # O113: a capture run's checkpoint / band store requests are checked at entry by the one rule (devito_utils.
        # storage_request_dtype): a snapshot request means what it means on the forward run
        # (None follows the engine, narrower is honoured on the way out, wider is refused);
        # a checkpoint or band store is kept at the engine's precision and any other request
        # is refused. Before O113 these routes ignored the dtype in both directions.
        for _cp in cp_out:
            storage_request_dtype(_cp, self.sim_dtype, 'checkpoint_extractions[0]', 'checkpoint')
        for _bw in bd_out:
            storage_request_dtype(_bw, self.sim_dtype, 'boundary_extractions[0]', 'band')
        if cp_out:
            # TWO-PHASE CAPTURE (2026-08-15), levelled onto maxwell: this forward writes the
            # complete state at each checkpoint level into the CheckpointParams; the verb then
            # REPLAYS it instead of re-running the forward. Refused in combination with the
            # other extraction channels rather than silently dropped.
            busy = [n for n, v in (('wavefield_extractions', wf_out),
                                   ('slice_extractions', sl_out),
                                   ('boundary_extractions', bd_out),
                                   ('frequency_wavefield_extractions', fq_out)) if v]
            if busy:
                raise ValueError(
                    f"fwd(checkpoint_extractions=...) is a capture run and cannot be combined "
                    f"with {busy}; run the capture separately.")
            cpc = cp_out[0]
            src_c, _ = _merge_sparse_entries(sp_in, 'sparse_injections')
            rec_c, rec_plan_c = _merge_sparse_entries(sp_out, 'sparse_extractions')
            t0c = time.time()
            outc = _adj_checkpoint_source_wavefield(
                dict(self._dFD), self.grid, self.materials,
                self._padded_acq(src_c), self.sim_dtype,
                c=cpc.n_checkpoints, save_times=None,
                checkpoint_backend=cpc.backend, checkpoint_dir=cpc.directory,
                cp=cpc, capture_only=True,
                rec_acq=(self._padded_acq(rec_c) if sp_out else None))
            resc = SimulationResult(wall_time=time.time() - t0c)
            resc.checkpoint_extractions = [cpc]
            if sp_out and outc.get('receivers') is not None:
                resc.sparse_extractions = _split_sparse_outputs(outc['receivers'], sp_out,
                                                                rec_plan_c)
            resc.meta.update({k: v for k, v in outc.items()
                              if k not in ('frames', 'trace', 'receivers')})
            return resc
        sources, _ = _merge_sparse_entries(sp_in, 'sparse_injections')
        receivers, rec_plan = _merge_sparse_entries(sp_out, 'sparse_extractions')
        snapshots = wf_out[0] if wf_out else None
        slices = sl_out[0] if sl_out else None
        boundary_band = bd_out[0] if bd_out else None
        dFD = dict(self._dFD)
        _apply_source_geometry(dFD, sources, engine='acoustic', geometries=('point',), gaussian=True)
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
        validate_simulation_inputs(grid=self.grid, materials=self.materials,
                                   source=src, receivers=rec,
                                   source_wavefield_params=None,
                                   record_wavefield_params=snapshots,
                                   record_wavefield_slices_params=slices,
                                   boundary_wavefield_params=boundary_band,
                                   model_origin=self._model_origin)   # GRID_ORIGIN_ABSOLUTE: frame of src/rec
        sink = {}
        dFD['_memory_sink'] = sink                 # per-entry 'memory' results come back here
        t0 = time.time()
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
        if out is not None:
            if hasattr(out, 'waveforms'):
                res.sparse_extractions = _split_sparse_outputs(out, sp_out, rec_plan)
            else:
                res.meta['raw_seismogram'] = out
        return res

    # PERMANENT alias (2026-08-23 rename; NAMING_CONVENTIONS.md rule 8): the canonical
    # verb name is forward_propagation -- terminology #1, "forward propagation" (G),
    # the symmetric partner of the exact adjoint propagation (G^T) verb. `fwd` stays
    # valid FOREVER for every existing test, workspace script and paper listing.
    fwd = forward_propagation


# =============================================================================
# CLI: GH_acoustic_devito <config.json> [--fwd TYPE | --adj TYPE]
# =============================================================================
def _hydrate_solver(cfg):
    model = cfg.get('model', {})
    solver = dict(cfg.get('solver', {}))
    grid = Grid.load(str(model['grid']))
    materials = MaterialGrid.load(str(model['materials']))
    if 'pml' in solver:
        solver['pml'] = PMLParams(**solver['pml'])
    return AcousticDevito(grid=grid, materials=materials, **solver)


def parse_args():
    p = argparse.ArgumentParser(
        description="GeoHawk acoustic Devito engine. JSON sections: model / solver / fwd / adj.")
    p.add_argument("config", help="path to the JSON control file")
    p.add_argument("--fwd", action='store_true', help="run the forward (default action)")
    return p.parse_args()


def main():
    args = parse_args()
    require_control_file(args.config, 'acoustic')          # O2b: a deliberate refusal, not a traceback
    with open(args.config) as f:
        cfg = json.load(f)
    obj = _hydrate_solver(cfg)
    Acq = AcquisitionPhysicalSpace
    sec = dict(cfg.get('fwd', {}))
    out_path = sec.pop('receiver_output', None)
    for key in ('sparse_injections', 'sparse_extractions'):
        if key in sec:
            sec[key] = [Acq.load(str(p_)) for p_ in sec[key]]
    for key, cls in (('wavefield_extractions', WavefieldParams),
                     ('slice_extractions', WavefieldSliceParams)):
        if key in sec:
            sec[key] = [cls.load(str(p_)) for p_ in sec[key]]
    if 'boundary_extractions' in sec:
        sec['boundary_extractions'] = [BoundaryBandParams.load(str(p_))
                                       for p_ in sec['boundary_extractions']]
    res = obj.forward_propagation(**sec)
    if res.sparse_extractions is not None and out_path and get_mpi_rank() == 0:
        res.sparse_extractions[0].save(filename=str(out_path), overwrite=True)
        mpi_print(f"Receiver data saved to {out_path}")
    return res


if __name__ == "__main__":
    main()
