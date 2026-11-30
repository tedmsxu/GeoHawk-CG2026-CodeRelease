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
"""Shared parts of the test file ``tests/GeoHawk/simulations/test_shared_waveform.py``, moved here verbatim (toolbox P1-d,
TESTING-HELPERS, 2026-10-23) so that other test files can use them without importing a test
module. The test file imports them back under the same names.

Names: ENGINES, ENGINE_OF, NP, VERBS, _OFFS, _locs, _maxwell_variant, _run_verb.

A cross-engine helper (toolbox P1-e3): ENGINES holds the adjoint gate's builders plus three Maxwell variants;
ENGINE_OF names the engine of each entry for the conformance marks, so the Maxwell load in the variants is
part of one-case-per-engine testing (a Maxwell case is skipped by name when Maxwell is absent), not a dependency.
"""
import tempfile
import numpy as np
from GeoHawk.containers import (AcquisitionPhysicalSpace, SharedWaveform, WavefieldParams,
                                CheckpointParams, BoundaryBandParams, Grid, PMLParams)
from GeoHawk.testing import adjoint_gate_fixtures as _G   # the adjoint gate's engine fixtures (toolbox P1-d)
from GeoHawk.simulations.common.engine_registry import engine_module


def _maxwell_variant(pde, tm=False):
    def f(dtype):
        _mod = engine_module('maxwell', 'forward')
        MaxwellDevito, MaterialGrid = _mod.MaxwellDevito, _mod.MaterialGrid
        N, DX, nt = (40 if tm else 24), 0.05, 140
        v = 1.0 / np.sqrt(_G.MU0 * _G.EPS0 * 4.0)
        shape = (N, 1, N) if tm else (N, N, N)
        dt = 0.4 * DX / (v * np.sqrt(2 if tm else 3))
        g = Grid(shape=shape, spacing=(DX,) * 3, nt=nt, dt=dt)
        o = np.ones(shape)
        m = MaterialGrid(epsilon=_G.EPS0 * 4.0 * o, mu=_G.MU0 * o, sigma=0.0 * o, spacing=(DX,) * 3)
        faces = ("x-", "x+", "z-", "z+") if tm else ("x-", "x+", "y-", "y+", "z-", "z+")
        obj = MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                            pml=PMLParams(width=6, faces=faces, R_0=1e-6, power=3.0), dtype=dtype)
        A, B = (((13 * DX, 0.0, 19 * DX), (25 * DX, 0.0, 12 * DX)) if tm
                else ((9 * DX, 11 * DX, 13 * DX), (15 * DX, 12 * DX, 8 * DX)))
        return obj, dt, nt, 'Ey', 'Ey', A, B
    return f

ENGINES = dict(_G.ENGINES)

ENGINES['maxwell_tm_type2'] = _maxwell_variant('tm_cpml_type2', tm=True)

ENGINES['maxwell_3d_type2'] = _maxwell_variant('cpml_type2')

ENGINES['maxwell_3d_type3'] = _maxwell_variant('cpml_type3')

#: The engine (engine registry name) of each entry of ENGINES: the adjoint gate's table plus the Maxwell variants.
ENGINE_OF = {**_G.ENGINE_OF, 'maxwell_tm_type2': 'maxwell', 'maxwell_3d_type2': 'maxwell', 'maxwell_3d_type3': 'maxwell'}

VERBS = ('forward', 'adjoint', 'poststack_rtm', 'checkpoint', 'band', 'hybrid')

NP = 5

# footprints never share a cell (>= 2 cells apart along some axis): with shared cells the sparse
# loop's scatter order (OpenMP threads, device atomics) makes even the SAME array source
# non-reproducible at 1e-16 (p09: a 2.5-D line source, 4 threads vs 1)
_OFFS = [(0, 0), (3, 1), (-3, 1), (1, -3), (-1, 3)]

def _locs(obj, A):
    dx = obj.grid.spacing[0]
    has_y = obj.grid.shape[1] > 1
    return [[A[0] + i * dx, A[1] + (j * dx if has_y else 0.0), A[2] + j * dx] for i, j in _OFFS[:NP]]

def _run_verb(verb, factory, wf_of, tmp):
    obj, dt, nt, comp, rc, A, B = factory('float64')
    locs = _locs(obj, A)
    src = AcquisitionPhysicalSpace(locations=locs, waveforms={comp: wf_of()}, dt=dt, nt=nt)
    rec = AcquisitionPhysicalSpace(locations=[list(B)], components=(rc,), dt=dt, nt=nt)
    is_mx = type(obj).__name__ == 'MaxwellDevito'
    # Maxwell reconstructions emit one component: Ez in 3-D, Ey in the 2-D TM column
    fc = ('Ey' if obj.grid.shape[1] == 1 else 'Ez') if is_mx else rc

    def W(c=None, ts=None):
        return WavefieldParams(components=[c or rc], time_snapshot_indexes=ts or [nt // 2, nt - 1],
                               spatial_step_interval=(1, 1, 1), storage='memory')

    def captured_cp():
        cp = CheckpointParams(n_checkpoints=4, backend='ram')
        if is_mx:                                  # Maxwell replays from a captured store
            obj.forward_propagation(sparse_injections=[src], checkpoint_extractions=[cp])
        return cp

    if verb == 'forward':
        r = obj.forward_propagation(sparse_injections=[src], sparse_extractions=[rec],
                                    wavefield_extractions=[W()])
        out = [r.sparse_extractions[0].waveforms[rc], r.wavefield_extractions[0][rc]]
    elif verb == 'adjoint':
        r = obj.adjoint_propagation(sparse_injections=[src], sparse_extractions=[rec])
        out = [r.sparse_extractions[0].waveforms[rc]]
    elif verb == 'poststack_rtm':
        dc = {'ElasticDevito': 'vz', 'ElasticTTIDevito': 'vz'}.get(type(obj).__name__, rc)
        data = AcquisitionPhysicalSpace(locations=locs, waveforms={dc: wf_of()}, dt=dt, nt=nt)
        r = obj.poststack_rtm(sparse_injections=[data], wavefield_extractions=[W(dc, [nt])])
        out = [r.wavefield_extractions[0][dc]]
    elif verb == 'checkpoint':
        r = obj.checkpoint_wavefield_reconstruction(checkpoint_injections=[captured_cp()],
                                                     sparse_injections=[src], wavefield_extractions=[W(fc)])
        out = [r.wavefield_extractions[0][fc]]
    else:
        bw = BoundaryBandParams(directory=tempfile.mkdtemp(dir=tmp), base_filename='b', fd_order=4, n_chunk=64)
        obj.forward_propagation(sparse_injections=[src], boundary_extractions=[bw])
        if verb == 'band':
            r = obj.boundary_wavefield_reconstruction(boundary_injections=[bw], sparse_injections=[src],
                                                      wavefield_extractions=[W(fc)])
        else:
            r = obj.hybrid_wavefield_reconstruction(boundary_injections=[bw], checkpoint_injections=[captured_cp()],
                                                    sparse_injections=[src], wavefield_extractions=[W(fc)])
        out = [r.wavefield_extractions[0][fc]]
    return [np.asarray(o, np.float64) for o in out]
