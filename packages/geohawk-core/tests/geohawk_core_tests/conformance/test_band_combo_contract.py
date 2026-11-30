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

"""The band-save combination contract, uniform across the four engines.

WHY (audit 2026-08-13, S2#8). The chunked band-save loop bypasses the ordinary march, so some
channels cannot ride along with `boundary_extractions`. What the four engines DID about that
had drifted into three behaviours: acoustic and telegrapher raised, elastic and maxwell
silently dropped the receivers (the band was written, the run returned normally, and
`res.sparse_extractions` was None with no hint that the request had been discarded), and the
frequency channel was silently dropped by ALL FOUR. Behavioural inconsistency is itself the
trap: a user who learned on acoustic that the combination is refused would reasonably assume a
maxwell run that did NOT refuse had honoured it.

The contract, as everywhere since the 2026-08-12 wavefield_injections fix: HONOUR OR REFUSE.
These four engines' band paths refuse; the refusal must be a raise naming the conflict, and it
must happen BEFORE the band is written (no half-completed runs).
"""
import numpy as np
import pytest

from GeoHawk.containers import (
    BoundaryBandParams, WavefieldFrequencyParams as FQP)
from GeoHawk.testing.conformance import conformance_params, lazy_engine_module, requires_engines

# WHY THE ENGINES ARE NOT IMPORTED HERE (CORE-TESTS-M0, architect ruling CLAUDE_R0_PLACEMENT section 20).
# This file ships with geohawk-core, the part every GeoHawk installation has, because it checks one rule on FOUR
# engines (Maxwell, constant-density acoustic, isotropic elastic, telegrapher); any of them may be absent from an
# installation. The file used to skip ITSELF as a whole when Maxwell was absent (pytest.importorskip at the top),
# so every case vanished without saying which engine was missing. Now no engine is imported when the file is
# read: MX, AC, EL and TG are "lazy" handles that import the engine module the first time a name of it is used,
# i.e. inside a test. Each case carries the conformance mark of the engine it runs; when that engine is not
# installed, that case alone is skipped with the reason "conformance: engine not installed: <engine>".
MX = lazy_engine_module('maxwell', 'forward')
AC = lazy_engine_module('acoustic', 'forward')
EL = lazy_engine_module('elastic_iso', 'forward')
TG = lazy_engine_module('telegrapher', 'forward')

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
N, NT = 21, 10
DX = 0.05

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker

_cluster_only = cluster_only_marker()


def _maxwell(tmp):
    dt = 0.4 * DX / ((1 / np.sqrt(EPS0 * MU0)) * np.sqrt(3.0))
    shape, sp = (N,) * 3, (DX,) * 3
    g = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=dt)
    m = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    sol = MX.MaxwellDevito(grid=g, materials=m, pde_type='cpml_type2', space_order=4,
                           pml=MX.PMLParams(width=4, faces=('x-', 'x+')), dtype='float64')
    wav = np.zeros((NT, 1)); wav[2, 0] = 1.0
    Acq = MX.AcquisitionPhysicalSpace
    src = Acq(locations=[[10 * DX, 10 * DX, 10 * DX]], waveforms={'Ey': wav}, dt=g.dt, nt=NT)
    rec = Acq(locations=[[8 * DX, 10 * DX, 10 * DX]],
              waveforms={'Ey': np.zeros((NT, 1))}, dt=g.dt, nt=NT)
    return sol, src, rec, 'Ey'


def _acoustic(tmp):
    v = 3000.0
    dt = 0.25 * DX * 100 / (v * np.sqrt(3) * 1.2)
    shape, sp = (N, 1, N), (DX * 100,) * 3
    g = AC.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=dt)
    m = AC.MaterialGrid(velocity=np.full(shape, v), spacing=sp, origin=(0.0,) * 3)
    sol = AC.AcousticDevito(grid=g, materials=m, space_order=4, dtype='float64',
                            pml=AC.PMLParams(width=4, faces=('x-', 'x+')))
    wav = np.zeros((NT, 1)); wav[2, 0] = 1.0
    Acq = AC.AcquisitionPhysicalSpace
    src = Acq(locations=[[10 * sp[0], 0.0, 10 * sp[2]]], waveforms={'p': wav}, dt=g.dt, nt=NT)
    rec = Acq(locations=[[8 * sp[0], 0.0, 10 * sp[2]]],
              waveforms={'p': np.zeros((NT, 1))}, dt=g.dt, nt=NT)
    return sol, src, rec, 'p'


def _elastic(tmp):
    dxe = 10.0
    dt = 0.25 * dxe / (3000.0 * np.sqrt(3) * 1.2)
    shape, sp = (N, 1, N), (dxe,) * 3
    g = EL.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=dt)
    o = np.ones(shape)
    m = EL.MaterialGrid(vp=o * 3000.0, vs=o * 1700.0, rho=o * 2200.0,
                        spacing=sp, origin=(0.0,) * 3)
    sol = EL.ElasticDevito(grid=g, materials=m, space_order=4, dtype='float64',
                           pml=EL.PMLParams(width=4, faces=('x-', 'x+')))
    wav = np.zeros((NT, 1)); wav[2, 0] = 1.0
    Acq = EL.AcquisitionPhysicalSpace
    src = Acq(locations=[[10 * dxe, 0.0, 10 * dxe]], waveforms={'p': wav}, dt=g.dt, nt=NT)
    rec = Acq(locations=[[8 * dxe, 0.0, 10 * dxe]],
              waveforms={'vz': np.zeros((NT, 1))}, dt=g.dt, nt=NT)
    return sol, src, rec, 'vz'


def _telegrapher(tmp):
    dt = 0.4 * DX / ((1 / np.sqrt(3.2 * EPS0 * MU0)) * np.sqrt(3.0))
    shape, sp = (N, 1, N), (DX,) * 3
    g = TG.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=dt)
    m = TG.MaterialGrid(epsilon=np.full(shape, 3.2 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    sol = TG.TelegrapherDevito(grid=g, materials=m, space_order=4, dtype='float64',
                               pml=TG.PMLParams(width=4, faces=('x-', 'x+')))
    wav = np.zeros((NT, 1)); wav[2, 0] = 1.0
    Acq = TG.AcquisitionPhysicalSpace
    src = Acq(locations=[[10 * DX, 0.0, 10 * DX]], waveforms={'E': wav}, dt=g.dt, nt=NT)
    rec = Acq(locations=[[8 * DX, 0.0, 10 * DX]],
              waveforms={'E': np.zeros((NT, 1))}, dt=g.dt, nt=NT)
    return sol, src, rec, 'E'


ENGINES = {'maxwell': _maxwell, 'acoustic': _acoustic,
           'elastic': _elastic, 'telegrapher': _telegrapher}
#: The registry name of the engine each case runs (the case ids keep the short names above).
ENGINE_OF = {'maxwell': 'maxwell', 'acoustic': 'acoustic', 'elastic': 'elastic_iso', 'telegrapher': 'telegrapher'}


@pytest.mark.parametrize("engine", conformance_params(sorted(ENGINES), ENGINE_OF))
@pytest.mark.parametrize("channel", ["sparse_extractions", "frequency_wavefield_extractions"])
def test_band_save_refuses_channels_it_cannot_honour(engine, channel, tmp_path):
    """Every engine must RAISE when band-save is combined with a channel its chunked loop
    cannot serve -- not run the band and quietly return without the requested results."""
    sol, src, rec, comp = ENGINES[engine](tmp_path)
    bw = BoundaryBandParams(directory=str(tmp_path / engine), base_filename='bb')
    kw = {'sparse_extractions': [rec]} if channel == 'sparse_extractions' else \
         {'frequency_wavefield_extractions': [FQP(components=[comp],
                                                  frequencies=[1.0 / (NT * sol.grid.dt)])]}
    with pytest.raises((ValueError, NotImplementedError)):
        sol.fwd(sparse_injections=[src], boundary_extractions=[bw], **kw)


@requires_engines('maxwell', module='wavefield_reconstruction')
@_cluster_only
def test_reconstruction_refuses_a_store_without_a_manifest(tmp_path):
    """Audit 2026-08-13, S2#9, part 1: a band directory WITHOUT a manifest must be refused.

    The order guarantee makes this the killed-forward detector: `run_chunked_band_save` deletes
    the manifest before truncating the band and rewrites it only after the save completes, so a
    forward killed mid-run leaves band+seeds with no manifest -- exactly this state. Before the
    fix, every engine's reverse checked only that the band FILE existed, and a pre-allocated,
    half-written band read back as zeros for the missing levels."""
    sol, src, rec, comp = _maxwell(tmp_path)
    bw = BoundaryBandParams(directory=str(tmp_path / 'store'), base_filename='bb')
    sol.fwd(sparse_injections=[src], boundary_extractions=[bw])
    import os
    assert os.path.exists(bw.manifest_path()), "forward should have written the manifest"
    os.remove(bw.manifest_path())                       # simulate the killed forward
    sol2, src2, _, _ = _maxwell(tmp_path)
    bw2 = BoundaryBandParams(directory=str(tmp_path / 'store'), base_filename='bb')
    with pytest.raises(FileNotFoundError, match="KILLED|manifest"):
        sol2.boundary_wavefield_reconstruction(sparse_injections=[src2],
                                               boundary_injections=[bw2])


@requires_engines('maxwell', module='wavefield_reconstruction')
@_cluster_only
def test_reconstruction_refuses_a_store_from_a_different_run(tmp_path):
    """Part 2: a manifest whose nt does not match this run's grid must be refused -- consuming
    it would mis-index every band level and return plausible wrong fields."""
    sol, src, rec, comp = _maxwell(tmp_path)
    bw = BoundaryBandParams(directory=str(tmp_path / 'store2'), base_filename='bb')
    sol.fwd(sparse_injections=[src], boundary_extractions=[bw])

    # a "different run": same store, but the consuming engine now has nt twice as long
    dt = 0.4 * DX / ((1 / np.sqrt(EPS0 * MU0)) * np.sqrt(3.0))
    shape, sp = (N,) * 3, (DX,) * 3
    g = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=2 * NT, dt=dt)
    m = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    sol2 = MX.MaxwellDevito(grid=g, materials=m, pde_type='cpml_type2', space_order=4,
                            pml=MX.PMLParams(width=4, faces=('x-', 'x+')), dtype='float64')
    wav = np.zeros((2 * NT, 1)); wav[2, 0] = 1.0
    Acq = MX.AcquisitionPhysicalSpace
    src2 = Acq(locations=[[10 * DX, 10 * DX, 10 * DX]], waveforms={'Ey': wav},
               dt=g.dt, nt=2 * NT)
    bw2 = BoundaryBandParams(directory=str(tmp_path / 'store2'), base_filename='bb')
    with pytest.raises(ValueError, match="does not match this run"):
        sol2.boundary_wavefield_reconstruction(sparse_injections=[src2],
                                               boundary_injections=[bw2])


# --- the seed must not contain a single PML cell (2026-08-18) ---------------------------------
#
# The seed used to be a full PADDED volume. The reverse march never reads outside the band shell
# -- MEASURED on all four engines: filling that rim with noise at full field amplitude leaves the
# reconstruction bit-identical on acoustic, elastic and telegrapher, and inside the GPU jitter
# floor on Maxwell -- so `BandSeed.capture` now slices the interior straight out of the solver
# state and the padded stack is never built.
#
# The expected shapes are LITERALS on purpose. They are fixed by N, the PML width and the
# engine's (seed_levels, n_comp) before anything runs, so a future change that reintroduces the
# padded seed -- or trims the wrong axes -- fails here with the two shapes side by side, instead
# of silently shipping a store that is 1.5x to 2x bigger than it needs to be.
#
# NOTE the z axis. These cases put PML on ('x-', 'x+') ONLY, so the library pads x (21 -> 29) and
# leaves z at 21 -- yet the stored seed is 13 deep in z, not 21. That is not the trim overreaching:
# `boundary_band_mask` defines the model zone as `[pad, n-pad)` on EVERY axis whatever faces carry
# a PML, so the shell sits 4 cells from the z edge too and z < 4 was never reconstructed by this
# route. The trim only makes an existing convention visible in the file.

SEED_SHAPES = {                      # (seed_levels?, n_comp, *model zone) -- see the note above
    'maxwell':     (6, 21, 13, 13),          # 6 E/H components, seed_levels 1 -> no level axis
    'elastic':     (9, 21, 13),              # 9 velocity-stress fields, collapsed y
    'acoustic':    (2, 1, 21, 13),           # seed_levels 2 -> leading level axis
    'telegrapher': (2, 1, 21, 13),
}


# O66: only these parameter cases advance a three-dimensional wavefield (refused by the guard in O66 run 3); the rest stay local.
@pytest.mark.parametrize("engine", conformance_params(
    [pytest.param(e, marks=_cluster_only) if e in {'maxwell'} else e for e in sorted(ENGINES)], ENGINE_OF))
def test_the_seed_stores_the_model_zone_and_no_pml(engine, tmp_path):
    from GeoHawk.simulations.common.forward_utils import boundary_band_mask
    sol, src, _rec, _comp = ENGINES[engine](str(tmp_path))
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename='sd', fd_order=4,
                            dtype='float64')
    sol.fwd(sparse_injections=[src], boundary_extractions=[bw])

    stored = np.load(bw.seed_path(), mmap_mode='r').shape
    assert stored == SEED_SHAPES[engine], (
        f"{engine} seed shape {stored} != the expected model zone {SEED_SHAPES[engine]}; a shape "
        f"carrying the PML rim means the seed went back to storing the padded volume")
    assert bw.seed_trim == bw.pml_width, "the cut must be recorded, or the reverse cannot undo it"

    # and the spatial part must equal the band route's OWN model zone, so this gate cannot drift
    # away from the geometry the shell is built on
    padded = tuple(int(s) for s in bw.shape if int(s) > 1)
    zone = tuple(s - 2 * bw.pml_width if s > 2 * bw.pml_width else s for s in padded)
    lead = 2 if bw.seed_levels > 1 else 1
    assert tuple(s for s in stored[lead:] if s > 1) == zone
    mask = boundary_band_mask(padded, bw.pml_width, bw.band_width)
    assert mask.any() and not mask[tuple(slice(0, bw.pml_width) for _ in padded)].any(), \
        "the shell must live inside the model zone the seed now stores"
