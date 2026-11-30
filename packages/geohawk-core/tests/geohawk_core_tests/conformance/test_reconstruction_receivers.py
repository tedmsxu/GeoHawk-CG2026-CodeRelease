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

"""Every reconstruction verb, on every engine, must accept `sparse_extractions`.

WHY. Surveyed 2026-08-14: maxwell carries the channel on all three reconstruction verbs
(boundary / checkpoint / hybrid); acoustic, elastic and telegrapher carry it on NONE of the
nine. That is the same drift the workspace-contract levelling fixed in the forward direction --
one engine is the reference and the others quietly do less -- and it has a concrete cost under
MPI, where the frame channel (`wavefield_extractions`) is restricted to `storage='memory'` and
therefore cannot be the observable. An engine whose reconstruction can return nothing but
frames is an engine whose reconstruction cannot be checked at all in a distributed run.

WHAT THIS ASSERTS, and why it is not just a signature check. Accepting a keyword and returning
zeros would pass any "does it take the argument" test. So the gate requires the traces the
reconstruction returns to EQUAL, to round-off, the traces a plain forward records at the same
receivers -- which is the defining property of a reconstruction verb (it reproduces the forward
state) and is exactly what makes the channel worth having.

WHAT IS DELIBERATELY NOT HERE. This file runs single-rank. The MPI behaviour of these channels
lives in `test_mpi_receiver_gather.py` (which covers the maxwell checkpoint replay end to end)
and is bounded by two known blockers recorded in the audit: the boundary-band machinery is not
rank-aware at all (#29), so the boundary and hybrid routes cannot run under MPI regardless of
this channel.
"""
import numpy as np
import pytest

from GeoHawk.containers import (
    BoundaryBandParams, CheckpointParams)
from GeoHawk.testing.conformance import conformance_params, lazy_engine_module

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
NT, W = 96, 6
# Receivers sit INSIDE the band shell: a boundary reconstruction is only exact in the model
# zone, and a receiver parked on or outside the shell measures the store, not the method.
REC_I = [18, 24, 30]

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker

_cluster_only = cluster_only_marker()


def _wavelet(nt, peak=10.0, width=3.0):
    return np.exp(-((np.arange(nt) - peak) / width) ** 2).reshape(-1, 1).astype(np.float64)


def _maxwell():
    N, DX = 45, 0.05
    C = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    DT = 0.4 * DX / (C * np.sqrt(3))
    shape, sp = (N,) * 3, (DX,) * 3
    c = (N // 2) * DX
    g = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=DT)
    m = MX.MaterialGrid(epsilon=np.full(shape, 3.2 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    Acq = MX.AcquisitionPhysicalSpace
    src = Acq(locations=[[c, c, c]], waveforms={'Ey': _wavelet(NT)}, dt=DT, nt=NT)
    rec = Acq(locations=[[i * DX, c, c] for i in REC_I],
              waveforms={'Ey': np.zeros((NT, len(REC_I)))}, dt=DT, nt=NT)
    pml = MX.PMLParams(width=W, faces=('x-', 'x+', 'y-', 'y+', 'z-', 'z+'), R_0=1e-6, power=3.0)
    return (lambda: MX.MaxwellDevito(grid=g, materials=m, pde_type='cpml_type2', space_order=4,
                                     dtype='float64', pml=pml)), src, rec, 'Ey'


def _acoustic():
    N, DX, V = 61, 10.0, 2000.0
    DT = 0.3 * DX / (V * np.sqrt(3))
    shape, sp = (N, 1, N), (DX,) * 3
    c = (N // 2) * DX
    g = AC.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=DT)
    m = AC.MaterialGrid(velocity=np.full(shape, V), spacing=sp, origin=(0.0,) * 3)
    Acq = AC.AcquisitionPhysicalSpace
    src = Acq(locations=[[c, 0.0, c]], waveforms={'p': _wavelet(NT)}, dt=DT, nt=NT)
    rec = Acq(locations=[[i * DX, 0.0, c] for i in REC_I],
              waveforms={'p': np.zeros((NT, len(REC_I)))}, dt=DT, nt=NT)
    pml = AC.PMLParams(width=W, faces=('x-', 'x+', 'z-', 'z+'), R_0=1e-6, power=2.0)
    return (lambda: AC.AcousticDevito(grid=g, materials=m, space_order=4, dtype='float64',
                                      pml=pml)), src, rec, 'p'


def _elastic():
    N, DX = 61, 10.0
    DT = 0.25 * DX / (3000.0 * np.sqrt(3) * 1.2)
    shape, sp = (N, 1, N), (DX,) * 3
    o, c = np.ones(shape), (N // 2) * DX
    g = EL.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=DT)
    m = EL.MaterialGrid(vp=o * 3000.0, vs=o * 1700.0, rho=o * 2200.0, spacing=sp,
                        origin=(0.0,) * 3)
    Acq = EL.AcquisitionPhysicalSpace
    src = Acq(locations=[[c, 0.0, c]], waveforms={'p': _wavelet(NT)}, dt=DT, nt=NT)
    # vx, NOT vz. An explosive ('p') source in a homogeneous medium radiates purely radially,
    # and every receiver here sits on the line z = c THROUGH the source, where the radial
    # direction is exactly x. So vz is identically zero there -- not small, zero -- and the
    # gate died on its own `assert peak > 0` ("the forward recorded nothing") for all three
    # elastic verbs, hiding whatever the engine actually does with the channel. vx is the
    # radial component on that line and is therefore maximal.
    rec = Acq(locations=[[i * DX, 0.0, c] for i in REC_I],
              waveforms={'vx': np.zeros((NT, len(REC_I)))}, dt=DT, nt=NT)
    pml = EL.PMLParams(width=W, faces=('x-', 'x+', 'z-', 'z+'), R_0=1e-6, power=3.0)
    return (lambda: EL.ElasticDevito(grid=g, materials=m, space_order=4, dtype='float64',
                                     pml=pml)), src, rec, 'vx'


def _telegrapher():
    N, DX = 61, 0.05
    C = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    DT = 0.4 * DX / (C * np.sqrt(3))
    shape, sp = (N, 1, N), (DX,) * 3
    c = (N // 2) * DX
    g = TG.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT, dt=DT)
    m = TG.MaterialGrid(epsilon=np.full(shape, 3.2 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    Acq = TG.AcquisitionPhysicalSpace
    src = Acq(locations=[[c, 0.0, c]], waveforms={'E': _wavelet(NT)}, dt=DT, nt=NT)
    rec = Acq(locations=[[i * DX, 0.0, c] for i in REC_I],
              waveforms={'E': np.zeros((NT, len(REC_I)))}, dt=DT, nt=NT)
    pml = TG.PMLParams(width=W, faces=('x-', 'x+', 'z-', 'z+'), R_0=1e-6, power=3.0)
    return (lambda: TG.TelegrapherDevito(grid=g, materials=m, space_order=4, dtype='float64',
                                         pml=pml)), src, rec, 'E'


ENGINES = {'maxwell': _maxwell, 'acoustic': _acoustic,
           'elastic': _elastic, 'telegrapher': _telegrapher}
VERBS = ['boundary', 'checkpoint', 'hybrid']
#: The registry name of the engine each case runs (the case ids keep the short names above).
ENGINE_OF = {'maxwell': 'maxwell', 'acoustic': 'acoustic', 'elastic': 'elastic_iso', 'telegrapher': 'telegrapher'}


def _forward_traces(solver, src, rec, comp):
    out = solver().fwd(sparse_injections=[src], sparse_extractions=[rec])
    return np.asarray(out.sparse_extractions[0].waveforms[comp], dtype=np.float64)


def _reconstruct(verb, solver, src, rec, tmp, tag):
    """Run one reconstruction verb with receivers, returning its traces.

    EVERY store must be CAPTURED BY A FORWARD before it can be replayed. A freshly
    constructed `CheckpointParams` carries no store, and the engines say so:

        ValueError: this CheckpointParams carries no captured store -- run
                    fwd(checkpoint_extractions=[cp]) first (and, for backend='ram',
                    consume it in the same process)

    Without the capture the checkpoint and hybrid rows of this gate fail on that ValueError
    instead of on the property under test, which makes the gate read as "the engine lacks the
    channel" when the fixture simply never filled the store. The band store was already
    captured correctly below; the checkpoint store was not.

    Two forwards, not one: `boundary_extractions` is a chunked driver that bypasses the
    ordinary march and is refused in combination with several other channels, so the hybrid
    route captures its two stores in two runs. That is sound because a band save leaves the
    forward PDE update byte-for-byte unchanged -- the two stores describe the same march.
    """
    kw = dict(sparse_injections=[src], sparse_extractions=[rec])
    if verb in ('boundary', 'hybrid'):
        bw = BoundaryBandParams(directory=str(tmp), base_filename=f'{tag}_bw', fd_order=4,
                                dtype='float64')
        solver().fwd(sparse_injections=[src], boundary_extractions=[bw])
        kw['boundary_injections'] = [bw]
    if verb in ('checkpoint', 'hybrid'):
        cp = CheckpointParams(n_checkpoints=4, backend='ram')
        solver().fwd(sparse_injections=[src], checkpoint_extractions=[cp])
        kw['checkpoint_injections'] = [cp]
    fn = getattr(solver(), f'{verb}_wavefield_reconstruction')
    return fn(**kw)


_BAND_GAP = (
    "IN REGISTER, not forgotten: `sparse_extractions` was levelled onto the CHECKPOINT route of "
    "all four engines on 2026-08-15; the band and hybrid routes still carry it on maxwell only. "
    "Scoped out deliberately -- the boundary-band machinery is not rank-aware at all (audit #29), "
    "so wiring a receiver channel onto it would produce a channel that cannot be exercised where "
    "it matters. STRICT: the day those routes gain the channel, this turns green and the suite "
    "says so instead of quietly gaining a pass.")


def _mark(engine, verb):
    if engine == 'maxwell':
        # O66: the Maxwell cases advance a three-dimensional wavefield (all three verbs refused by the guard in O66 run 3),
        # so they are marched on the cluster; the other engines' cases stay local.
        return pytest.param(engine, verb, marks=_cluster_only)
    if verb in ('boundary', 'hybrid') and engine != 'maxwell':
        # raises= is REQUIRED on a strict xfail (O37, 2026-09-04): without it pytest reports ANY exception --
        # a probe's own IndexError/TypeError included -- as the expected defect, so the gate would read green
        # while measuring nothing. Only the registered failure type may satisfy this marker.
        return pytest.param(engine, verb, marks=pytest.mark.xfail(strict=True, raises=TypeError, reason=_BAND_GAP))
    return pytest.param(engine, verb)


@pytest.mark.parametrize("engine,verb",
                         conformance_params([_mark(e, v) for e in sorted(ENGINES) for v in VERBS], ENGINE_OF, nargs=2,
                                           module='wavefield_reconstruction'))
def test_reconstruction_verb_accepts_receivers_and_reproduces_them(engine, verb, tmp_path):
    """The verb must take `sparse_extractions` AND return the forward's traces through it.

    A signature-only check would pass on a verb that accepts the keyword and hands back zeros,
    which is precisely the failure mode the architecture doc calls out for extraction channels.
    Round-off, not bitwise: the reconstruction marches its own operator (a different kernel from
    the plain forward for the band and hybrid routes), so exactness is a property of the STATE,
    not of the emitted code."""
    solver, src, rec, comp = ENGINES[engine]()
    truth = _forward_traces(solver, src, rec, comp)
    peak = float(np.abs(truth).max())
    assert peak > 0, "the forward recorded nothing -- the fixture is dead"

    res = _reconstruct(verb, solver, src, rec, tmp_path, f'{engine}_{verb}')
    assert getattr(res, 'sparse_extractions', None), (
        f"{engine}.{verb}_wavefield_reconstruction accepted sparse_extractions but returned "
        f"nothing on res.sparse_extractions -- a channel that is taken and dropped is worse "
        f"than one that is refused")
    got = np.asarray(res.sparse_extractions[0].waveforms[comp], dtype=np.float64)
    assert got.shape == truth.shape, f"{got.shape} != {truth.shape}"
    rel = float(np.max(np.abs(got - truth))) / peak
    print(f"\n{engine:12s} {verb:11s} traces vs forward: {rel:.3e}")
    assert rel < 1e-9, (
        f"{engine}.{verb} reconstruction traces differ from the forward's by {rel:.3e} "
        f"relative; a reconstruction verb reproduces the forward state, so its receivers must "
        f"see what the forward's receivers saw")
