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

"""Post-stack RTM wavefield outputs for acoustic / elastic / telegrapher (2026-07-15) -- the same
snapshots/slices/storage feature the Maxwell engine got (test_maxwell_poststack_wavefields.py),
brought to parity. The load-bearing gate is IMAGE == SNAPSHOT @ nt per engine; plus early-stop and
memory==disk. Elastic's default image 'p' is DERIVED (-(txx+tyy+tzz)/3), so its bit-identity gates
use a real field ('txx') and it additionally checks that 'p' in snapshots is rejected.

fp64 on the GPU backend is bit-deterministic here (single injection point -> no atomic contention).
"""
import os
import numpy as np
import pytest

# Devito precondition and EM constants (audit A-1, 2026-10-25). This line used to import MD, EPS0, MU0 and ricker from
# GeoHawk.testing.tinycase. MD (the Maxwell engine module) was never used here; EPS0 (vacuum permittivity, F/m),
# MU0 (vacuum permeability, H/m) and ricker (the Ricker source wavelet) are defined in the engine-free
# GeoHawk.testing.em_tinycase (geohawk-core), which tinycase only re-exports, so they are the same objects.
# tinycase.py belongs to geohawk-maxwell, so the old import also made this test need the Maxwell engine.
# Without devito the old import failed at collection (ModuleNotFoundError: devito); the plain import below fails
# the same way at the same line, so the outcome without devito is unchanged.
import devito  # noqa: F401  # devito precondition, formerly via GeoHawk.testing.tinycase (maxwell)
from GeoHawk.testing.em_tinycase import EPS0, MU0, ricker
from GeoHawk.testing.conformance import conformance_params, lazy_engine_module, requires_engines

# WHY THE ENGINES ARE NOT IMPORTED HERE (CORE-TESTS-M0, architect ruling CLAUDE_R0_PLACEMENT section 20).
# This file ships with geohawk-core, the part every GeoHawk installation has, because it checks one rule (the
# poststack image is the snapshot at step nt, whatever else is requested) on four engines: constant-density
# acoustic, variable-density acoustic, telegrapher and isotropic elastic; any of them may be absent from an
# installation. So no engine is imported when the file is read: AC, EL, TG and AV are "lazy" handles that import
# the engine module the first time a name of it is used, i.e. inside a test. Each case carries the conformance
# mark of the engine it runs; when that engine is not installed, that case alone is skipped with the reason
# "conformance: engine not installed: <engine>".
AC = lazy_engine_module('acoustic', 'forward')
EL = lazy_engine_module('elastic_iso', 'forward')
TG = lazy_engine_module('telegrapher', 'forward')
AV = lazy_engine_module('acoustic_vd', 'forward')

FACES6 = ("x-", "x+", "y-", "y+", "z-", "z+")

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker

_cluster_only = cluster_only_marker()


def _acoustic():
    N, NT, DX, V = 21, 80, 10.0, 2000.0
    DT = 0.3 * DX / (V * np.sqrt(3))
    g = AC.Grid(shape=(N,) * 3, spacing=(DX,) * 3, nt=NT, dt=DT)
    m = AC.MaterialGrid(velocity=np.full((N,) * 3, V), spacing=(DX,) * 3)
    solver = AC.AcousticDevito(grid=g, materials=m, pde_type="cpml", space_order=4,
                               pml=AC.PMLParams(width=6, faces=FACES6, R_0=1e-4, power=3.0),
                               dtype="float64")
    c = N // 2
    data = AC.AcquisitionPhysicalSpace(
        locations=[[c * DX, c * DX, 2 * DX]], waveforms={"p": ricker(NT, DT, cycles=20.0)}, dt=DT, nt=NT)
    return solver, data, NT, "p"


def _acoustic_vd():
    """The variable-density column. Its density is HETEROGENEOUS here, which the other two
    single-field entries cannot be: the point of these gates is the wavefield-request
    plumbing, and a second material field is one more thing that plumbing could drop."""
    N, NT, DX, V = 21, 80, 10.0, 2000.0
    DT = 0.3 * DX / (V * np.sqrt(3))
    rho = np.full((N,) * 3, 1800.0)
    rho[:, :, N // 2:] = 2400.0
    g = AV.Grid(shape=(N,) * 3, spacing=(DX,) * 3, nt=NT, dt=DT)
    m = AV.MaterialGrid(velocity=np.full((N,) * 3, V), density=rho, spacing=(DX,) * 3)
    solver = AV.AcousticVDDevito(grid=g, materials=m, pde_type="cpml", space_order=4,
                                 pml=AV.PMLParams(width=6, faces=FACES6, R_0=1e-4, power=3.0),
                                 dtype="float64")
    c = N // 2
    data = AV.AcquisitionPhysicalSpace(
        locations=[[c * DX, c * DX, 2 * DX]], waveforms={"p": ricker(NT, DT, cycles=20.0)},
        dt=DT, nt=NT)
    return solver, data, NT, "p"


def _telegrapher():
    N, NT, DX = 21, 80, 0.03
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    DT = 0.4 * DX / (c0 * np.sqrt(3))
    g = TG.Grid(shape=(N,) * 3, spacing=(DX,) * 3, nt=NT, dt=DT)
    m = TG.MaterialGrid(epsilon=np.full((N,) * 3, 3.2 * EPS0), mu=np.full((N,) * 3, MU0),
                        sigma=np.zeros((N,) * 3), spacing=(DX,) * 3)
    solver = TG.TelegrapherDevito(grid=g, materials=m, space_order=4,
                                  pml=TG.PMLParams(width=6, faces=FACES6, R_0=1e-4, power=3.0),
                                  dtype="float64")
    c = N // 2
    data = TG.AcquisitionPhysicalSpace(
        locations=[[c * DX, c * DX, 2 * DX]], waveforms={"E": ricker(NT, DT, cycles=20.0)}, dt=DT, nt=NT)
    return solver, data, NT, "E"


def _elastic():
    N, NT, DX, VP, VS, RHO = 21, 60, 10.0, 3000.0, 1732.0, 2200.0
    DT = 0.3 * DX / (VP * np.sqrt(3))
    g = EL.Grid(shape=(N,) * 3, spacing=(DX,) * 3, nt=NT, dt=DT)
    m = EL.MaterialGrid(vp=np.full((N,) * 3, VP), vs=np.full((N,) * 3, VS),
                        rho=np.full((N,) * 3, RHO), spacing=(DX,) * 3)
    solver = EL.ElasticDevito(grid=g, materials=m, pde_type="cpml", space_order=4,
                              pml=EL.PMLParams(width=6, faces=FACES6, R_0=1e-4, power=3.0),
                              dtype="float64")
    c = N // 2
    data = EL.AcquisitionPhysicalSpace(
        locations=[[c * DX, c * DX, 2 * DX]], waveforms={"p": ricker(NT, DT, cycles=16.0)}, dt=DT, nt=NT)
    return solver, data, NT


def _W(mod, comp, times, storage, directory=None):
    return mod.WavefieldParams(
        components=[comp], time_snapshot_indexes=times, spatial_step_interval=(1, 1, 1),
        storage=storage, directory=directory)


# --------------------------------------------------------------- acoustic + telegrapher (single field)
#: The engine each single-field fixture runs (the conformance mark of its case).
_SINGLE_FIELD_ENGINE = {_acoustic: 'acoustic', _acoustic_vd: 'acoustic_vd', _telegrapher: 'telegrapher'}


@pytest.mark.parametrize("build,mod", conformance_params([(_acoustic, AC), (_acoustic_vd, AV),
                                                         (_telegrapher, TG)], _SINGLE_FIELD_ENGINE, nargs=2),
                         ids=["acoustic", "acoustic_vd", "telegrapher"])
@_cluster_only
def test_single_field_image_equals_snapshot_at_nt(build, mod):
    solver, data, NT, comp = build()
    img = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W(mod, comp, [NT], "memory")]
                               ).wavefield_extractions[0][comp]
    both = solver.poststack_rtm(sparse_injections=[data],
                                wavefield_extractions=[_W(mod, comp, [NT - 6, NT], "memory")]
                                ).wavefield_extractions[0][comp]
    assert img.shape[0] == 1 and both.shape[0] == 2
    assert np.array_equal(img[0], both[1]), "the nt frame must not depend on the request set"


@pytest.mark.parametrize("build,mod", conformance_params([(_acoustic, AC), (_acoustic_vd, AV),
                                                         (_telegrapher, TG)], _SINGLE_FIELD_ENGINE, nargs=2),
                         ids=["acoustic", "acoustic_vd", "telegrapher"])
@_cluster_only
def test_single_field_early_stop_and_memory_disk(build, mod, tmp_path):
    solver, data, NT, comp = build()
    K = NT - 8
    early = solver.poststack_rtm(sparse_injections=[data],
                                 wavefield_extractions=[_W(mod, comp, [K], "memory")]
                                 ).wavefield_extractions[0][comp][0]
    full = solver.poststack_rtm(sparse_injections=[data],
                                wavefield_extractions=[_W(mod, comp, [K, NT], "memory")]
                                ).wavefield_extractions[0][comp][0]
    assert np.array_equal(early, full), "early-stop frame must match the full-run frame"
    d = str(tmp_path / "wf")
    mem = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W(mod, comp, [K, NT], "memory")]
                               ).wavefield_extractions[0][comp]
    solver.poststack_rtm(sparse_injections=[data],
                         wavefield_extractions=[_W(mod, comp, [K, NT], "disk_stream", directory=d)])
    disk = np.load(os.path.join(d, f"wavefield_{comp}.npy"))
    assert np.array_equal(mem, disk)


# --------------------------------------------------------------- elastic (derived 'p' + 9 real fields)
@requires_engines('elastic_iso')
@_cluster_only
def test_elastic_real_field_image_equals_snapshot_at_nt():
    solver, data, NT = _elastic()
    img = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W(EL, "txx", [NT], "memory")]
                               ).wavefield_extractions[0]["txx"]
    both = solver.poststack_rtm(sparse_injections=[data],
                                wavefield_extractions=[_W(EL, "txx", [NT - 6, NT], "memory")]
                                ).wavefield_extractions[0]["txx"]
    assert np.array_equal(img[0], both[1])


@requires_engines('elastic_iso')
@_cluster_only
def test_elastic_derived_pressure_image_and_rejects_p_snapshot():
    solver, data, NT = _elastic()
    # 'p' image is derived and must be finite/non-trivial (entry ['p'] at exactly [nt])
    p = solver.poststack_rtm(sparse_injections=[data],
                             wavefield_extractions=[_W(EL, "p", [NT], "memory")]
                             ).wavefield_extractions[0]["p"][0]
    assert np.all(np.isfinite(p)) and np.abs(p).max() > 0
    # 'p' exists only at step nt (derived, not a streamable real field)
    with pytest.raises(ValueError, match="step nt"):
        solver.poststack_rtm(sparse_injections=[data],
                             wavefield_extractions=[_W(EL, "p", [NT - 5], "memory")])


@requires_engines('elastic_iso')
@_cluster_only
def test_elastic_super_run_keeps_image_at_nt():
    solver, data, NT = _elastic()
    ref = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W(EL, "txx", [NT], "memory")]
                               ).wavefield_extractions[0]["txx"][0]
    r = solver.poststack_rtm(sparse_injections=[data],
                             wavefield_extractions=[_W(EL, "txx", [NT, NT + 15], "memory")]
                             ).wavefield_extractions[0]["txx"]
    assert np.array_equal(r[0], ref)
    assert r.shape[0] == 2 and np.all(np.isfinite(r[1]))


@requires_engines('acoustic')
def test_acoustic_poststack_refuses_a_gaussian_footprint(tmp_path):
    """Audit 2026-08-13, S2#12. An acquisition carrying gaussian_sigma was accepted by acoustic
    poststack_rtm and silently injected as grid Diracs: the facade wrote
    dFD['source_type']='gaussian' but the RTM executor hand-builds its PointSource and never
    reads that key. Maxwell routes the footprint explicitly; until acoustic's executor does,
    the contract is refusal -- a footprint the caller asked for and did not get is a silently
    different physics (the paper-ready footprint convention exists precisely because it changes
    the image)."""
    import numpy as np
    from GeoHawk.simulations.acoustic import forward as AC
    N_, NT_ = 21, 8
    dxa = 10.0
    v = 3000.0
    dt = 0.25 * dxa / (v * np.sqrt(3) * 1.2)
    shape, sp = (N_, 1, N_), (dxa,) * 3
    g = AC.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=NT_, dt=dt)
    m = AC.MaterialGrid(velocity=np.full(shape, v), spacing=sp, origin=(0.0,) * 3)
    sol = AC.AcousticDevito(grid=g, materials=m, space_order=4, dtype='float64',
                            pml=AC.PMLParams(width=4, faces=('x-', 'x+')))
    wav = np.zeros((NT_, 1)); wav[2, 0] = 1.0
    data = AC.AcquisitionPhysicalSpace(
        locations=[[10 * dxa, 0.0, 10 * dxa]], waveforms={'p': wav}, dt=g.dt, nt=NT_,
        gaussian_sigma=dxa / 2)
    W = AC.WavefieldParams(components=['p'], time_snapshot_indexes=[NT_],
                                           spatial_step_interval=(1, 1, 1), storage='memory')
    with pytest.raises(ValueError, match="gaussian_sigma"):
        sol.poststack_rtm(sparse_injections=[data], wavefield_extractions=[W])

