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

"""Gates for the on-the-fly DFT channel (frequency_wavefield_extractions, 2026-08-10).

The load-bearing gate is test_matches_an_offline_transform: the arbiter is a numpy DFT
of the SAME run's stored time history, which knows nothing about the accumulator under
test. It is what forces the transform convention -- the dt weight and, above all, the
time+1 registration of u.forward -- to be right. Get that offset wrong and amplitudes
still look perfectly healthy while every phase is wrong, which is precisely what a
frequency-domain method consumes.

Two facts about this channel are gated NEXT DOOR, in test_jacobian_dft_acoustic.py, because
they need a physical reference this file deliberately does not use:

  * the SOURCE registration -- that devito's inject into u.forward carries the
    FIELD's time index, so wavelet sample L lands in level L and there is no
    registration phase at all (N_REG_SAMPLES = 0). The gate here pins the channel
    against the same run's own time history, which cannot see that; the gate there
    pins the extracted Green's function against the ANALYTIC one, which can.
  * that reciprocity holds to 1e-14 for points ON a grid node and only 1e-3 off it.

Kept there rather than duplicated here: both are consumed by
GeoHawk.simulations.acoustic.jacobian_frequency, and one home per fact is worth more than
proximity.
"""

import numpy as np
import pytest

from GeoHawk.testing.conformance import lazy_engine_module  # noqa: E402  (toolbox P1-e2: engines load inside their cases)
AC = lazy_engine_module('acoustic', 'forward')
TG = lazy_engine_module('telegrapher', 'forward')
EL = lazy_engine_module('elastic_iso', 'forward')
MX = lazy_engine_module('maxwell', 'forward')
AV = lazy_engine_module('acoustic_vd', 'forward')
from GeoHawk.containers import (WavefieldFrequencyParams as FP,
                                   WavefieldParams as WP)

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
N, DX, V = 25, 10.0, 2000.0
NT = 240
DT = 0.3 * DX / (V * np.sqrt(3))
T_REC = NT * DT
DF = 1.0 / T_REC                      # the record's DFT bin spacing
F0 = V / (14 * DX)                    # source centre frequency ~14.3 Hz == bin ~3
PMLW = 6

# The telegrapher runs the same shape/nt but its own scales, so its record has its own
# bin spacing -- every gate below asks the ENGINE for its grid rather than assuming one.
TG_DX = 0.05
TG_C = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
TG_DT = 0.4 * TG_DX / (TG_C * np.sqrt(3))
TG_F0 = TG_C / (16 * TG_DX)

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()

from GeoHawk.testing.conformance import conformance_params, requires_engines  # noqa: E402


def _acoustic_case(nt=NT, dtype="float64"):
    shape = (N, 1, N)
    g = AC.Grid(shape=shape, spacing=(DX,) * 3, nt=nt, dt=DT)
    m = AC.MaterialGrid(velocity=np.full(shape, V), spacing=(DX,) * 3)
    tt = np.arange(nt) * DT
    a = (np.pi * F0 * (tt - 1.2 / F0)) ** 2
    src = AC.AcquisitionPhysicalSpace(
        locations=[[(N // 2) * DX, 0.0, (N // 2) * DX]],
        waveforms={"p": ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)}, dt=DT, nt=nt)
    build = lambda: AC.AcousticDevito(
        grid=g, materials=m, pde_type="cpml", space_order=4, dtype=dtype,
        pml=AC.PMLParams(width=PMLW, faces=("x-", "x+", "z-", "z+")))
    return build, src, "p", DT, V


def _telegrapher_case(nt=NT, dtype="float64"):
    shape = (N, 1, N)
    g = TG.Grid(shape=shape, spacing=(TG_DX,) * 3, nt=nt, dt=TG_DT)
    m = TG.MaterialGrid(epsilon=np.full(shape, 3.2 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=(TG_DX,) * 3)
    tt = np.arange(nt) * TG_DT
    a = (np.pi * TG_F0 * (tt - 1.2 / TG_F0)) ** 2
    src = TG.AcquisitionPhysicalSpace(
        locations=[[(N // 2) * TG_DX, 0.0, (N // 2) * TG_DX]],
        waveforms={"E": ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)}, dt=TG_DT, nt=nt)
    build = lambda: TG.TelegrapherDevito(
        grid=g, materials=m, space_order=4, dtype=dtype,
        pml=TG.PMLParams(width=PMLW, faces=("x-", "x+", "z-", "z+")))
    return build, src, "E", TG_DT, TG_C


EL_DX, EL_VP, EL_VS, EL_RHO = 10.0, 3000.0, 1700.0, 2200.0
EL_N = 21                                    # 3-D: keep the gate cheap
EL_DT = 0.25 * EL_DX / (EL_VP * np.sqrt(3) * 1.2)
EL_F0 = EL_VP / (12 * EL_DX)


def _elastic_case(nt=NT, dtype="float64"):
    """9 staggered fields: each component's transform lands at ITS OWN position, exactly
    as that component's time-domain snapshots do -- which is what makes the offline
    arbiter (built from those same snapshots) a valid comparison here."""
    shape = (EL_N,) * 3
    g = EL.Grid(shape=shape, spacing=(EL_DX,) * 3, nt=nt, dt=EL_DT)
    m = EL.MaterialGrid(vp=np.full(shape, EL_VP), vs=np.full(shape, EL_VS),
                        rho=np.full(shape, EL_RHO), spacing=(EL_DX,) * 3, origin=(0.0,) * 3)
    tt = np.arange(nt) * EL_DT
    a = (np.pi * EL_F0 * (tt - 1.2 / EL_F0)) ** 2
    src = EL.AcquisitionPhysicalSpace(
        locations=[[(EL_N // 2) * EL_DX] * 3],
        waveforms={"p": ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)}, dt=EL_DT, nt=nt)
    build = lambda: EL.ElasticDevito(
        grid=g, materials=m, pde_type="cpml", space_order=4, dtype=dtype,
        pml=EL.PMLParams(width=5, faces=("x-", "x+", "y-", "y+", "z-", "z+")))
    return build, src, "vz", EL_DT, EL_VP


AV_DX, AV_C, AV_RHO = 10.0, 2000.0, 1000.0
AV_DT = 0.3 * AV_DX / (AV_C * 1.15 * (7.0 / 6.0))   # order-4 CFL factor, as the engine states it
AV_F0 = AV_C / (14 * AV_DX)


def _acoustic_vd_case(nt=NT, dtype="float64"):
    """Variable-density acoustic, first-order p-v: 'p' is NODE-registered like the scalar
    engine's, so the offline arbiter (built from its own 'p' snapshots) applies unchanged.
    A uniform density is chosen ON PURPOSE -- the transform gate tests the accumulator, not
    the physics; the density resolution of this engine is gated in
    test_acoustic_vd_reflection.py."""
    shape = (N, 1, N)
    g = AV.Grid(shape=shape, spacing=(AV_DX,) * 3, nt=nt, dt=AV_DT)
    m = AV.MaterialGrid(velocity=np.full(shape, AV_C), density=np.full(shape, AV_RHO),
                        spacing=(AV_DX,) * 3)
    tt = np.arange(nt) * AV_DT
    a = (np.pi * AV_F0 * (tt - 1.2 / AV_F0)) ** 2
    src = AV.AcquisitionPhysicalSpace(
        locations=[[(N // 2) * AV_DX, 0.0, (N // 2) * AV_DX]],
        waveforms={"p": ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)}, dt=AV_DT, nt=nt)
    build = lambda: AV.AcousticVDDevito(
        grid=g, materials=m, pde_type="cpml_type2", space_order=4, dtype=dtype,
        pml=AV.PMLParams(width=PMLW, faces=("x-", "x+", "z-", "z+")))
    return build, src, "p", AV_DT, AV_C


MX_DX = 0.02
MX_C = 1.0 / np.sqrt(4 * EPS0 * MU0)
MX_DT = 0.4 * MX_DX / (MX_C * np.sqrt(3))
MX_F0 = MX_C / (14 * MX_DX)
MX_N3 = 21                                   # 3-D Maxwell: keep the gate cheap


def _maxwell_tm_case(nt=NT, dtype="float64"):
    """2-D TM: 3 staggered fields (the out-of-plane E plus two in-plane H)."""
    shape = (N, 1, N)
    g = MX.Grid(shape=shape, spacing=(MX_DX,) * 3, nt=nt, dt=MX_DT)
    m = MX.MaterialGrid(epsilon=np.full(shape, 4 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=(MX_DX,) * 3)
    tt = np.arange(nt) * MX_DT
    a = (np.pi * MX_F0 * (tt - 1.2 / MX_F0)) ** 2
    src = MX.AcquisitionPhysicalSpace(
        locations=[[(N // 2) * MX_DX, 0.0, (N // 2) * MX_DX]],
        waveforms={"Ey": ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)}, dt=MX_DT, nt=nt)
    build = lambda: MX.MaxwellDevito(
        g, m, pde_type="tm", space_order=4, dtype=dtype,
        boundary_condition=[MX.PMLParams(width=PMLW, faces=("x-", "x+", "z-", "z+"))])
    return build, src, "Ey", MX_DT, MX_C


def _maxwell_3d_case(nt=NT, dtype="float64"):
    """3-D: 6 staggered fields (E and H each on their own half-nodes)."""
    shape = (MX_N3,) * 3
    g = MX.Grid(shape=shape, spacing=(MX_DX,) * 3, nt=nt, dt=MX_DT)
    m = MX.MaterialGrid(epsilon=np.full(shape, 4 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=(MX_DX,) * 3)
    tt = np.arange(nt) * MX_DT
    a = (np.pi * MX_F0 * (tt - 1.2 / MX_F0)) ** 2
    src = MX.AcquisitionPhysicalSpace(
        locations=[[(MX_N3 // 2) * MX_DX] * 3],
        waveforms={"Ez": ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)}, dt=MX_DT, nt=nt)
    build = lambda: MX.MaxwellDevito(
        g, m, pde_type="cpml", space_order=4, dtype=dtype,
        boundary_condition=[MX.PMLParams(width=5, faces=("x-", "x+", "y-", "y+",
                                                          "z-", "z+"))])
    return build, src, "Ez", MX_DT, MX_C


def _maxwell_3d_far_case(nt=NT, dtype="float64"):
    """A ROOMIER 3-D Maxwell box, used only by the phase gate.

    That gate asserts the FAR-FIELD law arg U = -kr, and a dipole only obeys it beyond
    r ~ lambda/2pi; inside that radius the 1/r^2 and 1/r^3 terms dominate and carry a
    different phase. On the 21^3 box the whole measurable line sits in the near field, so
    the assertion would be testing an inapplicable approximation rather than the transform.
    The transform-agreement gates do not care about any of this and keep the cheap box."""
    shape = (41,) * 3
    g = MX.Grid(shape=shape, spacing=(MX_DX,) * 3, nt=nt, dt=MX_DT)
    m = MX.MaterialGrid(epsilon=np.full(shape, 4 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=(MX_DX,) * 3)
    tt = np.arange(nt) * MX_DT
    a = (np.pi * MX_F0 * (tt - 1.2 / MX_F0)) ** 2
    src = MX.AcquisitionPhysicalSpace(
        locations=[[20 * MX_DX] * 3],
        waveforms={"Ez": ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)}, dt=MX_DT, nt=nt)
    build = lambda: MX.MaxwellDevito(
        g, m, pde_type="cpml", space_order=4, dtype=dtype,
        boundary_condition=[MX.PMLParams(width=5, faces=("x-", "x+", "y-", "y+",
                                                          "z-", "z+"))])
    return build, src, "Ez", MX_DT, MX_C


# Every engine that wires the shared accumulator gets the same gates for free.
ENGINES = {"acoustic": _acoustic_case, "telegrapher": _telegrapher_case,
           "elastic": _elastic_case, "acoustic_vd": _acoustic_vd_case,
           "maxwell_tm": _maxwell_tm_case,
           "maxwell_3d": _maxwell_3d_case}

#: Toolbox P1-e: the engine folder each case of ENGINES and PHASE_PROBE runs (engine registry names). A case whose
#: engine is not installed is skipped by name (GeoHawk.testing.conformance); the ids do not change.
ENGINE_OF = {"acoustic": "acoustic", "telegrapher": "telegrapher", "elastic": "elastic_iso",
             "acoustic_vd": "acoustic_vd", "maxwell_tm": "maxwell", "maxwell_3d": "maxwell"}

# The phase gate needs a configuration in which the far-field law it asserts actually
# holds: case, DFT bin, radial window in cells, grid size, PML width, spacing, and the
# minimum k*r the window must start at.
#
# That last number is per-engine ON PURPOSE. "Far field" is not one radius: a scalar
# Green's function (acoustic, telegrapher, and the elastic velocity from an explosion)
# approaches its -kr phase within a wavelength or so, while the electromagnetic DIPOLE
# carries 1/r^2 and 1/r^3 terms that dominate several times further out -- on a 21^3 box
# every measurable point sat at k*r ~ 1 and the fitted slope came out 20x wrong. The
# thresholds below are EMPIRICAL: they record where each field is measurably asymptotic
# at the 15 % tolerance this gate asserts. Their job is to catch a probe accidentally
# moved inward, not to derive anyone's asymptotics.
PHASE_PROBE = {
    "acoustic":    (_acoustic_case,       3, (3, 9),  N,    PMLW, DX,    1.0),
    "telegrapher": (_telegrapher_case,    3, (3, 9),  N,    PMLW, TG_DX, 1.0),
    "elastic":     (_elastic_case,        3, (3, 7),  EL_N, 5,    EL_DX, 1.0),
    "acoustic_vd": (_acoustic_vd_case,    3, (3, 9),  N,    PMLW, AV_DX, 1.0),
    "maxwell_tm":  (_maxwell_tm_case,     3, (3, 9),  N,    PMLW, MX_DX, 1.0),
    "maxwell_3d":  (_maxwell_3d_far_case, 6, (6, 14), 41,   5,    MX_DX, 3.0),
}


def _case(nt=NT, dtype="float64"):
    """Back-compatible acoustic shorthand for the gates that do not need parametrising."""
    build, src, _comp, _dt, _v = _acoustic_case(nt, dtype)
    return build, src


def _on_grid(k):
    """A frequency completing exactly k periods in the record: on the DFT grid, so no
    leakage and no warning. Keep k near bin F0/DF ~ 3 -- probing far outside the source
    band compares numerical noise to numerical noise, which is a gate that cannot fail."""
    return k * DF


def _offline_reference_for(case, tmp_path, freqs, offset=1):
    """A numpy DFT of the stored time history -- the arbiter, which knows nothing about
    the accumulator under test.

    The accumulator sums levels 1..nt, but a forward may only be asked for snapshot
    indexes 0..nt-1, so the history is taken from a run that marches ONE step further:
    its levels 0..nt are the same physical states (marching further cannot change an
    earlier level). ``offset`` is the level a stored frame is ASSUMED to be -- the
    mutation gate below flips it to prove this comparison really pins the registration.
    """
    build, src, comp, dt, _v = case(nt=NT + 1)
    build().fwd(sparse_injections=[src],
                wavefield_extractions=[WP(components=[comp],
                                          time_snapshot_indexes=np.arange(1, NT + 1),
                                          spatial_step_interval=(1, 1, 1),
                                          storage="disk_stream", directory=str(tmp_path),
                                          base_filename="hist",
                                          # fp64: the snapshot container defaults to float32,
                                          # which would put a ~1e-7 floor under the arbiter and
                                          # silently cap how strict this gate can be.
                                          dtype=np.float64)])
    hist = np.load(tmp_path / f"hist_{comp}.npy")                 # frames of levels 1..nt
    levels = np.arange(1, NT + 1) + (offset - 1)
    return np.stack([np.tensordot(np.exp(-2j * np.pi * f * levels * dt), hist, axes=(0, 0)) * dt
                     for f in freqs])


# O66: only these parameter cases advance a three-dimensional wavefield (refused by the guard in O66 run 3); the rest stay local.
@pytest.mark.parametrize("engine", conformance_params([pytest.param(e, marks=_cluster_only) if e in {'maxwell_3d', 'elastic'} else e
                                                       for e in sorted(ENGINES)], ENGINE_OF))
def test_matches_an_offline_transform(engine, tmp_path):
    """THE gate: the on-the-fly accumulator versus an independent numpy transform of the
    same physics, at frequencies where the source actually has energy."""
    case = ENGINES[engine]
    build, src, comp, dt, _v = case()
    df = 1.0 / (NT * dt)
    freqs = [2 * df, 3 * df, 5 * df]
    ref = _offline_reference_for(case, tmp_path, freqs)

    got = build().fwd(sparse_injections=[src],
                      frequency_wavefield_extractions=[FP(components=[comp], frequencies=freqs)]
                      ).frequency_wavefield_extractions[0][comp]

    assert got.shape == ref.shape and np.iscomplexobj(got)
    scale = np.abs(ref).max()
    assert scale > 0, "the reference is empty -- the gate would pass on noise"
    err = np.abs(got - ref).max() / scale
    assert err < 1e-11, f"on-the-fly DFT differs from the offline transform: {err:.2e}"


# O66: only these parameter cases advance a three-dimensional wavefield (refused by the guard in O66 run 3); the rest stay local.
@pytest.mark.parametrize("engine", conformance_params([pytest.param(e, marks=_cluster_only) if e in {'maxwell_3d', 'elastic'} else e
                                                       for e in sorted(ENGINES)], ENGINE_OF))
def test_the_gate_detects_a_one_sample_registration_error(engine, tmp_path):
    """Mutation gate. Rebuild the reference assuming the frames sit one level earlier --
    the exact mistake u.forward invites -- and require the comparison to REJECT it. A
    gate that cannot fail is not a gate; this proves the one above pins the phase, not
    just the amplitudes."""
    case = ENGINES[engine]
    build, src, comp, dt, _v = case()
    freqs = [3.0 / (NT * dt)]
    ref_wrong = _offline_reference_for(case, tmp_path, freqs, offset=0)

    got = build().fwd(sparse_injections=[src],
                      frequency_wavefield_extractions=[FP(components=[comp], frequencies=freqs)]
                      ).frequency_wavefield_extractions[0][comp]

    err = np.abs(got - ref_wrong).max() / np.abs(ref_wrong).max()
    assert err > 1e-3, (f"a one-sample registration error only changes the result by "
                        f"{err:.2e} -- the main gate cannot be trusted to catch it")


# O66: only these parameter cases advance a three-dimensional wavefield (refused by the guard in O66 run 3); the rest stay local.
@pytest.mark.parametrize("engine", conformance_params([pytest.param(e, marks=_cluster_only) if e in {'maxwell_3d', 'elastic'} else e
                                                       for e in sorted(PHASE_PROBE)], ENGINE_OF))
def test_amplitude_and_phase_are_physical(engine):
    """A monochromatic field in a homogeneous medium: the phase must advance with distance
    at the medium wavenumber. Independent of any stored history.

    Each engine is probed where that FAR-FIELD law applies -- the radial window must sit
    well beyond lambda/2pi, or the assertion tests an inapplicable approximation instead of
    the transform (which is exactly what a 21^3 Maxwell box did: every measurable point was
    inside the near field, where the 1/r^2 and 1/r^3 terms carry a different phase)."""
    case, bin_k, (lo, hi), n, pmlw, dx, kr_min = PHASE_PROBE[engine]
    build, src, comp, dt, v = case()
    f = bin_k / (NT * dt)
    res = build().fwd(sparse_injections=[src],
                      frequency_wavefield_extractions=[FP(components=[comp], frequencies=[f])])
    U = np.squeeze(res.frequency_wavefield_extractions[0][comp][0])
    c = n // 2 + pmlw                     # centre on the PADDED grid
    k = 2 * np.pi * f / v
    assert k * lo * dx >= kr_min, (
        f"{engine}: the probe starts at k*r = {k*lo*dx:.2f}, below the {kr_min} this "
        f"field needs to be asymptotic -- the -kr law does not hold there "
        f"(r = {lo*dx:.4f} m, lambda/2pi = {1.0/k:.4f} m)")
    idx = np.arange(lo, hi)
    line = (U[c + idx, c] if U.ndim == 2 else U[c + idx, c, c])
    phase = np.unwrap(np.angle(line))
    slope = np.polyfit(idx * dx, phase, 1)[0]   # d(phase)/dr = -k (exp(-i w t) convention)
    assert abs(slope + k) / k < 0.15, f"{engine}: phase slope {slope:.4f} vs -k = {-k:.4f}"


@requires_engines('acoustic')
def test_linear_in_the_field():
    """Doubling the source must double the transform -- it is a linear functional."""
    build, src = _case()
    f = _on_grid(3)
    one = build().fwd(sparse_injections=[src],
                      frequency_wavefield_extractions=[FP(components=["p"], frequencies=[f])]
                      ).frequency_wavefield_extractions[0]["p"]
    src2 = AC.AcquisitionPhysicalSpace(
        locations=src.locations, waveforms={"p": 2.0 * np.asarray(src.waveforms["p"])},
        dt=DT, nt=NT)
    two = build().fwd(sparse_injections=[src2],
                      frequency_wavefield_extractions=[FP(components=["p"], frequencies=[f])]
                      ).frequency_wavefield_extractions[0]["p"]
    np.testing.assert_allclose(two, 2.0 * one, rtol=1e-10,
                               atol=1e-10 * np.abs(one).max())


@requires_engines('acoustic')
def test_nyquist_is_refused_and_off_grid_warns():
    build, src = _case()
    with pytest.raises(ValueError, match="Nyquist"):
        build().fwd(sparse_injections=[src],
                    frequency_wavefield_extractions=[FP(components=["p"],
                                                        frequencies=[0.6 / DT])])
    with pytest.warns(UserWarning, match="does not land on this record's DFT grid"):
        build().fwd(sparse_injections=[src],
                    frequency_wavefield_extractions=[FP(components=["p"],
                                                        frequencies=[_on_grid(3) + 0.37 * DF])])


@requires_engines('acoustic')
def test_disk_storage_writes_and_returns_nothing(tmp_path):
    build, src = _case()
    f = _on_grid(3)
    res = build().fwd(sparse_injections=[src],
                      frequency_wavefield_extractions=[FP(components=["p"], frequencies=[f],
                                                          storage="disk",
                                                          directory=str(tmp_path),
                                                          base_filename="U")])
    assert res.frequency_wavefield_extractions is None
    arr = np.load(tmp_path / "U_p.npy")
    assert np.iscomplexobj(arr) and arr.shape[0] == 1 and np.abs(arr).max() > 0


@requires_engines('acoustic')
def test_unknown_component_is_refused():
    build, src = _case()
    with pytest.raises(ValueError, match="not a field of this engine"):
        build().fwd(sparse_injections=[src],
                    frequency_wavefield_extractions=[FP(components=["Ez"],
                                                        frequencies=[_on_grid(3)])])


@requires_engines('acoustic')
def test_forward_paths_agree(tmp_path):
    """The same forward, run two ways, must give the SAME numbers.

    A run with nothing to record takes run_and_stream's fast path (one op.apply for the
    whole axis); a run that records anything is marched in segments. Until 2026-08-10 the
    fast path left time_m to Devito, whose default first index for a 2nd-order-in-time
    field is 1 -- so it silently skipped step 0 and never injected the source's first
    sample, while the segmented path did. The two disagreed by ~2e-6 in fp64 depending
    only on whether a snapshot was requested, which also made this DFT channel's answer
    depend on unrelated arguments. Both paths now start at 0 and agree exactly.
    """
    build, src = _case()
    mk_rec = lambda: AC.AcquisitionPhysicalSpace(
        locations=[[(N // 2 + 6) * DX, 0.0, (N // 2) * DX]],
        waveforms={"p": np.zeros((NT, 1))}, dt=DT, nt=NT)

    fast = build().fwd(sparse_injections=[src], sparse_extractions=[mk_rec()])
    streamed = build().fwd(
        sparse_injections=[src], sparse_extractions=[mk_rec()],
        wavefield_extractions=[WP(components=["p"], time_snapshot_indexes=[NT - 1],
                                  spatial_step_interval=(1, 1, 1), storage="memory")])

    a = np.asarray(fast.sparse_extractions[0].waveforms["p"])
    b = np.asarray(streamed.sparse_extractions[0].waveforms["p"])
    assert np.abs(a).max() > 0
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("snap_at", ["early", "last"], ids=["snapshot_early", "snapshot_last"])
@requires_engines('acoustic')
def test_dft_is_unchanged_by_a_snapshot_request(snap_at, tmp_path):
    """U(x,f) must not depend on which OTHER channels ride along in the same run (audit
    2026-08-13, S1#2).

    Before the fix, `run_and_stream`'s tail -- the piece that finishes the march after the last
    requested snapshot -- ran only `if receivers is not None`. The DFT accumulators live in the
    SAME operator and accumulate per applied step, so combining `frequency_wavefield_extractions`
    with an early snapshot truncated the integral at the snapshot time and returned it anyway:
    measured rel diff 1.0 against the fq-alone run, with no error and no warning. Even a snapshot
    at nt-1 lost the final step (5.5e-2), because the streaming loop stops one step short of the
    fast path's endpoint.

    The fq-alone run takes the fast path (full march, verified against the offline transform by
    the gate above), so it is the arbiter here."""
    build, src, comp, dt, _v = _acoustic_case()
    df = 1.0 / (NT * dt)
    freqs = [3 * df]
    fq = lambda: FP(components=[comp], frequencies=freqs)

    alone = build().fwd(sparse_injections=[src],
                        frequency_wavefield_extractions=[fq()]
                        ).frequency_wavefield_extractions[0][comp]

    t_snap = 10 if snap_at == "early" else NT - 1
    W = AC.WavefieldParams(
        components=[comp], time_snapshot_indexes=[t_snap],
        spatial_step_interval=(1, 1, 1), storage='memory')
    combined = build().fwd(sparse_injections=[src],
                           wavefield_extractions=[W],
                           frequency_wavefield_extractions=[fq()])
    got = combined.frequency_wavefield_extractions[0][comp]

    scale = float(np.abs(alone).max())
    assert scale > 0
    err = float(np.abs(got - alone).max()) / scale
    print(f"\nDFT with {snap_at} snapshot vs alone: rel diff {err:.3e}")
    assert err < 1e-12, (
        f"requesting a snapshot at t={t_snap} changed U(x,f) by {err:.3e}. The march must run "
        f"the full time axis whenever DFT accumulators are in the operator, not stop at the "
        f"last snapshot -- a truncated Fourier integral returned without error is precisely "
        f"the silent-failure shape this suite exists to prevent.")


def test_fp32_run_keeps_fp64_phase():
    """The DFT phase and accumulators must be fp64 even when the simulation runs fp32 (audit
    2026-08-13, S1#3) -- asserted AT THE CODEGEN LEVEL, because that is where the defect lived.

    Before the fix the accumulators were sim_dtype and the phase constant was lowered into the
    generated C at fp32: `float r0 = cosf(1.57...e-1F*(time + 1));`. The phase grows linearly
    with time, so by nt=1e5 its fp32 representation is ~1.9e-3 rad off -- and this module's own
    docstring says a wrong phase is exactly what a frequency-domain method consumes. After the
    fix the C carries `double r = ...;` with `cos(r)`, and the accumulators are float64.

    WHY THIS IS A CODEGEN ASSERTION AND NOT AN END-TO-END NUMBER. Three end-to-end designs were
    measured and each has a floor far above the effect: (a) comparing against frames from a
    separate run bottoms out at 1.6e-6 -- adding equations changes devito's loop fusion and in
    fp32 the two compilations' trajectories drift; (b) frames from the SAME run bottom out at
    the accumulator's final term |u(t_nt)|*dt/|U| ~ 5.5e-7, because snapshot indexes stop at
    nt-1 and the end-of-record reverberation decays too slowly to starve it (measured 5.538e-7
    against a bound of 5.553e-7 in fp64 -- the residual IS the missing term); (c) lengthening
    the record does not shrink it. The fp32-phase error at gate-sized records is the same 5.6e-7
    order as every floor, so a numeric gate would be a coin toss. The generated source is the
    unambiguous witness."""
    from devito import Grid as DevitoGrid, TimeFunction, Operator
    from GeoHawk.simulations.devito_utils import build_dft_accumulators

    class _G:
        dt = 1.0e-3
        nt = 100

    g = DevitoGrid(shape=(8, 8), dtype=np.float32)
    u = TimeFunction(name='p', grid=g, time_order=2, space_order=2)
    eqs, handles = build_dft_accumulators(FP(components=['p'], frequencies=[25.0]),
                                          {'p': u}, g, _G, np.float32)
    (_f, U_re, U_im), = handles['p']
    assert np.asarray(U_re.data).dtype == np.float64, "real accumulator is not float64"
    assert np.asarray(U_im.data).dtype == np.float64, "imag accumulator is not float64"

    code = str(Operator(eqs).ccode)
    assert 'cosf(' not in code and 'sinf(' not in code, (
        "the generated C evaluates the DFT phase in single precision (cosf/sinf) -- the phase "
        "error grows linearly with record length and corrupts exactly what a frequency-domain "
        "method uses")
    assert 'cos(' in code and 'sin(' in code, "no trig in the generated C -- probe is broken"


@requires_engines('acoustic')
def test_fp32_dft_matches_its_own_frames_to_the_floor(tmp_path):
    """The end-to-end companion: an fp32 run's U(x,f) against the fp64 transform of the SAME
    run's streamed frames. The two sides share every fp32 sample, so the residual is the
    accumulator's final term (snapshot indexes stop at nt-1) -- asserted against that bound,
    computed in-run rather than guessed. This catches gross breakage (wrong level, wrong sign,
    dropped dt) that a codegen string cannot, at the precision the construction supports."""
    nt = 5 * NT
    build, src, comp, dt, _v = _acoustic_case(nt=nt, dtype="float32")
    df = 1.0 / (nt * dt)
    freqs = [10 * df]
    res = build().fwd(
        sparse_injections=[src],
        wavefield_extractions=[WP(components=[comp],
                                  time_snapshot_indexes=np.arange(1, nt),
                                  spatial_step_interval=(1, 1, 1),
                                  storage="disk_stream", directory=str(tmp_path),
                                  base_filename="hist32", dtype=np.float32)],
        frequency_wavefield_extractions=[FP(components=[comp], frequencies=freqs)])
    got = res.frequency_wavefield_extractions[0][comp]
    hist = np.load(tmp_path / f"hist32_{comp}.npy").astype(np.float64)
    levels = np.arange(1, nt)
    ref = np.stack([np.tensordot(np.exp(-2j * np.pi * f * levels * dt), hist, axes=(0, 0)) * dt
                    for f in freqs])
    scale = float(np.abs(ref).max())
    assert scale > 0
    bound = float(np.abs(hist[-1]).max()) * dt / scale      # the term the reference cannot see
    err = float(np.abs(got - ref).max()) / scale
    print(f"\nfp32 one-run DFT vs own frames: rel {err:.3e} (missing-term bound {bound:.3e})")
    assert err < 1.5 * bound + 1e-8, (
        f"U(x,f) differs from the transform of its own samples by {err:.3e}, above the "
        f"missing-final-term bound {bound:.3e} -- a registration or scaling error, not "
        f"precision")

