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

"""Analytic benchmarks: amplitude, polarity and interface placement.

Symmetry tests cannot see a wrong amplitude convention or a sign flip -- for that the solvers are
held against closed-form solutions:

  * the telegrapher against its exact 3D Green's function (validates the dt^2/(mu*eps) scaling,
    the 1/(dx*dy*dz) volumetric injection and the sign=+1 source convention at once);
  * the Fresnel class against textbook identities (pure analytics, milliseconds);
  * lossy against type0 on an actual material interface -- the regression for the half-cell
    material displacement fixed on 2026-07-13 (it was 26% at 45 degrees before the fix).
"""
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD, EPS0, MU0, C0, ricker, tiny  # noqa: F401  (register the fixture only for these Maxwell tests)

MB = pytest.importorskip("GeoHawk.simulations.maxwell.benchmark")

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


# The telegrapher vs analytic Green function check moved to test_telegrapher.py with the engine
# (2026-07-15).


# ------------------------------------------------------------------ Fresnel identities (no FDTD)
def test_fresnel_identities():
    F = MB.FresnelPlanarInterface
    f = F(eps1=3.2 * EPS0, mu1=MU0, eps2=9.0 * EPS0, mu2=MU0)
    e1, e2 = f.impedance(1), f.impedance(2)
    assert np.isclose(f.reflection(0.0), (e2 - e1) / (e2 + e1))
    assert f.reflection(0.0).real < 0            # low->high eps flips the wavelet
    same = F(eps1=3.2 * EPS0, mu1=MU0, eps2=3.2 * EPS0, mu2=MU0)
    assert np.isclose(same.reflection(0.0), 0.0)
    assert np.isclose(same.transmission(0.0), 1.0)
    lossy = F(eps1=3.2 * EPS0, mu1=MU0, eps2=9.0 * EPS0, mu2=MU0, sigma2=1e-2)
    R = lossy.reflection(0.0, omega=2 * np.pi * 100e6)
    assert abs(R.imag) > 0 and abs(R) < 1
    assert np.isclose(f.reflection(0, "TE"), f.reflection(0, "TM"))
    assert abs(f.reflection(f.brewster_angle(), "TM")) < 1e-12
    hi2lo = F(eps1=9.0 * EPS0, mu1=MU0, eps2=3.2 * EPS0, mu2=MU0)
    assert np.isclose(abs(hi2lo.reflection(hi2lo.critical_angle() + 0.1)), 1.0)


# ------------------------------------------------------------------ interface registration
@_cluster_only
def test_lossy_matches_type0_on_an_interface(tiny, tmp_path):
    """Regression for the half-cell material displacement in the lossy solver (fixed 2026-07-13).

    An Ez source over a z-normal interface, receivers at a horizontal offset (the normal-component
    configuration that exposed the bug). The reflection is isolated as (interface run) minus
    (homogeneous run), which cancels the direct wave and every domain-edge echo exactly, so both
    solvers run with NO absorbing boundary. Before the fix the two reflected traces differed by
    ~14-49%; the fixed coefficient arrays are identical up to fp round-off.
    """
    N, dx, nt = 40, 0.05, 340
    src = (8, N // 2, 8)
    rec = [(28, N // 2, 8)]
    k_int = 24                                # interface node

    def reflection(pde):
        hom, _ = tiny.run(pde, (N, N, N), src, rec, comp="Ez", dx=dx, nt=nt, pml_width=0)
        het, _ = tiny.run(pde, (N, N, N), src, rec, comp="Ez", dx=dx, nt=nt, pml_width=0,
                          interface_k=k_int, eps_r2=9.0)
        return (het - hom)[:, 0]

    r_lossy = reflection("maxwell_equations_lossy")
    r_type0 = reflection("maxwell_equations_CPML_type0")
    rel = np.linalg.norm(r_lossy - r_type0) / np.linalg.norm(r_type0)
    assert np.abs(r_type0).max() > 1e-8 * np.abs(r_type0).sum()   # the reflection actually arrived
    assert rel < 1e-3, f"lossy diverges from type0 on an interface: rel {rel:.2%}"


# ------------------------------------------------------------------ conductive interface
@_cluster_only
def test_conductive_interface_spectral_ratio(tiny, tmp_path):
    """A sigma (conductivity) contrast makes R COMPLEX AND FREQUENCY-DEPENDENT; this pins the
    solver's sigma-interface physics against the exact Fresnel R(omega) with NO ray-theory
    floor: the spectral ratio FFT(refl_conductive)/FFT(refl_lossless) of two runs over the SAME
    geometry cancels source spectrum, spreading, radiation pattern and propagation identically,
    leaving R_C(omega)/R_L alone. Miniature of test_devito_Maxwell_conductive_interface_QC
    (which measured 1.6%% at this dx and converges to 0.5%%). THIS miniature's healthy
    baseline is 6.2%%: its short image path (3.5 m) puts the low band edge in the NEAR FIELD,
    whose 1/r^2, 1/r^3 content does not reflect with the plane-wave R -- a floor of the tiny
    geometry, not of the solver. The budget of 10%% still catches what this guards against:
    a wrong sigma registration reshapes the reflected wavelet at the 30%%+ level (the lossy
    half-cell bug measured 14-49%% in the time domain)."""
    ER1, ER2, SIG2 = 3.2, 9.0, 0.03
    EPS1, EPS2 = ER1 * EPS0, ER2 * EPS0
    dx, F0 = 0.05, 300e6
    V1 = C0 / np.sqrt(ER1)
    LX, LZ, X0 = 2.4, 3.6, 1.2
    Z_SRC, Z_REC, Z_INT = 1.0, 0.5, 2.5
    dt = 0.5 * dx / (C0 * np.sqrt(3))
    nt = int(np.ceil((((2 * Z_INT - Z_SRC) - Z_REC) / V1 + 10e-9) / dt))
    sh = (int(LX / dx) + 1, int(LX / dx) + 1, int(LZ / dx) + 1)

    t = np.arange(nt) * dt
    a = (np.pi * F0 * (t - 1.0 / F0)) ** 2
    wav = ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)

    def go(sigma2, interface):
        d = tmp_path
        MD.Grid(shape=sh, spacing=(dx,) * 3, nt=nt, dt=dt).save(str(d / "g.npz"), overwrite=True)
        eps = np.full(sh, EPS1); sig = np.zeros(sh)
        if interface:
            k = int(round(Z_INT / dx))
            eps[:, :, k:] = EPS2
            if sigma2:
                sig[:, :, k:] = sigma2
        MD.MaterialGrid(eps, np.full(sh, MU0), sig, spacing=(dx,) * 3
                        ).save(str(d / "m.npz"), overwrite=True)
        Acq = MD.AcquisitionPhysicalSpace
        Acq(locations=[[X0, X0, Z_SRC]], waveforms={"Ey": wav}, dt=dt, nt=nt
            ).save(str(d / "s.npz"), overwrite=True)
        Acq(locations=[[X0, X0, Z_REC]], waveforms={"Ey": np.zeros((nt, 1))}, dt=dt, nt=nt
            ).save(str(d / "r.npz"), overwrite=True)
        solver = MD.MaxwellDevito(grid=MD.Grid.load(str(d / "g.npz")),
                                  materials=MD.MaterialGrid.load(str(d / "m.npz")),
                                  pde_type="cpml", space_order=4, dtype="float64")
        out = solver.fwd(sparse_injections=[Acq.load(str(d / "s.npz"))],
                         sparse_extractions=[Acq.load(str(d / "r.npz"))]).sparse_extractions[0]
        return np.asarray(out.waveforms["Ey"], dtype=np.float64)[:, 0]

    h = go(None, False)
    refl_L = go(None, True) - h
    refl_C = go(SIG2, True) - h

    w = np.ones(nt); m = max(4, nt // 10)
    w[-m:] = 0.5 * (1 + np.cos(np.pi * np.arange(m) / m))
    SC, SL = np.fft.rfft(refl_C * w), np.fft.rfft(refl_L * w)
    f = np.fft.rfftfreq(nt, dt)
    band = (np.abs(SL) > 0.1 * np.abs(SL).max()) & (f > 30e6)
    ratio = SC[band] / SL[band]

    fC = MB.FresnelPlanarInterface(eps1=EPS1, mu1=MU0, eps2=EPS2, mu2=MU0, sigma2=SIG2)
    fL = MB.FresnelPlanarInterface(eps1=EPS1, mu1=MU0, eps2=EPS2, mu2=MU0)
    ana = np.array([fC.reflection(0.0, omega=2 * np.pi * ff) for ff in f[band]]) / fL.reflection(0.0)

    err = float(np.mean(np.abs(ratio - ana) / np.abs(ana)))
    assert err < 0.10, f"conductive-interface spectral ratio off by {err:.2%} (band-avg)"
