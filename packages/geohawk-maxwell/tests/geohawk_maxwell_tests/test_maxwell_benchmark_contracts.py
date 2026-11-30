# This file is part of GeoHawk.
#
# GeoHawk is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option)
# any later version.
#
# GeoHawk is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.  You should have received a copy of the GNU General Public
# License along with GeoHawk.  If not, see <https://www.gnu.org/licenses/>.
#
# Copyright (C) 2025-2026 Linan Xu

"""Contracts of the analytic Maxwell references in ``maxwell/benchmark.py`` (O142, O143, O144).

These references are the "mathematical truth" the finite-difference solvers are graded against,
so a reference that is silently wrong is the worst kind of bug: every comparison against it is
wrong too. Each check below pins one way a reference used to return a wrong answer without
complaint:

  * O142 -- the lossy (conductive-medium) dipole has a formula for Ez only; asking it for Er, Etheta
    or a snapshot used to return the LOSS-FREE field (sigma silently ignored). Now it refuses.
  * O143 -- the ray-theory reflected trace dropped the source start time ``t0`` from its time axis,
    and used one real Fresnel coefficient even where that is meaningless (conductive media, beyond
    the critical angle). The time axis is fixed; the out-of-range cases now refuse.
  * O144 -- a wavefield snapshot with several sources rotated every source's field with the LAST
    source's angle. Now each source is rotated with its own angle and then summed, so a snapshot of
    two sources equals the sum of the two one-source snapshots.

Pure NumPy (no solver, no devito): milliseconds per check.
"""
import numpy as np
import pytest

from GeoHawk.containers import Grid, AcquisitionPhysicalSpace as Acq

MB = pytest.importorskip("GeoHawk.simulations.maxwell.benchmark")

EPS0 = 8.8541878128e-12   # vacuum permittivity [F/m]
MU0 = 1.25663706212e-6    # vacuum permeability [H/m]


def _pulse_odd(t, t_c, tau):
    """Current I(t) = -(t - t_c) exp(-((t - t_c)/tau)^2).

    Its time derivative dI/dt = -(1 - 2 (t - t_c)^2 / tau^2) exp(...) has its extreme value
    exactly at t = t_c. The far field of a dipole is proportional to dI/dt at the retarded time
    t - r/v, so the far-field pulse peaks at the hand-computable time t_c + r/v.
    """
    s = t - t_c
    return -s * np.exp(-(s / tau) ** 2)


# --------------------------------------------------------------------------------------- O142
@pytest.mark.parametrize("sigma", [0.05, 0.0])
@pytest.mark.parametrize("method", ["evaluate_Er", "evaluate_Etheta", "evaluate_snapshot"])
def test_lossy_dipole_refuses_components_it_has_no_formula_for(method, sigma):
    """Lossy dipole: Er, Etheta and snapshots have no conductive-medium formula -> refuse.

    Before O142 these calls returned the inherited loss-free fields (bitwise equal to
    HertzianDipole3D at sigma = 0.05 S/m), i.e. a conductive medium was silently treated as a
    perfect insulator.
    """
    nt, dt = 64, 1e-10
    grid = Grid(shape=(4, 4, 4), spacing=(0.1, 0.1, 0.1), nt=nt, dt=dt)
    t = np.arange(nt) * dt
    src = Acq(locations=[[0.0, 0.0, 0.0]], waveforms={"Ez": _pulse_odd(t, 2e-9, 3e-10)[:, None]},
              dt=dt, nt=nt)
    rec = Acq(locations=[[1.0, 0.5, 0.2]], waveforms={"Ez": np.zeros((nt, 1))}, dt=dt, nt=nt)
    dip = MB.LossyHertzianDipole3D(epsilon=4 * EPS0, mu=MU0, sigma=sigma)
    args = (grid, src, 2e-9) if method == "evaluate_snapshot" else (grid, src, rec)
    with pytest.raises(NotImplementedError, match="only evaluate_Ez"):
        getattr(dip, method)(*args)


def test_lossy_dipole_still_computes_ez():
    """The refusals must not touch the one component the lossy class does implement."""
    nt, dt = 256, 5e-11
    grid = Grid(shape=(4, 4, 4), spacing=(0.1, 0.1, 0.1), nt=nt, dt=dt)
    t = np.arange(nt) * dt
    src = Acq(locations=[[0.0, 0.0, 0.0]], waveforms={"Ez": _pulse_odd(t, 2e-9, 3e-10)[:, None]},
              dt=dt, nt=nt)
    rec = Acq(locations=[[1.0, 0.5, 0.2]], waveforms={"Ez": np.zeros((nt, 1))}, dt=dt, nt=nt)
    ez = MB.LossyHertzianDipole3D(4 * EPS0, MU0, 0.05).evaluate_Ez(
        grid, src, rec, update_receivers=False)["waveforms"]
    assert np.all(np.isfinite(ez)) and np.max(np.abs(ez)) > 0.0


# --------------------------------------------------------------------------------------- O143
def _reflection_setup(eps1, eps2, offsets, t0, sigma1=0.0, sigma2=0.0):
    """y-directed dipole at z = 0 above an interface at z = Z_INT; receivers at z = 0."""
    dt, nt = 5e-11, 2000                       # 0.05 ns steps, 100 ns of record
    grid = Grid(shape=(2, 2, 2), spacing=(0.1, 0.1, 0.1), nt=nt, dt=dt)
    t_abs = t0 + np.arange(nt) * dt            # absolute time of each sample
    src = Acq(locations=[[0.0, 0.0, 0.0]],
              waveforms={"Ey": _pulse_odd(t_abs, 10e-9, 1e-9)[:, None]}, dt=dt, nt=nt, t0=t0)
    rec = Acq(locations=[[x, 0.0, 0.0] for x in offsets],
              waveforms={"Ey": np.zeros((nt, len(offsets)))}, dt=dt, nt=nt, t0=t0)
    fres = MB.FresnelPlanarInterface(eps1=eps1, mu1=MU0, eps2=eps2, mu2=MU0,
                                     sigma1=sigma1, sigma2=sigma2)
    return fres, grid, src, rec


Z_INT = 3.0          # interface depth [m]; source and receivers at z = 0


def test_reflected_trace_time_axis_carries_t0():
    """The reflection must arrive at the hand-computed absolute time t_c + r_img / v1.

    Geometry: zero-offset receiver, two-way path r_img = 2 * Z_INT = 6 m in a medium with
    eps_r = 4, so v1 = c / 2 and the travel time is 6 m / (1.499e8 m/s) = 40.03 ns. The source
    current is centred at t_c = 10 ns ABSOLUTE time, while the record starts at t0 = -30 ns.
    Expected arrival: 50.03 ns. Before O143 the returned time axis started at 0 instead of t0, so
    the same peak was reported at 80.03 ns (an error of 30 ns = 600 samples).
    """
    t0 = -30e-9
    fres, grid, src, rec = _reflection_setup(4 * EPS0, 9 * EPS0, [0.0], t0)
    res = fres.reflected_trace_ray(grid, src, rec, Z_INT, component="Ey", polarization="TE")

    # (a) the axis itself: absolute sample times t0 + k*dt.
    assert np.array_equal(res["t_array"], t0 + np.arange(grid.nt, dtype=float) * float(grid.dt))

    # (b) the physics: locate the peak of |trace| (parabolic refinement between samples) and
    # compare with the travel time computed by hand.
    tr = np.abs(res["waveforms"][:, 0])
    k = int(np.argmax(tr))
    assert 0 < k < grid.nt - 1 and tr[k] > 0.0
    y0, y1, y2 = tr[k - 1], tr[k], tr[k + 1]
    frac = 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    t_peak = res["t_array"][k] + frac * float(grid.dt)
    v1 = 1.0 / np.sqrt(MU0 * 4 * EPS0)
    t_expected = 10e-9 + 2.0 * Z_INT / v1
    assert abs(t_peak - t_expected) <= 2.0 * float(grid.dt), (t_peak, t_expected)


@pytest.mark.parametrize("which", ["sigma1", "sigma2"])
def test_reflected_trace_refuses_conductive_media(which):
    """With conduction R depends on frequency; one real factor per trace would be wrong."""
    fres, grid, src, rec = _reflection_setup(4 * EPS0, 9 * EPS0, [1.0], 0.0, **{which: 0.01})
    with pytest.raises(ValueError, match="non-conductive"):
        fres.reflected_trace_ray(grid, src, rec, Z_INT, component="Ey")


def test_reflected_trace_refuses_beyond_critical_angle():
    """eps_r 9 -> 3.2: critical angle arcsin(sqrt(3.2/9)) = 36.604 deg.

    Offset x over a two-way vertical path 2*Z_INT gives theta_i = arctan(x / (2*Z_INT)).
    x = 6 m -> 45 deg (beyond: refuse); x = 2.184 m -> 20 deg (below: computes).
    """
    eps1, eps2 = 9 * EPS0, 3.2 * EPS0
    x_45 = 2.0 * Z_INT * np.tan(np.radians(45.0))
    x_20 = 2.0 * Z_INT * np.tan(np.radians(20.0))

    fres, grid, src, rec = _reflection_setup(eps1, eps2, [x_20, x_45], 0.0)
    assert np.degrees(fres.critical_angle()) == pytest.approx(36.604, abs=1e-3)
    with pytest.raises(ValueError, match="critical angle"):
        fres.reflected_trace_ray(grid, src, rec, Z_INT, component="Ey")

    fres, grid, src, rec = _reflection_setup(eps1, eps2, [x_20], 0.0)
    res = fres.reflected_trace_ray(grid, src, rec, Z_INT, component="Ey")
    assert res["theta_deg"][0] == pytest.approx(20.0, abs=1e-9)
    assert np.all(np.isfinite(res["waveforms"])) and np.max(np.abs(res["waveforms"])) > 0.0


# --------------------------------------------------------------------------------------- O144
NODE_A = (2, 4, 4)
NODE_B = (6, 3, 5)


def _snapshot_setup():
    """9x9x9 grid, dx = 0.1 m, vacuum. Two sources sitting ON grid nodes, at different (x, y, z)
    so that every off-axis grid point sees them at different polar angles."""
    nt, dt = 200, 2.5e-11
    grid = Grid(shape=(9, 9, 9), spacing=(0.1, 0.1, 0.1), nt=nt, dt=dt)
    t = np.arange(nt) * dt
    w = _pulse_odd(t, 0.6e-9, 0.15e-9)
    # Node index * spacing, computed the same way the snapshot builds its coordinates, so the
    # source positions coincide with grid nodes bit for bit (0.6 != 6 * 0.1 in floating point).
    loc_a = [i * 0.1 for i in NODE_A]
    loc_b = [i * 0.1 for i in NODE_B]

    def acq(locs, cols):
        return Acq(locations=locs, waveforms={"Ez": np.stack(cols, axis=1)}, dt=dt, nt=nt)

    # Different amplitudes on purpose, so a swapped or duplicated source would show.
    return grid, acq([loc_a], [w]), acq([loc_b], [0.7 * w]), acq([loc_a, loc_b], [w, 0.7 * w])


def test_snapshot_of_two_sources_is_the_sum_of_one_source_snapshots():
    """Maxwell's equations are linear: the field of two dipoles is the sum of their fields.

    Before O144 the summed spherical components were rotated to Ez with the LAST source's polar
    angle, and each source's r = 0 node zeroed the running TOTAL there (deleting the other
    source's finite field at that node).
    """
    grid, sa, sb, sab = _snapshot_setup()
    dip = MB.HertzianDipole3D(epsilon=EPS0, mu=MU0)
    t_snap = 1.6e-9
    a = dip.evaluate_snapshot(grid, sa, t_snap)
    b = dip.evaluate_snapshot(grid, sb, t_snap)
    ab = dip.evaluate_snapshot(grid, sab, t_snap)

    for key in ("Ez", "Er", "Etheta"):
        ref = a[key] + b[key]
        scale = np.max(np.abs(ref))
        assert np.all(np.isfinite(ab[key])) and scale > 0.0
        rel = np.max(np.abs(ab[key] - ref)) / scale
        assert rel <= 1e-15, (key, rel)

    # The check can fail: rotating the summed spherical components with ONE source's angle (the
    # old rule) gives an Ez that is far from the true sum on this geometry.
    X, Y, Z = np.meshgrid(*[np.arange(9) * 0.1] * 3, indexing="ij")
    xb, yb, zb = (i * 0.1 for i in NODE_B)
    r_b = np.sqrt((X - xb) ** 2 + (Y - yb) ** 2 + (Z - zb) ** 2)
    th_b = np.arccos(np.clip((Z - zb) / np.where(r_b == 0.0, np.inf, r_b), -1.0, 1.0))
    ez_last = ab["Er"] * np.cos(th_b) - ab["Etheta"] * np.sin(th_b)
    ref = a["Ez"] + b["Ez"]
    assert np.max(np.abs(ez_last - ref)) / np.max(np.abs(ref)) > 1e-2

    # At source B's node the pair field is source A's (finite, non-zero) field, not zero.
    assert b["Ez"][NODE_B] == 0.0 and a["Ez"][NODE_B] != 0.0
    assert ab["Ez"][NODE_B] == a["Ez"][NODE_B]
    assert ab["Er"][NODE_B] == a["Er"][NODE_B] != 0.0
