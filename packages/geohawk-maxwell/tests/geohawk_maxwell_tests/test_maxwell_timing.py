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

"""The timing convention, pinned (physics review item (4), 2026-07-13).

The leapfrog fixes what each array index MEANS. LEVEL-INDEXED since 2026-08-15: E-trace row n
holds E(n*dt), H-trace row n holds H((n-1/2)*dt), and the source still acts dt/2 after its
nominal timestamp. Net observables on a nominal row*dt axis: E events arrive dt/2 LATE (only the
source offset survives now that the receiver's -dt sampling term is gone), H events dt/2 late
too, and their MUTUAL lag is unchanged at +dt/2. These are CONVENTIONS, not errors -- but every
alignment with analytic solutions or field data depends on them, so this file keeps them from
drifting. Full audit with the dt-sweep methodology and the two measurement
traps (wall echoes inside the correlation window; the near-field H phase bias that forces the
slope-not-value verdict): test_devito_Maxwell_timing_convention/verify_timing.py.
"""
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD, EPS0, MU0, C0, tiny  # noqa: F401  (register the fixture only for these Maxwell tests)

MB = pytest.importorskip("GeoHawk.simulations.maxwell.benchmark")

ER = 3.2
V = C0 / np.sqrt(ER)
F0 = 400e6
DX = 0.03
L = 3.0                      # probe at 1.05 m = 2.5*lambda; 0.45 m clearance to the +x wall
X0 = 1.5
R_PROBE = 1.05
T_MAX = R_PROBE / V + 1.0 / F0 + 4e-9      # full wavelet in, first wall echo (+5.4 ns) out
CFLS = [0.5, 0.3, 0.2]

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _sub_lag(a, b, dt):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    cc = np.correlate(a, b, mode="full")
    i = int(np.argmax(np.abs(cc)))
    y0, y1, y2 = np.abs(cc[i - 1]), np.abs(cc[i]), np.abs(cc[i + 1])
    sub = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-300)
    return (i - (n - 1) + sub) * dt


def _run(tmp_path, cfl):
    dt = cfl * DX / (C0 * np.sqrt(3))
    nt = int(np.ceil(T_MAX / dt))
    n = int(round(L / DX)) + 1
    sh, sp = (n, n, n), (DX, DX, DX)
    t = np.arange(nt) * dt
    a = (np.pi * F0 * (t - 1.0 / F0)) ** 2
    wav = ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)
    MD.Grid(shape=sh, spacing=sp, nt=nt, dt=dt).save(str(tmp_path / "g.npz"), overwrite=True)
    MD.MaterialGrid(np.full(sh, ER * EPS0), np.full(sh, MU0), np.zeros(sh), spacing=sp
                    ).save(str(tmp_path / "m.npz"), overwrite=True)
    Acq = MD.AcquisitionPhysicalSpace
    src = [[X0, X0, X0]]
    rec = [[X0 + R_PROBE, X0, X0]]
    Acq(locations=src, waveforms={"Ey": wav}, dt=dt, nt=nt).save(str(tmp_path / "s.npz"), overwrite=True)
    Acq(locations=rec, waveforms={"Ey": np.zeros((nt, 1)), "Hz": np.zeros((nt, 1))},
        dt=dt, nt=nt).save(str(tmp_path / "r.npz"), overwrite=True)
    solver = MD.MaxwellDevito(grid=MD.Grid.load(str(tmp_path / "g.npz")),
                              materials=MD.MaterialGrid.load(str(tmp_path / "m.npz")),
                              pde_type="cpml", space_order=4, dtype="float64")
    out = solver.fwd(sparse_injections=[Acq.load(str(tmp_path / "s.npz"))],
                     sparse_extractions=[Acq.load(str(tmp_path / "r.npz"))]).sparse_extractions[0]
    tr_e = np.asarray(out.waveforms["Ey"], dtype=np.float64)[:, 0]
    tr_h = np.asarray(out.waveforms["Hz"], dtype=np.float64)[:, 0]
    g = MD.Grid(shape=(2, 2, 2), spacing=sp, nt=nt, dt=dt)
    s_ = Acq(locations=src, waveforms={"Ey": wav}, dt=dt, nt=nt)
    r_ = Acq(locations=rec, waveforms={"Ey": np.zeros((nt, 1))}, dt=dt, nt=nt)
    ana = np.asarray(MB.hertzian_dipole_trace(ER * EPS0, MU0, g, s_, r_, component="Ey"
                                              )["waveforms"], dtype=np.float64)[:, 0]
    return tr_e, tr_h, ana, dt


@_cluster_only
def test_timing_convention_slopes(tiny, tmp_path):
    """dt-sweep at fixed dx: the lag of the E trace against the analytic (nominal-time) solution
    must scale as +dt/2, and the H-E mutual lag as +dt/2 (their intercepts hold the dx-dispersion
    and near-field biases, which are dt-independent). QC baselines: +0.426 and +0.498.

    THE E WINDOW MOVED BY EXACTLY +1 ON 2026-08-15, and by nothing else. Forward traces are now
    level-indexed (`maxwell_level_index_traces`), so the receiver's -dt sampling contribution is
    gone and only the SOURCE's +dt/2 remains: the E trace arrives dt/2 LATE where it used to
    arrive dt/2 early. Same magnitude, opposite sign, same window WIDTH (0.35) -- this is a
    convention change, not a loosened tolerance. The H-E mutual lag is untouched: both traces
    shifted together.  Old window: -0.70 < b_e < -0.35, baseline -0.574."""
    dts, lag_e, lag_he = [], [], []
    for cfl in CFLS:
        tr_e, tr_h, ana, dt = _run(tmp_path, cfl)
        dts.append(dt)
        lag_e.append(_sub_lag(tr_e, ana, dt))
        lag_he.append(_sub_lag(tr_h, tr_e, dt))
    b_e = np.polyfit(dts, lag_e, 1)[0]
    b_he = np.polyfit(dts, lag_he, 1)[0]
    assert 0.30 < b_e < 0.65, f"E-vs-analytic lag slope {b_e:+.3f}, convention says +0.5"
    assert 0.35 < b_he < 0.65, f"H-vs-E lag slope {b_he:+.3f}, convention says +0.5"


def test_maxwell_trace_times_helper():
    dt, nt, t0 = 0.5e-9, 4, 1e-9
    # level-indexed since 2026-08-15: E row n <-> n*dt, H row n <-> (n-1/2)*dt
    assert np.allclose(MD.maxwell_trace_times(nt, dt, "Ez", t0),
                       np.array([0, 1, 2, 3]) * dt + t0)
    assert np.allclose(MD.maxwell_trace_times(nt, dt, "Hx", t0),
                       np.array([-0.5, 0.5, 1.5, 2.5]) * dt + t0)
    assert np.allclose(MD.maxwell_trace_times(nt, dt, "E"),
                       np.array([0, 1, 2, 3]) * dt)
    with pytest.raises(ValueError):
        MD.maxwell_trace_times(nt, dt, "Q")
    # the E-H stagger the convention promises: exactly half a sample
    d = MD.maxwell_trace_times(nt, dt, "Ey") - MD.maxwell_trace_times(nt, dt, "Hz")
    assert np.allclose(d, 0.5 * dt)
