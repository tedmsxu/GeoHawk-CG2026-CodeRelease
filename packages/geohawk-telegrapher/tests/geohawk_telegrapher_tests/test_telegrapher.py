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

"""Regression tests for the standalone telegrapher engine (telegrapher.forward.TelegrapherDevito).

The telegrapher was extracted from MaxwellDevito into its own engine on 2026-07-15, parallel to
maxwell / acoustic / elastic. These two checks used to live in test_maxwell_analytic.py and
test_maxwell_symmetry.py; they moved here with the engine. `telegrapher_tiny.run("telegrapher_equation_damp_BC",
...)` runs TelegrapherDevito (GeoHawk/testing/telegrapher_tinycase.py, through this file's own fixture
`telegrapher_tiny`; the `tiny` of conftest.py is the Maxwell case and is not used here) -- the scalar damped EM wave equation
mu*eps*E_tt + mu*sigma*E_t - Lap(E) = S with a single collocated 'E' field. The file needs the telegrapher
engine only (toolbox P1-e3): grid and acquisitions come from GeoHawk.containers, the error measure from
simulations/benchmark_utils.py.
"""
import numpy as np
import pytest

from GeoHawk.containers import AcquisitionPhysicalSpace, Grid
from GeoHawk.simulations.benchmark_utils import calculate_l2_error   # physics-agnostic error measure
from GeoHawk.testing.em_tinycase import EPS0, MU0, ricker

TB = pytest.importorskip("GeoHawk.simulations.telegrapher.benchmark")   # TelegrapherGreenFunction3D

EXACT = 1e-12          # transverse mirrors, interior-only: measured 0.0


# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): every check in this
# file advances a three-dimensional wavefield -- 2 of 2 refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707) --
# so the whole FILE carries the cluster mark; the mark and the guard share one predicate (GeoHawk/testing/three_d_guard.py).
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

pytestmark = cluster_only_marker()


@pytest.fixture
def telegrapher_tiny(tmp_path):
    """The telegrapher's tiny case. Its own name, not `tiny`: a test that asks for conftest.py's `tiny` (the Maxwell
    case) is charged the Maxwell engine by the T1 scope selection and by the P2 move rules."""
    from GeoHawk.testing.telegrapher_tinycase import TelegrapherTinyCase
    return TelegrapherTinyCase(tmp_path)


def _pair(tr, i, j):
    return float(np.abs(tr[:, i] - tr[:, j]).max() / np.abs(tr).max())


SIX = lambda c, off: [(c + off, c, c), (c - off, c, c),
                      (c, c + off, c), (c, c - off, c),
                      (c, c, c + off), (c, c, c - off)]


def test_telegrapher_interior_symmetry(telegrapher_tiny):
    """Scalar COLLOCATED field: no staggering axis, so ALL mirror pairs and the axis swaps are
    exact in the interior-only regime."""
    N = 21
    c = N // 2
    tr, _ = telegrapher_tiny.run("telegrapher_equation_damp_BC", (N, N, N), (c, c, c), SIX(c, 6),
                     comp="E", pml_width=6,
                     pml_faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                     nt=90, wavelet_cycles=6.0)
    for i, j in ((0, 1), (2, 3), (4, 5), (0, 2), (0, 4)):
        assert _pair(tr, i, j) < EXACT


def test_telegrapher_matches_analytic_green_function(telegrapher_tiny):
    """Amplitude ratio in [0.9, 1.1] and polarity correlation > 0.9 against the EXACT solution.

    The TelegrapherGreenFunction3D normalization is defined to match this solver's injection
    convention, so agreement here pins the whole calibration chain. relL2 itself is dispersion-
    dominated on a grid this coarse, hence the loose 20%; the amplitude and polarity bounds are
    the actual assertions (a sign error gives correlation -1, a scaling error moves the ratio).
    """
    N, dx, nt = 48, 0.05, 260
    c = N // 2
    r_off = 12                               # ~1 wavelength at the conftest wavelet
    tr, dt = telegrapher_tiny.run("telegrapher_equation_damp_BC", (N, N, N), (c, c, c),
                      [(c + r_off, c, c)], comp="E", dx=dx, nt=nt,
                      pml_width=6, pml_faces=("x-", "x+", "y-", "y+", "z-", "z+"))
    g = Grid(shape=(2, 2, 2), spacing=(dx, dx, dx), nt=nt, dt=dt)
    Acq = AcquisitionPhysicalSpace
    src = Acq(locations=[[c * dx] * 3], waveforms={"E": ricker(nt, dt)}, dt=dt, nt=nt)
    rec = Acq(locations=[[(c + r_off) * dx, c * dx, c * dx]],
              waveforms={"E": np.zeros((nt, 1))}, dt=dt, nt=nt)
    ana = TB.TelegrapherGreenFunction3D(epsilon=3.2 * EPS0, mu=MU0, dl=1.0)
    E_ana = np.asarray(ana.evaluate_E(g, src, rec, component="E",
                                      update_receivers=False)["waveforms"], dtype=np.float64)
    fd, an = tr[:, 0], E_ana[:, 0]
    corr = float(np.dot(fd, an) / (np.linalg.norm(fd) * np.linalg.norm(an)))
    ratio = float(np.abs(fd).max() / np.abs(an).max())
    assert corr > 0.9, f"polarity/shape broken: correlation {corr:+.3f}"
    assert 0.9 < ratio < 1.1, f"amplitude calibration broken: ratio {ratio:.3f}"
    assert calculate_l2_error(fd, an) < 0.20
