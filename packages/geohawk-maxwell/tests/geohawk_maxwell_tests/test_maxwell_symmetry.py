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

"""Mirror / axis-swap symmetry of the forward solvers.

A point source at the exact centre NODE of an odd homogeneous cube must radiate a field with the
full symmetry of the problem. This single invariant caught three real bugs in July 2026: the CPML
'+'-face half-cell gap (asymmetry 1.7e-4), the float32 Acquisition coordinates (1.8e-6), and it
pinned the 2D-TM missing z-boundary.

Two regimes, tested separately because their error budgets differ by design, with tolerances set
from measured healthy baselines (each ~5 orders below the bug it guards against):

  INTERIOR-ONLY (the wavefront never reaches a wall): the stencil itself is exactly symmetric, so
  mirror pairs TRANSVERSE to the field's staggering axis must agree to round-off (measured 0.0).
  The pair ALONG the staggering axis carries a small source-side staggering residual (measured
  2.5e-7 healthy) -- budgeted, and flagged in CODE_REVIEW_maxwell_devito.md as an open question.

  PML-ENGAGED (waves absorbed and partially returned): the '-' and '+' faces must absorb equally
  -- this is exactly what the 2026-07-12 '+'-face bug broke (2.2e-3 measured then; 1.7e-12 healthy
  now). The pair along the staggering axis is NOT asserted here: it sits at ~1e-2 even after the
  fix, an un-investigated staggering-direction boundary effect (documented, not hidden).

A dipole's axial and transverse radiation genuinely differ, so only symmetric PAIRS are compared,
never all probes against each other.
"""
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD, tiny  # noqa: F401  (register the fixture only for these Maxwell tests)

EXACT = 1e-12          # transverse mirrors, interior-only: measured 0.0
AXIAL = 1e-5           # staggering-axis mirror, interior-only: measured 2.5e-7
PML_FACE = 1e-8        # transverse mirrors with the PML engaged: measured 1.7e-12; bug was 2.2e-3

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _pair(tr, i, j):
    return float(np.abs(tr[:, i] - tr[:, j]).max() / np.abs(tr).max())


SIX = lambda c, off: [(c + off, c, c), (c - off, c, c),
                      (c, c + off, c), (c, c - off, c),
                      (c, c, c + off), (c, c, c - off)]


# ----------------------------------------------------------------- interior-only (exact regime)
@pytest.mark.parametrize("pde", ["maxwell_equations_CPML_type0",
                                 "maxwell_equations_CPML_type1"])
@_cluster_only
def test_3d_interior_stencil_symmetry(tiny, pde):
    """Ey source; wavefront stays inside (front ~11.6 cells < wall at 16). Transverse mirror
    pairs and the x<->z swap must be exact; the axial (y) pair gets the staggering budget."""
    N = 21
    c = N // 2
    tr, _ = tiny.run(pde, (N, N, N), (c, c, c), SIX(c, 6), comp="Ey",
                     pml_width=6, pml_faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                     nt=90, wavelet_cycles=6.0)
    assert _pair(tr, 0, 1) < EXACT          # +/-x  (transverse)
    assert _pair(tr, 4, 5) < EXACT          # +/-z  (transverse)
    assert _pair(tr, 0, 4) < EXACT          # x vs z (transverse isotropy)
    assert _pair(tr, 2, 3) < AXIAL          # +/-y  (along the staggering axis)


@_cluster_only
def test_3d_symmetry_with_fp32_unrepresentable_coordinate(tiny):
    """Regression for the float32-coordinate bug (fixed 2026-07-12): a padded source coordinate
    float32 cannot represent used to land ~2e-6 cells off-node and break the TRANSVERSE mirrors
    at ~2e-6 of peak (healthy: exact). dx=0.05 with pml_width 6 reproduces that coordinate class."""
    N, dx = 21, 0.05
    c = N // 2
    padded = (c + 6) * dx
    assert float(np.float32(padded)) != padded     # the coordinate really is fp32-hostile
    tr, _ = tiny.run("maxwell_equations_CPML_type1", (N, N, N), (c, c, c), SIX(c, 5),
                     comp="Ey", dx=dx, pml_width=6,
                     pml_faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                     nt=90, wavelet_cycles=6.0)
    assert _pair(tr, 0, 1) < 1e-9
    assert _pair(tr, 4, 5) < 1e-9


# The telegrapher's own symmetry check moved to test_telegrapher.py with the engine (2026-07-15).


# ----------------------------------------------------------------- PML engaged (boundary regime)
@pytest.mark.parametrize("pde", ["maxwell_equations_CPML_type0",
                                 "maxwell_equations_CPML_type1"])
@_cluster_only
def test_3d_pml_plus_minus_face_equality(tiny, pde):
    """Long run: waves enter the CPML and partially return. The '-' and '+' faces must absorb
    identically (transverse pairs). Guards the 2026-07-12 '+'-face fix."""
    N = 21
    c = N // 2
    tr, _ = tiny.run(pde, (N, N, N), (c, c, c), SIX(c, 6), comp="Ey",
                     pml_width=6, pml_faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                     nt=300, wavelet_cycles=6.0)
    assert _pair(tr, 0, 1) < PML_FACE       # +/-x
    assert _pair(tr, 4, 5) < PML_FACE       # +/-z
    # +/-y (along Ey's staggering axis) measured ~1e-2 even when healthy -- an un-investigated
    # staggering-direction boundary effect, tracked in CODE_REVIEW_maxwell_devito.md. Not asserted.


# AIR ARMS (O140, architect ruling 2026-10-07). The fixtures above use eps_r = 3.2. Until O140
# the absorbing layer was sized with min(eps), i.e. damped 3.2x harder than asked for in these
# fixtures, so hardly any wave reached the outer '+' cells -- and the '+'-face defect fixed by
# O137 stayed below 1e-8 (measured on the pre-O137 code: 5.5e-10 at eps_r = 3.2, 8.7e-7 in air).
# The same checks in air (eps_r = 1, where the layer is sized exactly as asked) can no longer be
# hidden by an over-damped layer.
@pytest.mark.parametrize("pde", ["maxwell_equations_CPML_type0",
                                 "maxwell_equations_CPML_type1"])
@_cluster_only
def test_3d_pml_plus_minus_face_equality_in_air(tiny, pde):
    """As test_3d_pml_plus_minus_face_equality, with eps_r = 1 (pre-O137 code read 1.2e-6)."""
    N = 21
    c = N // 2
    tr, _ = tiny.run(pde, (N, N, N), (c, c, c), SIX(c, 6), comp="Ey",
                     pml_width=6, pml_faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                     nt=300, wavelet_cycles=6.0, eps_r=1.0)
    assert _pair(tr, 0, 1) < PML_FACE       # +/-x
    assert _pair(tr, 4, 5) < PML_FACE       # +/-z


def test_2d_tm_four_probe_symmetry(tiny):
    """2D TM: the out-of-plane E is NODE (no staggering axis in the plane), so all four probes
    coincide even with the PML engaged. Also guards the rewritten TM solver's face mapping."""
    N = 21
    c = N // 2
    probes = [(c + 6, 0, c), (c - 6, 0, c), (c, 0, c + 6), (c, 0, c - 6)]
    tr, _ = tiny.run("maxwell_equations_CPML_TM_mode", (N, 1, N), (c, 0, c), probes,
                     comp="Ey", pml_width=4, pml_faces=("x-", "x+", "z-", "z+"), nt=300,
                     wavelet_cycles=6.0)
    for i, j in ((0, 1), (2, 3), (0, 2)):
        assert _pair(tr, i, j) < PML_FACE


def test_2d_tm_four_probe_symmetry_in_air(tiny):
    """As test_2d_tm_four_probe_symmetry, with eps_r = 1 (see the AIR ARMS note above;
    pre-O137 code read 8.7e-7 here)."""
    N = 21
    c = N // 2
    probes = [(c + 6, 0, c), (c - 6, 0, c), (c, 0, c + 6), (c, 0, c - 6)]
    tr, _ = tiny.run("maxwell_equations_CPML_TM_mode", (N, 1, N), (c, 0, c), probes,
                     comp="Ey", pml_width=4, pml_faces=("x-", "x+", "z-", "z+"), nt=300,
                     wavelet_cycles=6.0, eps_r=1.0)
    for i, j in ((0, 1), (2, 3), (0, 2)):
        assert _pair(tr, i, j) < PML_FACE


def test_2d_tm_orientation_invariance(tiny):
    """The same physics written as (N,N,1)[Ez] and (N,1,N)[Ey] must give the same trace -- the
    pre-2026-07-12 TM solver could not do this (its second active axis silently had no boundary)."""
    N = 21
    c = N // 2
    tr_xy, _ = tiny.run("maxwell_equations_CPML_TM_mode", (N, N, 1), (c, c, 0),
                        [(c + 6, c, 0)], comp="Ez",
                        pml_width=4, pml_faces=("x-", "x+", "y-", "y+"), nt=200,
                        wavelet_cycles=6.0)
    tr_xz, _ = tiny.run("maxwell_equations_CPML_TM_mode", (N, 1, N), (c, 0, c),
                        [(c + 6, 0, c)], comp="Ey",
                        pml_width=4, pml_faces=("x-", "x+", "z-", "z+"), nt=200,
                        wavelet_cycles=6.0)
    assert np.abs(tr_xy - tr_xz).max() / np.abs(tr_xy).max() < EXACT
