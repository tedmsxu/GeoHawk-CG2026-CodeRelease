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

"""Cross-solver consistency and backwards-compatibility invariants.

In a homogeneous lossless medium, WHILE THE WAVEFRONT HAS NOT REACHED A WALL, all four 3D Maxwell
solvers integrate the same discrete equations and must agree to round-off -- any drift means one
of them changed physics. Once the wave touches a hard wall the solvers legitimately diverge (their
coefficient-halo conventions differ: e.g. without_BC fills eps_inv halo with vacuum, type0 leaves
Ce_b halo at zero), which is boundary physics, not a stencil bug -- the first version of this test
ran long enough to hit the walls and measured a meaningless 3.6e-5. Hence the short wavelet and
the interior-only time window.

The pml_width=0 spelling is pinned bit-for-bit, and the old dFD-era solver-key strings are pinned as
REJECTED (the constructor speaks the pde_type enum only), so a future cleanup cannot silently change
either.
"""
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD, tiny  # noqa: F401  (register the fixture only for these Maxwell tests)

N = 25                       # wall at 12 cells from the centre
NT = 85                      # front travels ~0.129 cells/step -> ~11 cells: probes hit, walls not
C = N // 2
SRC = (C, C, C)
REC = [(C + 4, C - 2, C + 3)]

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _run(tiny, pde, **kw):
    kw.setdefault("wavelet_cycles", 6.0)
    tr, _ = tiny.run(pde, (N, N, N), SRC, REC, comp="Ez", nt=NT, pml_width=0, **kw)
    return tr[:, 0]


@_cluster_only
def test_3d_family_agrees_in_homogeneous_medium(tiny):
    ref = _run(tiny, "maxwell_equations_CPML_type0")
    assert np.abs(ref).max() > 0
    for pde in ("maxwell_equations_CPML_type1",
                "maxwell_equations_without_BC",
                "maxwell_equations_lossy"):
        other = _run(tiny, pde)
        rel = np.linalg.norm(other - ref) / np.linalg.norm(ref)
        assert rel < 1e-10, f"{pde} drifted from type0: rel {rel:.3e}"


def test_old_dfd_era_pde_strings_are_rejected(tiny):
    """The dFD-era solver-key aliases died with the 2026-07-13 hard switch (architecture
    D16): the constructor speaks the pde_type enum only. An old string must fail LOUDLY
    (KeyError in the test map / ValueError in the constructor), never run silently."""
    import pytest
    with pytest.raises((KeyError, ValueError)):
        _run(tiny, "maxwell_equations_CPML")
    with pytest.raises((KeyError, ValueError)):
        _run(tiny, "maxwell_equations_CPML_performance_claude2")

@_cluster_only
def test_pml_width_zero_equals_empty_faces(tiny):
    """pml_width=0 (legal since 2026-07-13) == the old workaround width=1 + faces=[]."""
    a = _run(tiny, "maxwell_equations_CPML_type1")                       # pml_width=0
    tr, _ = tiny.run("maxwell_equations_CPML_type1", (N, N, N), SRC, REC,
                     comp="Ez", nt=NT, pml_width=1, pml_faces=(), wavelet_cycles=6.0)
    assert np.array_equal(a, tr[:, 0])


@_cluster_only
def test_lossy_sigma_zero_no_sponge_equals_without_bc(tiny):
    """lossy with sigma=0 and no sponge degenerates to the plain lossless Yee solver."""
    a = _run(tiny, "maxwell_equations_lossy")
    b = _run(tiny, "maxwell_equations_without_BC")
    rel = np.linalg.norm(a - b) / np.linalg.norm(b)
    assert rel < 1e-10


# --------------------------------------------------------------------------- 2.5D <-> 2D TM
_EPS0, _MU0 = 8.8541878128e-12, 1.25663706212e-6


def _ricker(nt, dt):
    f = 0.2 / dt / 7.0
    t = (np.arange(nt) - nt / 3.0) * dt
    a = (np.pi * f * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float64)[:, None]


def _tm_equiv_pair(gaussian):
    """Run a 3D 2.5D line source (invariant along y) and the 2D TM solver on the SAME x-z plane,
    with the SAME dx/dt/order/PML, and return their in-plane Ey receiver gathers. `gaussian` is
    None (Dirac line / TM point) or a per-axis sigma [sx, 0, sz] (line_gaussian / TM footprint)."""
    Nn, NT_, dx = 31, 90, 0.05
    c0 = 1.0 / np.sqrt(_EPS0 * _MU0)
    dt = 0.4 * dx / (c0 * np.sqrt(3.0))
    c = Nn // 2
    wav = _ricker(NT_, dt)
    pml = dict(width=5, R_0=1e-4, power=3.0)
    Acq = MD.AcquisitionPhysicalSpace
    rec3 = [[(7 + i) * dx, c * dx, (c + 6) * dx] for i in range(17)]
    rec2 = [[(7 + i) * dx, 0.0, (c + 6) * dx] for i in range(17)]

    g3 = MD.Grid(shape=(Nn, Nn, Nn), spacing=(dx,) * 3, origin=(0,) * 3, nt=NT_, dt=dt)
    m3 = MD.MaterialGrid(epsilon=np.ones((Nn, Nn, Nn)) * _EPS0, mu=np.ones((Nn, Nn, Nn)) * _MU0,
                         sigma=np.zeros((Nn, Nn, Nn)), spacing=(dx,) * 3, origin=(0,) * 3)
    s3 = MD.MaxwellDevito(grid=g3, materials=m3, pde_type='cpml', space_order=4,
                          pml=MD.PMLParams(faces=('x+', 'x-', 'y+', 'y-', 'z+', 'z-'), **pml),
                          dtype='float64')
    # self-describing source (2026-07-30): geometry/line_axis/gaussian_sigma live IN the Acquisition
    line = Acq(locations=[[c * dx, c * dx, c * dx]], waveforms={'Ey': wav}, dt=dt, nt=NT_,
               geometry='line', line_axis='y',
               gaussian_sigma=(gaussian if gaussian is not None else None))
    a = np.asarray(s3.fwd(sparse_injections=[line],
                          sparse_extractions=[Acq(locations=rec3, waveforms={'Ey': np.zeros((NT_, 17))},
                                        dt=dt, nt=NT_)]).sparse_extractions[0].waveforms['Ey'])

    g2 = MD.Grid(shape=(Nn, 1, Nn), spacing=(dx,) * 3, origin=(0,) * 3, nt=NT_, dt=dt)
    m2 = MD.MaterialGrid(epsilon=np.ones((Nn, 1, Nn)) * _EPS0, mu=np.ones((Nn, 1, Nn)) * _MU0,
                         sigma=np.zeros((Nn, 1, Nn)), spacing=(dx,) * 3, origin=(0,) * 3)
    s2 = MD.MaxwellDevito(grid=g2, materials=m2, pde_type='tm', space_order=4,
                          pml=MD.PMLParams(faces=('x+', 'x-', 'z+', 'z-'), **pml), dtype='float64')
    # transverse footprint in the x-z plane: since O107 the Acquisition carries it (the TM verb maps it
    # to the projection footprint like every other route; the hand-set dFD key is gone)
    src = Acq(locations=[[c * dx, 0.0, c * dx]], waveforms={'Ey': wav}, dt=dt, nt=NT_,
              gaussian_sigma=(list(gaussian) if gaussian is not None else None))
    rec = Acq(locations=rec2, waveforms={'Ey': np.zeros((NT_, 17))}, dt=dt, nt=NT_)
    b = np.asarray(s2.fwd(sparse_injections=[src], sparse_extractions=[rec]).sparse_extractions[0].waveforms['Ey'])
    return a, b


@_cluster_only
def test_line_gaussian_matches_2d_tm_gaussian():
    """A 3D 2.5D line source is, by construction, a 2D field extruded along the invariant axis, so
    its in-plane slice must equal the 2D TM solver -- and this survives adding a Gaussian footprint:
    line_gaussian(sigma=[sx,0,sz]) transverse-smooths the SAME plane a 2D TM gaussian_footprint does.
    The plain Dirac line vs TM point sets the achievable floor (finite y-tiling + y-face PML keep the
    3D field from being PERFECTLY y-invariant); the Gaussian pair must track that same floor, proving
    the footprint is applied identically in the 2.5D and the native-2D paths."""
    a0, b0 = _tm_equiv_pair(None)
    base = np.linalg.norm(a0 - b0) / np.linalg.norm(b0)
    assert np.abs(b0).max() > 0
    assert base < 1e-2, f"baseline line-vs-TM already off: {base:.3e}"
    ag, bg = _tm_equiv_pair([0.1, 0.0, 0.1])
    rel = np.linalg.norm(ag - bg) / np.linalg.norm(bg)
    assert rel < 3.0 * base, (f"line_gaussian ({rel:.3e}) does not track the TM-gaussian the way the "
                              f"Dirac line tracks TM-point ({base:.3e}) -- footprint paths disagree.")

# ==================================================== material staggering across the solvers
def _heterogeneous_pair(kind_patch=None, dtype='float64'):
    """Run `cpml` and `lossy` on the SAME model with a HORIZONTAL permittivity interface, and
    return their Ez gathers.

    ``kind_patch`` replaces the averaging `kind` that `lossy` asks `material_at_stagger` for."""
    import GeoHawk.simulations.devito_utils as DU
    import GeoHawk.simulations.maxwell.forward_propagators as MP
    Nn, NT_, dx = 61, 200, 0.05
    c0 = 1.0 / np.sqrt(_EPS0 * _MU0)
    # dt is set by the FASTEST medium (eps_r = 1); the slow half-space does not tighten it.
    dt = 0.4 * dx / (c0 * np.sqrt(3.0))
    c = Nn // 2
    wav = _ricker(NT_, dt)
    pml = dict(width=6, R_0=1e-4, power=3.0)
    faces = ('x+', 'x-', 'y+', 'y-', 'z+', 'z-')
    Acq = MD.AcquisitionPhysicalSpace

    # The interface is HORIZONTAL, so the material varies along z, and only components staggered
    # in z meet the averaging. For E that is Ez -- the GPR vertical dipole. A tangential component
    # (Ey) is staggered in y and reads the same eps(z) either way, so it cannot see this at all.
    z = np.arange(Nn)[None, None, :] * np.ones((Nn, Nn, Nn))
    er = np.where(z > c + 0.5, 9.0, 1.0)               # a deliberately hard contrast
    eps = er * _EPS0
    m = MD.MaterialGrid(epsilon=eps, mu=np.ones((Nn,) * 3) * _MU0,
                        sigma=np.zeros((Nn,) * 3), spacing=(dx,) * 3, origin=(0,) * 3)
    g = MD.Grid(shape=(Nn,) * 3, spacing=(dx,) * 3, origin=(0,) * 3, nt=NT_, dt=dt)
    src = Acq(locations=[[c * dx, c * dx, (c - 8) * dx]], waveforms={'Ez': wav}, dt=dt, nt=NT_)
    rl = [[(c + 3 + i) * dx, c * dx, (c - 8) * dx] for i in range(6)]
    mk = lambda: Acq(locations=rl, waveforms={'Ez': np.zeros((NT_, len(rl)))}, dt=dt, nt=NT_)

    def run(pde):
        s = MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                             pml=MD.PMLParams(faces=faces, **pml), dtype=dtype)
        return np.asarray(s.fwd(sparse_injections=[src],
                                sparse_extractions=[mk()]).sparse_extractions[0].waveforms['Ez'],
                          dtype=np.float64)

    # THE RECORD MUST OUTLAST THE REFLECTION AND END BEFORE THE WALLS ANSWER. Both halves are
    # asserted, because both have already been got wrong here: a first version's window ended
    # before the reflection arrived (and reported a believable 6.5e-11 instead of failing), and a
    # second included wall interaction (4.7e-4, which is the two solvers' DIFFERENT absorbing
    # boundaries -- `cpml` uses CPML, `lossy` a sponge -- not their material handling; this file's
    # own header says the four solvers agree only while the wavefront has not reached a wall).
    cells_per_step = c0 * dt / dx
    t_refl_cells = np.hypot(8.0, 2.0 * 8.5)              # deepest offset, two-way to the interface
    t_wall_cells = 2.0 * ((Nn - pml['width']) - Nn // 2)  # out to the absorber and back
    assert NT_ * cells_per_step > 1.4 * t_refl_cells, (
        f"the record is {NT_ * cells_per_step:.0f} cells of travel but the reflection needs "
        f"{t_refl_cells:.0f} -- this gate would be differencing two direct waves")
    assert NT_ * cells_per_step < t_wall_cells, (
        f"the record is {NT_ * cells_per_step:.0f} cells of travel and the walls answer at "
        f"{t_wall_cells:.0f} -- the comparison would be measuring two different absorbers")

    a = run('cpml')
    orig = MP.material_at_stagger
    if kind_patch is not None:
        MP.material_at_stagger = lambda arr, shift, kind: orig(arr, shift, kind_patch)
    try:
        b = run('lossy')
    finally:
        MP.material_at_stagger = orig
    return a, b


@_cluster_only
def test_the_two_material_staggering_routes_agree_across_an_interface():
    """The claim in `material_at_stagger`'s own docstring, finally gated.

    The solvers reach the staggered material by two DIFFERENT routes. `cpml` (and `type0`, and
    `without_BC`) hold the NODE coefficient 1/eps and let Devito interpolate IT onto each
    component's half-node -- a two-point average of 1/eps, i.e. implicitly a HARMONIC mean of eps.
    `lossy` builds staggered coefficient Functions directly and must therefore do the averaging
    itself, which is what `material_at_stagger(..., 'harmonic')` is for. The docstring asserts
    these coincide "bit-for-bit when sigma == 0". Nothing tested it.

    The existing consistency gates in this file run a HOMOGENEOUS medium, where every averaging
    rule agrees trivially and the claim is vacuous. This one puts a hard eps_r 1 -> 9 interface in
    the model and drives Ez, the component staggered ALONG the direction the material varies --
    the only kind that meets the averaging at all (measured in the workspace study
    test_devito_material_interface_QC/: a tangential component reads the same eps(z) either way).

    Getting this wrong is not subtle in its consequences and is invisible in its symptoms: before
    `lossy` was fixed it displaced the material half a cell, which moved the reflection by
    0.25-1.0 cells INDEPENDENTLY of dx and cost 7-107% trace error, while every homogeneous test
    stayed green."""
    a, b = _heterogeneous_pair()
    nrm = float(np.max(np.abs(a))) or 1.0
    err = float(np.max(np.abs(a - b))) / nrm
    print(f"\ncpml vs lossy across an eps_r 1->9 interface: {err:.3e} relative")
    assert err < 1e-12, (
        f"the two routes to the staggered material disagree by {err:.3e} across an interface. "
        f"They agree in a homogeneous medium, so this is the AVERAGING, not the physics: one of "
        f"them is no longer taking the harmonic mean of eps that the other gets implicitly from "
        f"Devito's interpolation of 1/eps.")


@_cluster_only
def test_fault_arithmetic_eps_average_breaks_the_two_routes_apart():
    """The inverted assertion. Ask `material_at_stagger` for an arithmetic mean of eps instead of
    a harmonic one and the agreement above must collapse -- otherwise that gate is not policing
    the rule it claims to.

    This is the fault the elastic suite's G4.3 and G4.6b police for the elastic engine, injected
    here for Maxwell, where until now NOTHING in the suite could see which averaging was asked
    for."""
    a, b = _heterogeneous_pair(kind_patch='arithmetic')
    nrm = float(np.max(np.abs(a))) or 1.0
    err = float(np.max(np.abs(a - b))) / nrm
    print(f"\nfault 'arithmetic eps average' INSTALLED: cpml vs lossy = {err:.3e} relative")
    assert err > 1e-4, (
        f"forcing an ARITHMETIC average of eps changed the interface response by only {err:.3e}, "
        f"so the agreement gate above would have passed on a broken averaging rule")

