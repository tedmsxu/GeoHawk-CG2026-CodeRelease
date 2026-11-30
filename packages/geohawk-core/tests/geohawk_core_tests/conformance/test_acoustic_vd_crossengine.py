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

"""The GOLDEN A/B of the variable-density acoustic column: it must reproduce
``ElasticDevito(vs=0)``, which is the SAME continuous problem (mu = 0) solved with 9 fields
instead of 4.

    p = -txx = -tyy = -tzz ,   kappa = lambda = rho*vp^2 ,   txy = txz = tyz = 0

WHY THIS IS THE STRONGEST GATE IN THE COLUMN. It is not an analytic solution in a special
medium and not a convergence trend: it is a second, independently written program marching
the same discrete system on a HETEROGENEOUS density model, term for term. Everything the two
share -- the CPML profile builder, the staggered buoyancy rule, the injection scaling, the
receiver registration -- is exercised on both sides at once.

THE ACCEPTANCE IS MACHINE PRECISION AND *NOT* BITWISE, and that is a prediction, not a
tolerance chosen after the fact: elastic evaluates ``lambda*a + lambda*b`` (one coefficient
Function per axis) while this engine evaluates ``kappa*(a + b)``; floating-point addition is
neither associative nor distributive. A reading at 1e-8 would mean something upstream
truncated the inputs -- never round-off accumulation -- and the threshold must not be
relaxed to accommodate it.

There is a SECOND reason, found by measuring rather than predicted: the two engines are not
even fed identical CPML coefficients. Their profile builders are different orderings of one
algebra and differ by up to 5.9 ULP in b and c (kappa is bitwise) -- see
test_acoustic_vd_cpml.py::test_the_profile_agrees_with_the_elastic_one_to_a_few_ulp. The
1e-15 agreement below therefore already contains that difference, marched over nt steps.
"""
import numpy as np
import pytest

# Devito precondition (audit A-1, 2026-10-25). This line used to import MD from GeoHawk.testing.tinycase, kept
# only for its side effects: MD (the Maxwell engine module) was never used here. The devito backend itself is chosen by
# GeoHawk.testing.pytest_plugin (geohawk-core) before any test module is imported, so the one effect still needed is
# "this module needs devito". tinycase.py belongs to geohawk-maxwell, so the old import also made this test need the
# Maxwell engine, which it does not use. Without devito the old import failed at collection (ModuleNotFoundError: devito,
# raised through em_tinycase -> simulations/common/forward_utils.py before tinycase's own skip was reached); this plain
# import fails the same way at the same line, so the outcome without devito is unchanged.
import devito  # noqa: F401  # devito precondition, formerly via GeoHawk.testing.tinycase (maxwell)
from GeoHawk.testing.conformance import engine_marks, lazy_engine_module

# Install matrix M0 (architect ruling CLAUDE_R0_PLACEMENT section 20): this file ships with geohawk-core, and core
# alone holds NO wave-equation engine. Every check here runs BOTH the variable-density acoustic engine and the
# isotropic elastic engine (the elastic run with vs = 0 is the reference), so neither engine is imported when the
# file is read: AV and EL are "lazy" handles that import the engine module the first time a name of it is used,
# i.e. inside a test. Each test carries the conformance_engine mark naming both engines (engine_marks, from the
# engine registry); when either engine is not installed, every test is SKIPPED with the engine's name in the reason
# instead of the whole file failing to load.
AV = lazy_engine_module('acoustic_vd', 'forward')
EL = lazy_engine_module('elastic_iso', 'forward')

pytestmark = [pytest.mark.xdist_group("acoustic_vd_crossengine"), *engine_marks(('acoustic_vd', 'elastic_iso'))]

DX, N, NT = 5.0e-3, 61, 240
VP, RHO1, RHO2 = 1500.0, 1000.0, 1200.0
F0 = 20.0e3
SHAPE, SP = (N, 1, N), (DX,) * 3
DT = 0.35 / (VP * np.sqrt(2.0 / DX ** 2) * (7.0 / 6.0))
PML = dict(width=8, faces=('x-', 'x+', 'z-', 'z+'), R_0=1e-4, power=2.0)
IFACE = N // 2 + 8
C = (N // 2) * DX
SRC_LOC = [[C, 0.0, C - 6 * DX]]
REC_LOC = [[C - 9 * DX, 0.0, C - 6 * DX], [C + 9 * DX, 0.0, C - 6 * DX],
           [C, 0.0, C - 14 * DX]]
#: machine precision at fp64 over this many steps -- NOT a knob (see the module docstring)
TOL = 1e-13


def _ricker():
    t = np.arange(NT) * DT
    a = (np.pi * F0 * (t - 1.2 / F0)) ** 2
    return ((1 - 2 * a) * np.exp(-a))[:, None]


def _model():
    vel = np.full(SHAPE, VP)
    rho = np.full(SHAPE, RHO1)
    rho[:, :, IFACE:] = RHO2                      # the contrast lives in DENSITY only
    return vel, rho


def _run_vd(src_comp):
    vel, rho = _model()
    g = AV.Grid(shape=SHAPE, spacing=SP, origin=(0.,) * 3, nt=NT, dt=DT)
    sol = AV.AcousticVDDevito(
        grid=g, materials=AV.MaterialGrid(velocity=vel, density=rho, spacing=SP),
        pde_type='cpml_type2', space_order=4, pml=AV.PMLParams(**PML), dtype='float64')
    A = AV.AcquisitionPhysicalSpace
    src = A(locations=SRC_LOC, waveforms={src_comp: _ricker()}, dt=DT, nt=NT)
    rec = A(locations=REC_LOC, waveforms={c: np.zeros((NT, len(REC_LOC)))
                                          for c in ('p', 'vx', 'vz')}, dt=DT, nt=NT)
    w = sol.fwd(sparse_injections=[src],
                sparse_extractions=[rec]).sparse_extractions[0].waveforms
    return {k: np.asarray(w[k], np.float64) for k in ('p', 'vx', 'vz')}


def _run_elastic(src_comp):
    vel, rho = _model()
    g = EL.Grid(shape=SHAPE, spacing=SP, origin=(0.,) * 3, nt=NT, dt=DT)
    sol = EL.ElasticDevito(
        grid=g, materials=EL.MaterialGrid(vp=vel, vs=np.zeros(SHAPE), rho=rho, spacing=SP),
        pde_type='cpml_type2', space_order=4, pml=EL.PMLParams(**PML), dtype='float64')
    A = EL.AcquisitionPhysicalSpace
    src = A(locations=SRC_LOC, waveforms={src_comp: _ricker()}, dt=DT, nt=NT)
    rec = A(locations=REC_LOC, waveforms={c: np.zeros((NT, len(REC_LOC)))
                                          for c in ('txx', 'tyy', 'tzz', 'txy', 'vx', 'vz')},
            dt=DT, nt=NT)
    w = sol.fwd(sparse_injections=[src],
                sparse_extractions=[rec]).sparse_extractions[0].waveforms
    out = {k: np.asarray(w[k], np.float64) for k in ('txx', 'tyy', 'tzz', 'txy', 'vx', 'vz')}
    out['p'] = -out['txx']
    return out


@pytest.fixture(scope="module")
def pair_p():
    return _run_vd('p'), _run_elastic('p')


@pytest.fixture(scope="module")
def pair_f():
    return _run_vd('fz'), _run_elastic('fz')


@pytest.mark.parametrize("comp", ['p', 'vx', 'vz'])
def test_explosive_source_matches_elastic_mu_zero(pair_p, comp):
    """A 'p' (pressure-rate glut) shot: every live component reproduces elastic(vs=0)."""
    new, ref = pair_p
    scale = np.max(np.abs(ref[comp]))
    assert scale > 0, f"the reference '{comp}' is identically zero -- the gate has no resolution"
    rel = np.max(np.abs(new[comp] - ref[comp])) / scale
    assert rel < TOL, (f"'{comp}' differs from ElasticDevito(vs=0) by {rel:.3e} (> {TOL:.0e}). "
                       f"At fp64 anything above round-off here means the two engines are not "
                       f"marching the same discrete system.")


@pytest.mark.parametrize("comp", ['p', 'vx', 'vz'])
def test_body_force_source_matches_elastic_mu_zero(pair_f, comp):
    """An 'fz' (body force) shot: the OTHER injection channel, which enters the velocity row
    instead of the pressure row and therefore tests a different seam."""
    new, ref = pair_f
    scale = np.max(np.abs(ref[comp]))
    assert scale > 0, f"the reference '{comp}' is identically zero -- the gate has no resolution"
    rel = np.max(np.abs(new[comp] - ref[comp])) / scale
    assert rel < TOL, f"'{comp}' differs from ElasticDevito(vs=0) by {rel:.3e} (> {TOL:.0e})"


def test_the_agreement_is_not_bitwise_and_that_is_the_prediction(pair_p):
    """Two engines agreeing TO THE BIT would falsify the stated mechanism, not confirm it.

    elastic sums ``lambda*a + lambda*b``; this engine sums ``kappa*(a + b)``. Distributivity
    does not hold in floating point, so a last-bit difference is REQUIRED. If this ever
    starts passing bitwise, the expression trees have converged (e.g. a rewrite factored the
    coefficient out) and the note in the module docstring is what needs updating -- do not
    "fix" it by loosening anything."""
    new, ref = pair_p
    assert not np.array_equal(new['p'], ref['p']), (
        "acoustic_vd and elastic(vs=0) now agree BITWISE on the pressure trace. That "
        "contradicts the documented mechanism (kappa*(a+b) vs lambda*a+lambda*b); find out "
        "which expression tree changed before trusting the agreement.")


def test_elastic_shear_stresses_are_bitwise_zero_in_the_mu_zero_reference(pair_p):
    """The reference is only a reference while mu = 0 really kills the shear rows.

    `build_staggered_material_functions.harmonic()` sets the shear stiffness to exactly 0.0 at
    every shear point that touches a fluid node (here: all of them), so this is BITWISE zero,
    not 'small'. A reading of 1e-18 would mean some
    path reintroduced a nonzero shear coefficient -- and then the A/B above would be
    comparing this engine against something that is no longer the mu = 0 degenerate case."""
    _, ref = pair_p
    assert np.count_nonzero(ref['txy']) == 0, "elastic(vs=0) grew a nonzero shear stress"
    assert np.array_equal(ref['txx'], ref['tyy']), "txx and tyy diverged under mu = 0"
    assert np.array_equal(ref['txx'], ref['tzz']), "txx and tzz diverged under mu = 0"
