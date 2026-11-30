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

"""THE gate this engine exists for: a plane interface returns R = (Z2-Z1)/(Z2+Z1), Z = rho*c,
INCLUDING when the whole contrast lives in the density.

Why the usual physics gates cannot replace it: the analytic point-source check runs in a
HOMOGENEOUS medium, where rho only sets a global amplitude scale -- it has no resolution on
density whatsoever. An engine could get rho completely wrong and still pass it.

Geometry is 1-D along z so there is no geometric spreading and the measured amplitude ratio
IS R:

    z-PML | ... src(200) ... rec(400) .......... interface(800) ... | z+PML

Amplitudes are measured two independent ways -- a signed peak ratio and a least-squares
projection of the reflected window onto the direct window (aligned by cross-correlation).
One sample on a dispersive grid is not an amplitude.

THE NEGATIVE CONTROL HAS RESOLUTION. The constant-density engine runs the same four cases:
on the rho-only case its model carries no contrast at all and it must read ~0, while it
reads real values on the other three. That is what makes its zero informative rather than
vacuous -- and the ratio between the two engines on the mixed cases (4.4x, 11.6x) is the
measured statement of why this column was built.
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
# alone holds NO wave-equation engine. Every check here reads the module fixture `measured`, which runs BOTH the
# variable-density engine and the constant-density acoustic engine (the negative control), so neither engine is
# imported when the file is read: AV and AC are "lazy" handles that import the engine module the first time a name
# of it is used, i.e. inside a test. Each test carries the conformance_engine mark naming both engines; when either
# is not installed, every test is SKIPPED with the engine's name in the reason instead of the file failing to load.
AV = lazy_engine_module('acoustic_vd', 'forward')
AC = lazy_engine_module('acoustic', 'forward')

pytestmark = [pytest.mark.xdist_group("acoustic_vd_reflection"), *engine_marks(('acoustic_vd', 'acoustic'))]

DZ, N, NT = 1.0e-4, 1200, 4500
F0, T0 = 500.0e3, 1.2 / 500.0e3
I_SRC, I_REC, I_IFACE = 200, 400, 800
SHAPE, SP, PML = (1, 1, N), (DZ,) * 3, 20

#: (label, (rho1, c1), (rho2, c2)) -- breast-tissue values (fat / fibroglandular / water)
CASES = {
    'c_only':   ((937.0, 1470.0), (937.0, 1515.0)),
    'rho_only': ((937.0, 1470.0), (1040.0, 1470.0)),
    'both':     ((937.0, 1470.0), (1040.0, 1515.0)),
    'water_fat': ((1000.0, 1479.0), (937.0, 1470.0)),
}
#: measured 0.17-0.91% at 13.4 points per wavelength (workspace stage1_forward/reflection.py);
#: the margin covers the interface's half-cell material averaging, not an unknown.
REL_TOL = 0.015


def _analytic_R(m1, m2):
    (r1, c1), (r2, c2) = m1, m2
    return (r2 * c2 - r1 * c1) / (r2 * c2 + r1 * c1)


def _layers(m1, m2):
    (r1, c1), (r2, c2) = m1, m2
    rho = np.full(SHAPE, r1); rho[:, :, I_IFACE:] = r2
    vel = np.full(SHAPE, c1); vel[:, :, I_IFACE:] = c2
    return vel, rho


def _dt(vmax):
    return 0.35 / (vmax * np.sqrt(1.0 / DZ ** 2) * (7.0 / 6.0))


def _ricker(dt):
    t = np.arange(NT) * dt
    a = (np.pi * F0 * (t - T0)) ** 2
    return ((1 - 2 * a) * np.exp(-a))[:, None]


def _estimators(tr, dt, c1):
    """(peak ratio, least-squares ratio) of the reflected window over the direct window."""
    t_dir = (I_REC - I_SRC) * DZ / c1 + T0
    t_ref = ((I_IFACE - I_SRC) + (I_IFACE - I_REC)) * DZ / c1 + T0
    half = int(round(1.4 / F0 / dt))
    i_d, i_r = int(round(t_dir / dt)), int(round(t_ref / dt))
    d, r = tr[i_d - half:i_d + half], tr[i_r - half:i_r + half]
    pk = float(r[np.argmax(np.abs(r))] / d[np.argmax(np.abs(d))])
    lags = np.arange(-half // 2, half // 2 + 1)
    L = lags[int(np.argmax([abs(np.dot(np.roll(d, l), r)) for l in lags]))]
    ds = np.roll(d, L)
    return pk, float(np.dot(ds, r) / np.dot(ds, ds))


def _trace_vd(m1, m2):
    vel, rho = _layers(m1, m2); dt = _dt(float(vel.max()))
    g = AV.Grid(shape=SHAPE, spacing=SP, origin=(0.,) * 3, nt=NT, dt=dt)
    sol = AV.AcousticVDDevito(
        grid=g, materials=AV.MaterialGrid(velocity=vel, density=rho, spacing=SP),
        pde_type='cpml_type2', space_order=4, dtype='float64',
        pml=AV.PMLParams(width=PML, faces=('z-', 'z+'), R_0=1e-4, power=2.0))
    A = AV.AcquisitionPhysicalSpace
    res = sol.fwd(sparse_injections=[A(locations=[[0., 0., I_SRC * DZ]],
                                       waveforms={'p': _ricker(dt)}, dt=dt, nt=NT)],
                  sparse_extractions=[A(locations=[[0., 0., I_REC * DZ]],
                                        waveforms={'p': np.zeros((NT, 1))}, dt=dt, nt=NT)])
    tr = np.asarray(res.sparse_extractions[0].waveforms['p'], np.float64)[:, 0]
    return _estimators(tr, dt, m1[1])


def _trace_const_density(m1, m2):
    vel, _ = _layers(m1, m2); dt = _dt(float(vel.max()))
    g = AC.Grid(shape=SHAPE, spacing=SP, origin=(0.,) * 3, nt=NT, dt=dt)
    sol = AC.AcousticDevito(
        grid=g, materials=AC.MaterialGrid(velocity=vel, spacing=SP),
        pde_type='cpml_type2', space_order=4, dtype='float64',
        pml=AC.PMLParams(width=PML, faces=('z-', 'z+'), R_0=1e-4, power=2.0))
    A = AC.AcquisitionPhysicalSpace
    res = sol.fwd(sparse_injections=[A(locations=[[0., 0., I_SRC * DZ]],
                                       waveforms={'p': _ricker(dt)}, dt=dt, nt=NT)],
                  sparse_extractions=[A(locations=[[0., 0., I_REC * DZ]],
                                        waveforms={'p': np.zeros((NT, 1))}, dt=dt, nt=NT)])
    tr = np.asarray(res.sparse_extractions[0].waveforms['p'], np.float64)[:, 0]
    return _estimators(tr, dt, m1[1])


@pytest.fixture(scope="module")
def measured():
    out = {}
    for key, (m1, m2) in CASES.items():
        out[key] = {'analytic': _analytic_R(m1, m2),
                    'vd': _trace_vd(m1, m2),
                    'cd': _trace_const_density(m1, m2)}
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_reflection_coefficient_matches_the_impedance_formula(measured, case):
    """R = (Z2-Z1)/(Z2+Z1) with Z = rho*c, for a contrast in c, in rho, or in both."""
    m = measured[case]
    Ra = m['analytic']
    for name, val in zip(('peak', 'lsq'), m['vd']):
        rel = abs(val - Ra) / abs(Ra)
        assert rel < REL_TOL, (f"{case} ({name}): measured R = {val:+.5f}, analytic "
                               f"{Ra:+.5f}, off by {rel:.2%} (> {REL_TOL:.1%})")


def test_a_density_only_contrast_reflects_at_all(measured):
    """The whole reason for the column: rho 937 -> 1040 at constant c must return R = 0.0521.

    Stated as its own gate rather than folded into the parametrised one because it is the
    ONE case a constant-density solver cannot represent at any tolerance."""
    m = measured['rho_only']
    assert abs(m['vd'][1] - m['analytic']) / abs(m['analytic']) < REL_TOL
    assert m['vd'][1] > 0.04, "a density-only interface returned essentially nothing"


def test_the_constant_density_engine_is_blind_to_a_density_only_contrast(measured):
    """The negative control, and it HAS resolution: the same solver reads +0.0152 and -0.0031
    on the velocity-bearing cases, so its ~0 here is a measurement, not a dead instrument."""
    rho_only = abs(measured['rho_only']['cd'][1])
    c_only = abs(measured['c_only']['cd'][1])
    assert rho_only < 1e-4, (f"the constant-density engine returned {rho_only:.3e} on a "
                             f"density-only interface; its model has no contrast there")
    assert c_only > 1e-2, ("the constant-density control read ~0 on the VELOCITY case too -- "
                           "the instrument is dead and the zero above carries no information")
    assert abs(measured['rho_only']['vd'][1]) / max(rho_only, 1e-30) > 1e3, (
        "the variable-density engine must beat the blind one by orders of magnitude here")


def test_the_underestimation_factors_reproduce_the_motivating_numbers(measured):
    """The project's premise, measured in the library rather than quoted: on tissue interfaces
    whose impedance contrast is carried mainly by density, a constant-density solver
    underestimates R by a factor that DIFFERS PER INTERFACE -- so it is not a global
    calibration anybody can divide out. Measured 4.42x (fat/fibroglandular) and 11.55x
    (water/fat)."""
    fat_fibro = abs(measured['both']['vd'][1] / measured['both']['cd'][1])
    water_fat = abs(measured['water_fat']['vd'][1] / measured['water_fat']['cd'][1])
    assert 4.0 < fat_fibro < 5.0, f"fat/fibroglandular underestimation factor {fat_fibro:.2f}"
    assert 10.5 < water_fat < 13.0, f"water/fat underestimation factor {water_fat:.2f}"
    assert water_fat / fat_fibro > 2.0, (
        "the two factors must DIFFER -- if they were equal the error would be a global "
        "scale factor and this engine would not be needed")
