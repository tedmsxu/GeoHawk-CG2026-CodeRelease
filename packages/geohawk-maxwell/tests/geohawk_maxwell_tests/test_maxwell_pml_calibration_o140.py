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


"""How strongly the Maxwell absorbing layer (CPML) damps the wave -- gates for O140 (2026-10-07).

Physics in one paragraph. Around the model sits an absorbing layer of thickness L. Inside it
the field is damped at a rate d(depth) = d_max * (depth / L)**power (units 1/s). A wave that
crosses the layer, bounces off its outer wall and comes back is reduced by about
exp(-2 * d_max * L / ((power + 1) * c)), where c is the wave speed. Asking for that number to be
R_0 fixes d_max = (power + 1) * c * ln(1/R_0) / (2 L): the damping depends on the WAVE SPEED only.

The code builds d_max from a conductivity sigma_max that is sized with a "background
permittivity" eps_bg and then divided by the vacuum permittivity eps0, so d_max carries an
extra factor eps_bg / eps0. Until O140 the Maxwell engine passed eps_bg = min(eps). In a model
with an air layer that is eps0 and nothing happens; in an all-soil model (relative permittivity
eps_r = 9, say) the damping was 9 times stronger than asked for. On a grid a damping profile
that rises too steeply is itself seen as a change of material and reflects part of the wave:
measured 3.87e-4 instead of 2.46e-5 (evidence_O140). Since O140 eps_bg = eps0, as in the acoustic
and elastic engines.

Three gates:
  * the layer coefficients of an all-soil model are the speed-only ones, bit for bit;
  * an air/soil model's coefficients are exactly what they were before O140 (min(eps) = eps0
    there), so its traces cannot change;
  * the reflection of an all-soil model, measured against a large-domain reference, is <= 3 R_0
    at normal incidence (it read 3.87e-4 = 39 R_0 before O140 -- the strike).
"""
import numpy as np
import pytest
import GeoHawk.simulations.maxwell.forward as MD
from GeoHawk.simulations.devito_utils import compute_cpml_1d_arrays, pin_unpaired_plus_sample
from GeoHawk.simulations.maxwell.forward_utils import build_maxwell_cpml_setup

# The vacuum permittivity the CPML builder divides by (F/m). It is deliberately NOT scipy's
# CODATA-2022 value (8.8541878188e-12): eps_bg must cancel the builder's own number exactly.
EPS0_BUILDER = 8.8541878128e-12
EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6


# ------------------------------------------------------------------------------------------
# 1-2. The layer coefficients themselves (no time stepping: only the grid is built)
# ------------------------------------------------------------------------------------------
def _setup(eps):
    """Build the CPML coefficient arrays the 3-D engine would use for permittivity `eps`."""
    n, w, dx = eps.shape[0], 6, 0.02
    pml = MD.PMLParams(width=w, faces=("x-", "x+", "y-", "y+", "z-", "z+"), R_0=1e-5, power=3.0)
    g = MD.Grid(shape=eps.shape, spacing=(dx,) * 3, nt=10, dt=1e-11)
    m = MD.MaterialGrid(epsilon=eps, mu=np.full(eps.shape, MU0), sigma=np.zeros(eps.shape),
                        spacing=(dx,) * 3)
    eng = MD.MaxwellDevito(grid=g, materials=m, pde_type='cpml_type1', space_order=4, pml=pml,
                           dtype='float64')
    return build_maxwell_cpml_setup(dict(eng._dFD), eng.grid, eng.materials, np.float64,
                                    layout='staircase'), eng, pml


def _expected(eng, pml, eps_bg, shift):
    """The 1-D (kappa, b, c) arrays along x computed directly from the shared builder."""
    c_max = 1.0 / np.sqrt(float(np.min(eng.materials.mu * eng.materials.epsilon)))
    arrays = compute_cpml_1d_arrays(eng.grid.shape[0], pml.width, eng.grid.spacing[0], True, True,
                                    c_max, eps_bg, eng.grid.dt, pml.power, pml.R_0, pml.a_max,
                                    pml.n, shift=shift, kappa_max=pml.kappa_max,
                                    kappa_power=pml.kappa_power)
    # The magnetic (half-cell, shift 0.5) samples: the engine freezes the one sample that sits
    # outside the last electric node on each '+' face (O137), so the expectation does the same.
    return pin_unpaired_plus_sample(*arrays) if shift == 0.5 else arrays


def _got(setup, stag):
    return (np.asarray(setup['b_coeffs']['x'][stag].data, dtype=np.float64),
            np.asarray(setup['c_coeffs']['x'][stag].data, dtype=np.float64))


def test_all_soil_layer_is_speed_scaled():
    """eps_r = 9 everywhere: the damping must be the speed-only one (eps_bg = eps0), bit for bit,
    and must differ from the pre-O140 min(eps) sizing (so this gate can tell the two apart)."""
    eps = np.full((20, 20, 20), 9.0 * EPS0)
    setup, eng, pml = _setup(eps)
    assert setup['eps_bg'] == EPS0_BUILDER
    for stag, shift in (('E', 0.0), ('H', 0.5)):
        b, c = _got(setup, stag)
        _, b_new, c_new = _expected(eng, pml, EPS0_BUILDER, shift)
        _, b_old, c_old = _expected(eng, pml, 9.0 * EPS0, shift)
        assert np.any(b_new != 1.0), "the layer is empty -- this gate would see nothing"
        assert np.array_equal(b, b_new) and np.array_equal(c, c_new), (
            f"{stag}: layer coefficients are not the speed-only ones")
        assert not np.array_equal(b, b_old), f"{stag}: still sized with min(eps) (pre-O140)"


def test_air_soil_layer_unchanged_by_o140():
    """Air (eps0) over soil (eps_r = 9): min(eps) = eps0, so the coefficients must equal the
    pre-O140 sizing exactly -- every model with an air layer keeps bit-identical traces."""
    eps = np.full((20, 20, 20), 9.0 * EPS0)
    eps[:, :, :7] = EPS0
    setup, eng, pml = _setup(eps)
    for stag, shift in (('E', 0.0), ('H', 0.5)):
        b, c = _got(setup, stag)
        _, b_old, c_old = _expected(eng, pml, float(np.min(eps)), shift)
        assert np.any(b_old != 1.0)
        assert np.array_equal(b, b_old) and np.array_equal(c, c_old), (
            f"{stag}: an air/soil model's absorbing layer changed")


# ------------------------------------------------------------------------------------------
# 3. The reflection itself, 2-D TM, all soil
# ------------------------------------------------------------------------------------------
# Geometry (cells of DX). The engine adds the absorbing layer OUTSIDE the model grid, so the
# source at model cell x = 50 sits 50 cells from the layer's inner edge. The receiver sits ON
# the source, so the x- face reflects straight back (normal incidence) along a 100-cell path.
# Every other face is >= 95 cells away, so within NT (the pulse travels 180 cells) only the x-
# face is heard. The reference ("truth") is a big domain with no absorbing layer whose hard
# walls are too far to be heard in NT. R = max|small - truth| / (the truth's direct wave at a
# receiver 100 cells away = the length of the reflected path), i.e. the reflection with the
# geometric spreading taken out.
_ER, _DX, _W, _R0, _NT = 9.0, 0.01, 10, 1e-5, 780


def _tm_run(shape, src, recs, width):
    v = 1.0 / np.sqrt(_ER * EPS0 * MU0)
    dt = 0.4 * _DX / (v * np.sqrt(3))
    f0 = v / (15 * _DX)                                  # 15 cells per wavelength at f0
    t = np.arange(_NT) * dt
    a = (np.pi * f0 * (t - 1.5 / f0)) ** 2
    ricker = ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)
    g = MD.Grid(shape=shape, spacing=(_DX,) * 3, nt=_NT, dt=dt)
    m = MD.MaterialGrid(epsilon=np.full(shape, _ER * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=(_DX,) * 3)
    pml = MD.PMLParams(width=width, faces=("x-", "x+", "z-", "z+") if width else (),
                       R_0=_R0, power=3.0)
    S = MD.AcquisitionPhysicalSpace(locations=[[src[0] * _DX, 0.0, src[1] * _DX]],
                                    waveforms={"Ey": ricker}, dt=dt, nt=_NT)
    R = MD.AcquisitionPhysicalSpace(locations=[[x * _DX, 0.0, z * _DX] for x, z in recs],
                                    waveforms={"Ey": np.zeros((_NT, len(recs)))}, dt=dt, nt=_NT)
    sol = MD.MaxwellDevito(grid=g, materials=m, pde_type='tm', space_order=4, pml=pml,
                           dtype='float64')
    out = sol.fwd(sparse_injections=[S], sparse_extractions=[R]).sparse_extractions[0]
    return np.asarray(out.waveforms["Ey"], dtype=np.float64)


def test_all_soil_reflection_at_most_3R0():
    """eps_r = 9, layer 10 cells, R_0 = 1e-5: reflection <= 3 R_0 at normal incidence.
    Measured 2.46e-5 after O140, 3.87e-4 before (the profile was 9x too steep)."""
    xs, zs = 50, 105                                     # 50 cells from the x- layer
    small = _tm_run((xs + 95 + 10 + 1, 1, zs + 95 + 10 + 1), (xs, zs), [(xs, zs)], _W)
    m = 95                                               # truth: walls 95 cells from every probe
    truth = _tm_run((m + 2 * xs + m + 1, 1, 2 * m + 1), (m, m), [(m, m), (m + 2 * xs, m)], 0)
    ref = np.abs(truth[:, 1]).max()
    assert ref > 0 and np.abs(small).max() > 0
    refl = np.abs(small[:, 0] - truth[:, 0]).max() / ref
    print(f"\nall-soil eps_r=9 normal-incidence reflection {refl:.3e} (R_0 = {_R0:.0e})")
    assert refl <= 3 * _R0, f"reflection {refl:.3e} > 3 R_0 = {3 * _R0:.0e}"
