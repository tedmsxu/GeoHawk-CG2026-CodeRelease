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

"""3-D Maxwell: pde_type='no_bc' refuses a conductivity; 'lossy' accepts uniform (scalar) materials.

1. 'no_bc' is the loss-free Yee update and never reads sigma. Until 2026-10-12 a model with sigma != 0 ran
   silently as if sigma were 0. It now raises ValueError for ANY non-zero sigma (exact test, no tolerance:
   architect ruling, 2026-10-12). With sigma = 0 nothing changes (bitwise against the base, see the package
   evidence; here: the three spellings of "zero" give the same trace bit for bit).
2. 'lossy' with a uniform (scalar) material raised IndexError (reviewer, O165-A): the stagger averages index
   along each axis, and a scalar has none. A scalar material must now give exactly the trace of the same
   material written out as a full array.
Small 3-D case (16^3 nodes, 40 steps, float64): seconds on one CPU core.
"""
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD  # noqa: F401  (devito env)
import GeoHawk.simulations.maxwell.forward as MX
from GeoHawk.simulations.maxwell.forward_utils import EPSILON_0 as EPS0, MU_0 as MU0

N, NT, DX = 16, 40, 0.05
SHAPE, SP, O = (N,) * 3, (DX,) * 3, (0.0,) * 3
DT = 0.4 * DX / (np.sqrt(3.0) / np.sqrt(4.0 * EPS0 * MU0))


def _wavelet():
    t = np.arange(NT) * DT
    f0 = 0.3 / (8 * DT)
    a = (np.pi * f0 * (t - 1.2 / f0)) ** 2
    return ((1 - 2 * a) * np.exp(-a))[:, None]


def _trace(pde, eps, mu, sig, pml=None):
    g = MX.Grid(shape=SHAPE, spacing=SP, origin=O, nt=NT, dt=DT)
    m = MX.MaterialGrid(epsilon=eps, mu=mu, sigma=sig, spacing=SP, origin=O, shape=SHAPE)
    Acq = MX.AcquisitionPhysicalSpace
    src = Acq(locations=[[7 * DX, 8 * DX, 8 * DX]], waveforms={'Ey': _wavelet()}, dt=DT, nt=NT)
    rec = Acq(locations=[[10 * DX, 8 * DX, 9 * DX], [5 * DX, 6 * DX, 8 * DX]],
              waveforms={'Ey': np.zeros((NT, 2))}, dt=DT, nt=NT)
    kw = dict(pml=pml) if pml is not None else {}
    sol = MX.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=2, dtype='float64', **kw)
    return np.array(sol.fwd(sparse_injections=[src], sparse_extractions=[rec]).sparse_extractions[0].waveforms['Ey'])


#: the single non-zero cell of each array case: an interior cell, a cell on a face, and a corner of the model.
#: The face and corner cases catch a check that looks only at the interior (reviewer M1, strike S2).
_ONE_CELL = {"one_cell": (3, 4, 5), "face_cell": (0, 4, 5), "corner_cell": (N - 1, N - 1, N - 1)}


@pytest.mark.parametrize("sig", ["scalar", "one_cell", "face_cell", "corner_cell"])
def test_no_bc_refuses_any_nonzero_conductivity(sig):
    """Any sigma != 0 is refused, however small and wherever it sits: one cell at 1e-30 S/m is enough (exact test),
    in the interior, on a face, or in a corner."""
    if sig == "scalar":
        s = 1e-3
    else:
        s = np.zeros(SHAPE)
        s[_ONE_CELL[sig]] = 1e-30
    with pytest.raises(ValueError) as ei:
        _trace('no_bc', np.full(SHAPE, 4 * EPS0), MU0, s)
    msg = str(ei.value)
    for part in ("pde_type='no_bc'", "loss-free Yee update", "does not read sigma", "'lossy' or 'cpml'",
                 "pass sigma = 0"):
        assert part in msg, msg


def test_no_bc_with_zero_conductivity_still_runs_and_every_zero_is_the_same():
    """sigma = 0 as a full array, as a scalar, and as -0.0: no refusal, and the same trace bit for bit
    (non-trivial: the trace is not all zeros)."""
    eps = np.full(SHAPE, 4 * EPS0)
    a = _trace('no_bc', eps, MU0, np.zeros(SHAPE))
    b = _trace('no_bc', eps, MU0, 0.0)
    c = _trace('no_bc', eps, MU0, -0.0)
    assert np.abs(a).max() > 0
    assert np.array_equal(a, b) and np.array_equal(a, c)


@pytest.mark.parametrize("pml", [None, 4], ids=["no_sponge", "sponge4"])
def test_lossy_accepts_uniform_materials_and_matches_the_full_array_run(pml):
    """'lossy' with scalar eps / mu / sigma gives exactly the trace of the same materials as full arrays
    (before: IndexError in devito_utils.avg2)."""
    p = MX.PMLParams(width=pml, faces=('x-', 'x+', 'y-', 'y+', 'z-', 'z+')) if pml else None
    e, m, s = 4 * EPS0, MU0, 2e-3
    scalar = _trace('lossy', e, m, s, p)
    full = _trace('lossy', np.full(SHAPE, e), np.full(SHAPE, m), np.full(SHAPE, s), p)
    assert np.abs(full).max() > 0
    assert np.array_equal(scalar, full)
