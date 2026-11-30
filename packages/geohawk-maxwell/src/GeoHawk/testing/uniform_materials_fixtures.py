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
"""Shared parts of the test file ``tests/GeoHawk/simulations/test_uniform_materials.py``, moved here verbatim (toolbox P1-d,
TESTING-HELPERS, 2026-10-23) so that other test files can use them without importing a test
module. The test file imports them back under the same names.

Names: DX, EPS0, MU0, N2, NT, P, _pair, _ricker.
"""
import numpy as np
import GeoHawk.simulations.maxwell.forward as MD
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid


EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6

NT, DX, P = 160, 0.03, 8

N2 = 41

def _ricker(nt, dt, f0):
    t = (np.arange(nt) * dt - 1.1 / f0) * np.pi * f0
    return ((1 - 2 * t ** 2) * np.exp(-t ** 2)).reshape(-1, 1)

def _pair(shape, pml_faces, eps_r_top=3.2, eps_r_bottom=6.0):
    """The same physics declared two ways: mu/sigma as tensors, and as scalars."""
    eps = np.full(shape, eps_r_top * EPS0)
    eps[..., shape[2] // 2:] = eps_r_bottom * EPS0          # heterogeneous either way
    hetero = MaterialGrid(epsilon=eps, mu=np.full(shape, MU0),
                          sigma=np.zeros(shape), spacing=(DX,) * 3)
    uniform = MaterialGrid(epsilon=eps.copy(), mu=MU0, sigma=0.0, spacing=(DX,) * 3)
    c0 = 1.0 / np.sqrt(eps_r_top * EPS0 * MU0)
    dt = 0.4 * DX / (c0 * np.sqrt(3))
    g = MD.Grid(shape=shape, spacing=(DX,) * 3, nt=NT, dt=dt)
    pml = MD.PMLParams(width=P, faces=pml_faces, R_0=1e-4, power=3.0)
    return hetero, uniform, g, pml, dt, c0
