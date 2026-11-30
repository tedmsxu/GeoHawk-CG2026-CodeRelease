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
"""Shared parts of the test file ``tests/GeoHawk/simulations/test_maxwell_cpml_type2.py``, moved here verbatim (toolbox P1-d,
TESTING-HELPERS, 2026-10-23) so that other test files can use them without importing a test
module. The test file imports them back under the same names.

Names: DX, EPS0, MU0, N, N3, NT, NT3, P, W3, _W, _bh, _case, _case3d, _truth.
"""
import numpy as np
import GeoHawk.simulations.maxwell.forward as MD


EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6

N, NT, DX, P = 61, 240, 0.03, 10

def _bh(nt, dt, f0):
    t = np.arange(nt) * dt
    T = 1.55 / f0
    w = np.zeros(nt)
    m = t < T
    x = t[m] / T
    w[m] = (0.35875 - 0.48829 * np.cos(2 * np.pi * x) + 0.14128 * np.cos(4 * np.pi * x)
            - 0.01168 * np.cos(6 * np.pi * x))
    return w.reshape(-1, 1)

def _case(pde):
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    dt = 0.4 * DX / (c0 * np.sqrt(3))
    g = MD.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=dt)
    m = MD.MaterialGrid(epsilon=np.full((N, 1, N), 3.2 * EPS0), mu=np.full((N, 1, N), MU0),
                        sigma=np.zeros((N, 1, N)), spacing=(DX,) * 3)
    pml = MD.PMLParams(width=P, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=3.0)
    # OFF-centre source: a symmetric layout can hide a face/half-cell misregistration.
    src = MD.AcquisitionPhysicalSpace(
        locations=[[25 * DX, 0.0, 20 * DX]], waveforms={"Ey": _bh(NT, dt, c0 / (16 * DX))},
        dt=dt, nt=NT)
    sol = lambda: MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                                   pml=pml, dtype='float64')
    return sol, src, dt

def _W(comp, times):
    return MD.WavefieldParams(components=[comp], time_snapshot_indexes=times,
                              spatial_step_interval=(1, 1, 1), storage='memory')

def _truth(sol, src, comp, times, tmp_path, base):
    sol().fwd(sparse_injections=[src],
              wavefield_extractions=[MD.WavefieldParams(
                  components=[comp], time_snapshot_indexes=times,
                  spatial_step_interval=(1, 1, 1), directory=str(tmp_path),
                  base_filename=base, storage='disk_stream')])
    return np.squeeze(np.load(tmp_path / f"{base}_{comp}.npy")).astype(np.float64)

# --------------------------------------------------------------------------------------
# 3D cpml_type2 (the 'cpml' alias target): forward, checkpoint, band, source_hilbert.
# Baseline is the EXPLICIT 'cpml_type1' so the comparison never depends on the alias.
# --------------------------------------------------------------------------------------
N3, NT3, W3 = 40, 160, 8

def _case3d(pde, faces=('x-', 'x+', 'y-', 'y+', 'z-', 'z+'), layered=False):
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    dt = 0.4 * DX / (c0 * np.sqrt(3)) / (7 / 6)
    shape = (N3, N3, N3)
    eps = np.full(shape, 3.2 * EPS0)
    if layered:
        eps[..., N3 // 2:] = 6.4 * EPS0
    g = MD.Grid(shape=shape, spacing=(DX,) * 3, nt=NT3, dt=dt)
    m = MD.MaterialGrid(epsilon=eps, mu=np.full(shape, MU0), sigma=np.zeros(shape),
                        spacing=(DX,) * 3)
    pml = MD.PMLParams(width=W3, faces=faces, R_0=1e-4, power=3.0)
    src = MD.AcquisitionPhysicalSpace(                    # off-centre: no symmetry to hide in
        locations=[[15 * DX, 22 * DX, 13 * DX]],
        waveforms={"Ey": _bh(NT3, dt, c0 / (14 * DX))}, dt=dt, nt=NT3)
    sol = lambda: MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                                   pml=pml, dtype='float64')
    return sol, src, dt
