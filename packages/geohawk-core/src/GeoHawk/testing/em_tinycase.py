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

"""The engine-free half of the tiny electromagnetic test case (toolbox P1-e3).

A "tiny case" is one small forward run used by many regression tests: a few tens of cells, a Ricker
wavelet, one source and some receivers, float64. Writing the grid, the materials (permittivity
epsilon, permeability mu, conductivity sigma) and the two acquisitions to .npz files and reading
them back is the same for both electromagnetic engines -- the Maxwell engine (vector E and H fields)
and the telegrapher engine (one scalar E field, the damped wave equation). Only the line that builds
the solver differs. This file holds the shared part; each engine's own test helper adds that line:

  * GeoHawk.testing.tinycase.TinyCase                      -- the Maxwell engine (geohawk-maxwell);
  * GeoHawk.testing.telegrapher_tinycase.TelegrapherTinyCase -- the telegrapher (geohawk-telegrapher).

Why the split: an installation that has only one of the two engines must be able to run that
engine's tests. Everything here comes from geohawk-core (the containers and the electromagnetic
material grid shared by both engines), so this file needs no engine at all.
"""
import numpy as np

from GeoHawk.containers import AcquisitionPhysicalSpace, Grid, PMLParams
# The EM material grid (epsilon, mu, sigma) shared by the Maxwell and telegrapher engines.
from GeoHawk.simulations.common.forward_utils import MaterialGrid

#: Vacuum permittivity (F/m) and permeability (H/m), and the speed of light in vacuum (m/s).
EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
C0 = 1.0 / np.sqrt(EPS0 * MU0)


def ricker(nt, dt, cycles=18.0):
    """A Ricker wavelet whose centre frequency fits the tiny test grids."""
    f0 = 0.25 / (cycles * dt)
    t = np.arange(nt) * dt
    a = (np.pi * f0 * (t - 1.0 / f0)) ** 2
    return ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)


class EMTinyCase:
    """Builds the .npz inputs for one tiny forward run and returns the receiver traces.

    Every test needs the same boilerplate -- Grid/MaterialGrid/Acquisition saved to disk, an engine
    object and its forward run -- so it lives here once. All geometry arguments are in CELLS; dx
    converts them. fp64 throughout: these tests assert round-off-level symmetries.

    A subclass names the engine: it defines ``_solver(pde, grid, materials, pml, cpml_plus_extra,
    dtype, engine)``, which returns the solver object for the equation key `pde`.
    """

    def __init__(self, tmp_path):
        self.dir = tmp_path

    def _solver(self, pde, grid, materials, pml, cpml_plus_extra, dtype, engine):
        raise NotImplementedError('EMTinyCase is the shared half: use the TinyCase of the engine under test')

    def run(self, pde, shape, src_cell, rec_cells, comp="Ez", dx=0.03, nt=140,
            pml_width=0, pml_faces=(), eps_r=3.2, eps_r2=None, interface_k=None,
            dtype="float64", extra_dfd=None, engine=None, wavelet_cycles=18.0):
        d = self.dir
        # time step: 0.4 of the 3-D Courant limit dx / (c0 sqrt(3)) of the vacuum speed
        dt = 0.4 * dx / (C0 * np.sqrt(3))
        sp = (dx, dx, dx)
        Grid(shape=shape, spacing=sp, nt=nt, dt=dt).save(str(d / "g.npz"), overwrite=True)
        eps = np.full(shape, eps_r * EPS0)
        if interface_k is not None:
            eps[:, :, interface_k:] = (eps_r2 if eps_r2 else 9.0) * EPS0
        MaterialGrid(eps, np.full(shape, MU0), np.zeros(shape), spacing=sp
                     ).save(str(d / "m.npz"), overwrite=True)
        wav = ricker(nt, dt, cycles=wavelet_cycles)
        Acq = AcquisitionPhysicalSpace
        Acq(locations=[[c * dx for c in src_cell]], waveforms={comp: wav},
            dt=dt, nt=nt).save(str(d / "s.npz"), overwrite=True)
        Acq(locations=[[c * dx for c in rc] for rc in rec_cells],
            waveforms={comp: np.zeros((nt, len(rec_cells)))},
            dt=dt, nt=nt).save(str(d / "r.npz"), overwrite=True)
        kk = dict(extra_dfd or {})
        plus_extra = kk.pop('cpml_plus_extra', 1)
        pml = None
        if pml_width:
            pml = PMLParams(width=pml_width, faces=tuple(pml_faces), R_0=1e-5, power=3.0,
                            kappa_max=kk.pop('pml_kappa_max', 1.0),
                            kappa_power=kk.pop('pml_kappa_power', None),
                            a_max=kk.pop('pml_a_max', 0.0), n=kk.pop('pml_n', 1.0))
        assert not kk, f"untranslated extra_dfd keys: {sorted(kk)}"
        g_obj = Grid.load(str(d / "g.npz"))
        m_obj = MaterialGrid.load(str(d / "m.npz"))
        solver = self._solver(pde, g_obj, m_obj, pml, plus_extra, dtype, engine)
        out = solver.fwd(sparse_injections=[Acq.load(str(d / "s.npz"))],
                         sparse_extractions=[Acq.load(str(d / "r.npz"))]).sparse_extractions[0]
        return np.asarray(out.waveforms[comp], dtype=np.float64), dt
