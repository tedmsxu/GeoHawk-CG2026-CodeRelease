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

"""O165-A gate 3 helper: the reviewer's source-side Taylor probe (rv03, recheck_reviewer_dropbox57/
O165Bv2_20261010_0740/probe/probe_src.py), as functions.

WHAT IT MEASURES. A point source between grid nodes is shared among the nodes around it. If the time Jacobian
J is the derivative of the forward F, then changing the ground at ONE of those nodes by d * h gives

    e2(d) = max | F(m + d h) - F(m) - d J h |  ~  d^2,

so halving d divides e2 by 4. If J misses how the source's own strength depends on the ground at that node, e2
only halves (ratio 2, slope 1). The existing Taylor gates of the columns keep their perturbation away from the
source and cannot see this; the probe perturbs each source-weighted node ALONE, plus a blob centred on the source.

A cross-engine helper (toolbox P1-e3): the three columns' engines and time Jacobians are loaded through the
engine registry only when that column's case runs; ENGINE_OF names the engine of each column for the
conformance marks of the test file, so a column whose engine is absent is skipped by name.
"""
import numpy as np
from GeoHawk.simulations.common.engine_registry import engine_module

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
N = 24
DELTAS = [0.16 / 2 ** k for k in range(4)]
#: The engine (engine registry name) of each column ``ratios`` accepts: this file's conformance mark set.
ENGINE_OF = {'acoustic': 'acoustic', 'maxwell': 'maxwell', 'telegrapher': 'telegrapher'}


def _setup(col, pcol):
    from GeoHawk.containers import Grid, PMLParams
    pml = PMLParams(width=6, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    if col == 'acoustic':
        DX, NT, V0 = 5.0, 90, 2000.0
        DT = 0.30 * DX / (V0 * 1.12 * np.sqrt(2) * 1.5); F0 = 120.0
        zz = np.arange(N)[None, None, :]; xx = np.arange(N)[:, None, None]
        VEL = V0 * (1 + 0.06 * np.sin(2 * np.pi * zz / 17) * np.cos(2 * np.pi * xx / 13)) * np.ones((N, 1, N))
        VEL[0], VEL[-1], VEL[:, :, 0], VEL[:, :, -1] = V0 * 1.12, V0 * 1.12, V0 * 1.12, V0 * 1.12

        def engine(v):
            _mod = engine_module('acoustic', 'forward')
            AcousticDevito, MaterialGrid = _mod.AcousticDevito, _mod.MaterialGrid
            return AcousticDevito(grid=Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT),
                                  materials=MaterialGrid(velocity=v, spacing=(DX,) * 3), pde_type='cpml_type1',
                                  space_order=4, pml=pml, dtype='float64')
        return dict(DX=DX, NT=NT, DT=DT, F0=F0, comp='p', E0=lambda: engine(VEL),
                    F=lambda h, d: engine(np.sqrt(VEL ** 2 + d * h)), scale=float(np.mean(VEL ** 2)), sign=-1.0,
                    kw={}, src0=(8.0, 8.0), rec=[(5, 3), (11, 3), (17, 3)])
    if col == 'maxwell':
        DX, NT, F0 = 0.05, 200, 2.4e8
        V0 = 1 / np.sqrt(MU0 * EPS0 * 4.0); DT = 0.4 * DX / (V0 * np.sqrt(2) * (7 / 6))
        rng = np.random.default_rng(0); f = rng.standard_normal((N, N))
        for _ in range(6):
            f = 0.25 * (np.roll(f, 1, 0) + np.roll(f, -1, 0) + np.roll(f, 1, 1) + np.roll(f, -1, 1))
        f = (f / np.abs(f).max()).reshape(N, 1, N); o = np.ones((N, 1, N))
        MAT = {'eps': EPS0 * 4.0 * (o + 0.25 * f), 'sig': 3e-3 * o, 'mu': MU0 * (o + 0.15 * np.roll(f, 3, axis=0))}

        def engine(m):
            _mod = engine_module('maxwell', 'forward')
            MaxwellDevito, MaterialGrid = _mod.MaxwellDevito, _mod.MaterialGrid
            return MaxwellDevito(grid=Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT),
                                 materials=MaterialGrid(epsilon=m['eps'], mu=m['mu'], sigma=m['sig'], spacing=(DX,) * 3),
                                 pde_type='tm_cpml_type1', space_order=4, pml=pml, dtype='float64')

        def F(h, d):
            m = dict(MAT); m[pcol] = MAT[pcol] + d * h
            return engine(m)
        maxwell_components = engine_module('maxwell', 'jacobian_frequency').maxwell_components
        comp = maxwell_components(engine(MAT))[0][0]
        return dict(DX=DX, NT=NT, DT=DT, F0=F0, comp=comp, E0=lambda: engine(MAT), F=F,
                    scale=float(np.mean(MAT[pcol])), sign=1.0, kw={'model_parameters': (pcol,)},
                    src0=(12.0, 7.0), rec=[(17, 17), (17, 7), (7, 17)])
    if col == 'telegrapher':
        DX, NT, F0 = 0.05, 90, 2.0e8
        DT = 0.35 * DX / ((1.0 / np.sqrt(MU0 * EPS0 * 4.0)) * np.sqrt(2) * (7.0 / 6.0))
        i = (np.arange(N)[:, None] / (N - 1.0)) * np.ones((1, N)); k = (np.arange(N)[None, :] / (N - 1.0)) * np.ones((N, 1))
        EPS = (EPS0 * 4.0 * (1.0 + 0.50 * i)).reshape(N, 1, N); SIG = (2.0e-3 * (1.0 + 2.0 * k)).reshape(N, 1, N)
        MU = np.full((N, 1, N), MU0)

        def engine(e, s):
            _mod = engine_module('telegrapher', 'forward')
            TelegrapherDevito, MaterialGrid = _mod.TelegrapherDevito, _mod.MaterialGrid
            return TelegrapherDevito(grid=Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT),
                                     materials=MaterialGrid(epsilon=e, mu=MU, sigma=s, spacing=(DX,) * 3),
                                     pde_type='damping', space_order=4, pml=pml, dtype='float64')
        return dict(DX=DX, NT=NT, DT=DT, F0=F0, comp='E', E0=lambda: engine(EPS, SIG),
                    F=lambda h, d: engine(EPS + d * h / MU, SIG), scale=float(np.mean(MU * EPS)), sign=1.0,
                    kw={'data_component': 'E'}, src0=(8.0, 8.0), rec=[(17, 17), (17, 7), (7, 17)])
    raise KeyError(col)


def ratios(col, fx, fz, pcol=None):
    """{direction: last adjacent e2 ratio} for a source at src0 + (fx, fz) cells, plus the dot-test misfit."""
    from GeoHawk.containers import AcquisitionPhysicalSpace as A
    # The time-domain Jacobian module of the column, loaded through the engine registry. Only the three
    # columns _setup builds are listed (toolbox P1-e3): the acoustic_vd / elastic / elastic_vti rows of the
    # table this replaces could only end in _setup's KeyError a line later, after importing an engine no
    # case uses; any other name now raises that KeyError here, before any import.
    M = {'acoustic': lambda: engine_module('acoustic', 'jacobian_time'),
         'maxwell': lambda: engine_module('maxwell', 'jacobian_time'),
         'telegrapher': lambda: engine_module('telegrapher', 'jacobian_time')}[col]()
    S = _setup(col, pcol)
    DX, NT, DT, comp = S['DX'], S['NT'], S['DT'], S['comp']
    t = np.arange(NT) * DT; a = (np.pi * S['F0'] * (t - 1.2 / S['F0'])) ** 2
    wav = ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)
    sx, sz = S['src0'][0] + fx, S['src0'][1] + fz
    s = A(locations=[[sx * DX, 0.0, sz * DX]], waveforms={comp: wav}, dt=DT, nt=NT)
    r = A(locations=[[p * DX, 0.0, q * DX] for p, q in S['rec']], waveforms={comp: np.zeros((NT, len(S['rec'])))},
          dt=DT, nt=NT)
    J = M.build_time_jacobian(S['E0'](), s, r, stride=1, **S['kw'])

    def trace(e):
        res = e.forward_propagation(sparse_injections=[s], sparse_extractions=[r])
        return np.asarray(res.sparse_extractions[0].waveforms[comp], np.float64)
    ix, iy, iz = J.keep
    d0 = trace(S['E0']())
    nodes = sorted({(int(np.floor(sx)) + p, int(np.floor(sz)) + q) for p in (0, 1) for q in (0, 1)})
    ii, kk = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
    blob = np.exp(-(((ii - sx) ** 2 + (kk - sz) ** 2) / (2 * 1.5 ** 2)))
    blob[blob < 1e-3] = 0; blob[0] = blob[-1] = 0; blob[:, 0] = blob[:, -1] = 0
    dirs = {f'node{n}': n for n in nodes}
    dirs['blob'] = None
    out = {}
    for name, n in dirs.items():
        g = blob if n is None else np.zeros((N, N))
        if n is not None:
            g[n] = 1.0
        h = S['sign'] * 0.05 * S['scale'] * g.reshape(N, 1, N)
        dm = h[np.ix_(ix, iy, iz)][None]
        if J.n_param > 1:
            dm = np.concatenate([dm, np.zeros((J.n_param - 1,) + dm.shape[1:])])
        L = np.asarray(J.apply_fwd(dm))[0]
        e2 = [float(np.abs(trace(S['F'](h, d)) - d0 - d * L).max()) for d in DELTAS]
        out[name] = e2[-2] / e2[-1]
    return out
