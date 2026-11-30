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

"""A Maxwell station is sampled at the coordinate you give (MX-STAGGER, user ruling 2026-10-12).

Each Yee component lives half a cell off the nodes along the axes it is staggered on (Ex along x, Hx
along y and z, ...). Devito places a sparse point by treating a field's samples as if they sat on the
nodes, so until MX-STAGGER a station written at P on component C acted at P + s(C), half a cell further
along each staggered axis of C. Now every Maxwell station is registered at its physical position
(devito_utils.stagger_coordinate_shift, the elastic engine's mechanism).

THE MEASUREMENT (spec MAXWELL_STATION_STAGGER.md, Q2). A mirror pair of receivers around a source that
sits on a symmetry centre must read mirror-image traces. For a magnetic component the image is ODD
(Hx ~ dEz/dy changes sign under y -> -y), so the pair must satisfy a(t) + b(t) = 0. Readings before the
change (base 3b68251, evidence_MXSTAGGER/logs/q2_base_3b68251.log): 3-D Hx pair at c +- 6 cells,
peak ratio 1.595 and a one-cell arrival difference; 2-D TM Hz pair at +-5 cells, ratio 1.259. After:
exact to round-off. The electric controls (Ez in 3-D, the node-located Ey in 2-D TM) were symmetric
before and stay so.
"""
import numpy as np
import pytest

from GeoHawk.simulations.maxwell import forward as MD
from GeoHawk.testing.three_d_guard import cluster_only_marker

_cluster_only = cluster_only_marker()
EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
C0 = 1.0 / np.sqrt(EPS0 * MU0)
EXACT = 1e-12


def _ricker(nt, dt, cycles=6.0):
    f0 = 0.25 / (cycles * dt)
    t = np.arange(nt) * dt
    a = (np.pi * f0 * (t - 1.0 / f0)) ** 2
    return ((1 - 2 * a) * np.exp(-a)).reshape(-1, 1)


def _run(shape, pde, src_comp, src_cell, recs, nt=90, dx=0.03, pml=6):
    active = [i for i, s in enumerate(shape) if s > 1]
    dt = 0.4 * dx / (C0 * np.sqrt(len(active)))
    sp = (dx, dx, dx)
    g = MD.Grid(shape=shape, spacing=sp, nt=nt, dt=dt)
    m = MD.MaterialGrid(epsilon=3.2 * EPS0, mu=MU0, sigma=0.0, spacing=sp, shape=shape)
    faces = tuple(f"{'xyz'[a]}{s}" for a in active for s in '-+')
    eng = MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                           pml=MD.PMLParams(width=pml, faces=faces, R_0=1e-5, power=3.0), dtype='float64')
    Acq = MD.AcquisitionPhysicalSpace
    src = Acq(locations=[[c * dx for c in src_cell]], waveforms={src_comp: _ricker(nt, dt)}, dt=dt, nt=nt)
    out = {}
    for comp, cells in recs.items():
        rec = Acq(locations=[[c * dx for c in rc] for rc in cells],
                  waveforms={comp: np.zeros((nt, len(cells)))}, dt=dt, nt=nt)
        r = eng.fwd(sparse_injections=[src], sparse_extractions=[rec]).sparse_extractions[0]
        out[comp] = np.asarray(r.waveforms[comp], dtype=np.float64)
    return out


def _odd(tr):
    return float(np.abs(tr[:, 0] + tr[:, 1]).max() / np.abs(tr).max())


def _even(tr):
    return float(np.abs(tr[:, 0] - tr[:, 1]).max() / np.abs(tr).max())


@_cluster_only
def test_3d_magnetic_mirror_pair_is_exact():
    """Ez source at the centre node; Hx receivers at (c, c-6, c) and (c, c+6, c) must be exact odd images.
    Before MX-STAGGER the pair sat at 5.5 and 6.5 cells (peak ratio 1.595). Control: Ez at the same points."""
    N = 21
    c = N // 2
    pts = [(c, c - 6, c), (c, c + 6, c)]
    o = _run((N, N, N), 'cpml_type2', 'Ez', (c, c, c), {'Hx': pts, 'Ez': pts})
    print(f"\nREADINGS stagger 3-D: Hx odd-mirror {_odd(o['Hx']):.3e}  Ez even-mirror {_even(o['Ez']):.3e}")
    assert _even(o['Ez']) < EXACT
    assert _odd(o['Hx']) < EXACT


def test_tm_magnetic_mirror_pair_is_exact():
    """2-D TM: Ey source at the centre node; Hz receivers at +-5 cells along x must be exact odd images.
    Before MX-STAGGER the pair sat at +5.5 / -4.5 cells (ratio 1.259). Control: the node-located Ey."""
    N = 21
    c = N // 2
    pts = [(c + 5, 0, c), (c - 5, 0, c)]
    o = _run((N, 1, N), 'tm_cpml_type2', 'Ey', (c, 0, c), {'Hz': pts, 'Ey': pts})
    print(f"\nREADINGS stagger TM: Hz odd-mirror {_odd(o['Hz']):.3e}  Ey even-mirror {_even(o['Ey']):.3e}")
    assert _even(o['Ey']) < EXACT
    assert _odd(o['Hz']) < EXACT


def test_a_station_closer_than_half_a_cell_to_node_zero_on_a_staggered_axis_is_refused():
    """Ex is staggered along x: its first sample is half a cell in. A station between node 0 and that sample
    would be shifted below the grid, where Devito injects nothing; it is refused by name. A node-located
    component (the 2-D TM Ey) at node 0 is not refused by this rule."""
    shape, dx, nt = (11, 1, 11), 0.03, 4
    dt = 0.4 * dx / (C0 * np.sqrt(2))
    g = MD.Grid(shape=shape, spacing=(dx,) * 3, nt=nt, dt=dt)
    m = MD.MaterialGrid(epsilon=EPS0, mu=MU0, sigma=0.0, spacing=(dx,) * 3, shape=shape)
    eng = MD.MaxwellDevito(grid=g, materials=m, pde_type='tm_cpml_type2', space_order=2,
                           boundary_condition=[MD.PMLParams(width=0, faces=())])
    Acq = MD.AcquisitionPhysicalSpace
    bad = Acq(locations=[[0.2 * dx, 0.0, 5 * dx]], waveforms={'Hz': np.zeros((nt, 1))}, dt=dt, nt=nt)
    with pytest.raises(ValueError, match="less than half a cell"):
        eng._padded_acq(bad)
    ok = Acq(locations=[[0.0, 0.0, 5 * dx]], waveforms={'Ey': np.zeros((nt, 1))}, dt=dt, nt=nt)
    eng._padded_acq(ok)
