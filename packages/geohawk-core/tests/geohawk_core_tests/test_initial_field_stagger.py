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

"""STAGGER-COORDS-FIX (2026-10-20): the plane-wave pre-load samples each field at ITS OWN position.

Physics. On a staggered (Yee) grid the field components are stored at different points of the
cell: a component staggered along x lives at x = (i + 1/2) dx, half a cell from the node i dx.
``devito_utils.initial_field`` writes amp * cos(k . x) into a field before the time loop starts;
for that to be the intended plane wave, x must be the field's own position. If a staggered field
is sampled at the nodes instead, its phase is off by k_x dx / 2 per staggered axis, and the E/H
pair of a 'plane_wave' seed is no longer a mode of the scheme.

The bug. Devito returns ``field.staggered`` as 0/1 flags aligned with ``field.dimensions`` (time
included), e.g. (0, 1, 1) for TimeFunction(staggered=(x, z)) -- not the Dimension objects. The old
helper tested ``d in set(field.staggered)``, False for every axis, so no shift was ever applied.

These checks call ``initial_field`` directly on Devito functions, so they cost no time march.
Expected on base a93bd60: every case with a staggered SPACE axis is RED; NODE / None are green.
"""
from types import SimpleNamespace

import numpy as np
import pytest

devito = pytest.importorskip("devito", reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")
from devito import CELL, NODE, Grid as DGrid, TimeFunction            # noqa: E402

from GeoHawk.simulations.devito_utils import initial_field             # noqa: E402

DX = (0.05, 0.07, 0.03)          # distinct spacings: a shift put on the wrong axis is visible


def _host_grid(dt=1e-11):
    """The two attributes initial_field reads from GeoHawk's Grid: spacing (3-D frame) and dt."""
    return SimpleNamespace(spacing=DX, dt=dt)


def _make(ndim, stag_key):
    """A Devito TimeFunction with the named staggering, plus the expected half-cell flags per
    space axis (what the field's own position is, written independently of Devito's encoding)."""
    shape = (9, 7, 5)[:ndim]
    spacing = tuple(DX[a] for a in ((0, 2) if ndim == 2 else (0, 1, 2)))
    g = DGrid(shape=shape, extent=tuple((n - 1) * h for n, h in zip(shape, spacing)))
    d = g.dimensions
    table = {
        'None': (None, (0,) * ndim),
        'NODE': (NODE, (0,) * ndim),
        'CELL': (CELL, (1,) * ndim),
        'x': (d[0], (1,) + (0,) * (ndim - 1)),
        'last': (d[-1], (0,) * (ndim - 1) + (1,)),
        'x,last': ((d[0], d[-1]), (1,) + (0,) * (ndim - 2) + (1,)),
    }
    if ndim == 3:
        table['y,z'] = ((d[1], d[2]), (0, 1, 1))
    stag, expect = table[stag_key]
    f = TimeFunction(name='f', grid=g, time_order=1, space_order=2, dtype=np.float64, staggered=stag)
    return f, expect


_CASES = [(2, k) for k in ('None', 'NODE', 'CELL', 'x', 'last', 'x,last')] + \
         [(3, k) for k in ('None', 'NODE', 'CELL', 'x', 'last', 'x,last', 'y,z')]


@pytest.mark.parametrize("ndim,stag_key", _CASES, ids=[f"{n}d-{k}" for n, k in _CASES])
def test_seed_sits_on_the_fields_own_staggered_positions(ndim, stag_key):
    """The seeded cosine equals amp*cos(k.x + phase) with x shifted by 0.5*dx on EXACTLY the
    field's staggered space axes (none for NODE/None, all for CELL)."""
    f, expect = _make(ndim, stag_key)
    active = (0, 2) if ndim == 2 else (0, 1, 2)
    k3 = np.array([0.9, 1.3, 2.1]) * np.pi / np.array(DX) / 4.0     # k_a dx_a/2 = 0.35..0.8 rad
    amp, phase = 1.7, 0.3
    initial_field({'f': f}, _host_grid(),
                  {'initial_field': {'component': 'f', 'k': tuple(k3), 'amplitude': amp,
                                     'phase': phase}},
                  np.float64, active_dims=active)
    axes = [(np.arange(n) + 0.5 * s) * DX[a] for n, s, a in zip(f.grid.shape, expect, active)]
    X = np.meshgrid(*axes, indexing='ij')
    want = amp * np.cos(sum(k3[a] * X[j] for j, a in enumerate(active)) + phase)
    got = np.asarray(f.data[0], dtype=np.float64)
    assert np.abs(got).max() > 0.5 * amp, "nothing was seeded"
    err = float(np.abs(got - want).max()) / amp
    print(f"\n{ndim}-D staggered={stag_key}: flags {tuple(f.staggered)}, max rel err {err:.2e}")
    assert err < 1e-13, (
        f"staggered={stag_key} (Devito flags {tuple(f.staggered)}): the seed is not on the field's "
        f"own positions, max rel error {err:.3e}; expected half-cell shift per axis {expect}.")


def test_plane_wave_partner_is_sampled_half_a_cell_off():
    """kind='plane_wave' seeds E at the node and its partner H at the H position. TM Yee cell:
    Ey on the node, Hz staggered along x. The partner must read
    (amp/eta) * cos(k_x (i + 1/2) dx + omega dt / 2); on base it reads the node value instead."""
    g = DGrid(shape=(10, 6), extent=(9 * DX[0], 5 * DX[2]))
    x, z = g.dimensions
    Ey = TimeFunction(name='Ey', grid=g, time_order=1, space_order=2, dtype=np.float64, staggered=NODE)
    Hz = TimeFunction(name='Hz', grid=g, time_order=1, space_order=2, dtype=np.float64, staggered=x)
    kx = 2.0 * np.pi / (8.0 * DX[0])
    amp, eta, omega, dt = 2.5, 376.73, 3.0e9, 1e-11
    initial_field({'Ey': Ey, 'Hz': Hz}, _host_grid(dt),
                  {'initial_field': {'component': 'Ey', 'partner': 'Hz', 'kind': 'plane_wave',
                                     'k': (kx, 0.0, 0.0), 'amplitude': amp, 'omega': omega,
                                     'eta': eta}},
                  np.float64, active_dims=(0, 2))
    xi = np.arange(10)[:, None] * DX[0] * np.ones((1, 6))
    want_E = amp * np.cos(kx * xi)
    want_H = amp / eta * np.cos(kx * (xi + 0.5 * DX[0]) + 0.5 * omega * dt)
    node_H = amp / eta * np.cos(kx * xi + 0.5 * omega * dt)      # what the bug wrote
    gotE, gotH = np.asarray(Ey.data[0]), np.asarray(Hz.data[0])
    eE = float(np.abs(gotE - want_E).max()) / amp
    eH = float(np.abs(gotH - want_H).max()) / (amp / eta)
    sep = float(np.abs(want_H - node_H).max()) / (amp / eta)     # the gate's resolution
    print(f"\nE err {eE:.2e}; H err {eH:.2e}; node-vs-staggered separation {sep:.2e}")
    assert sep > 0.1, "fixture cannot tell the two positions apart"
    assert eE < 1e-13, f"E seed off its node positions: {eE:.3e}"
    assert eH < 1e-13, (
        f"partner Hz is not sampled half a cell off along x: max rel error {eH:.3e} "
        f"(the unshifted node sampling differs by {sep:.3e}).")
