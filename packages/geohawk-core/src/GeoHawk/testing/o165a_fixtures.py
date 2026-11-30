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

"""Fixtures for the O165-A gates (test_per_node_injection_o165a.py): four small 2-D engines on a smooth
+-25 % heterogeneous medium (32 x 32 cells + a 6-cell absorbing layer, float64, 120 steps), a Ricker point
source and four receivers. ``run(engine, case)`` returns the receiver traces. Cases: 'on' = source and
receivers exactly on nodes; 'near' = source at node - eps (eps = 3e-12 cells, O154's rounding class, still
< 1e-9); 'off' = source 0.37 / 0.61 cell off in x / z, receivers 0.4 cell off in z.

A cross-engine helper (toolbox P1-e3): each engine is loaded through the engine registry only when a test
case of that engine runs, and ENGINE_OF below tells the conformance marks which engine each entry needs,
so in an installation without one engine exactly its cases are skipped. (The elastic gates of the test
file build their own engine; the unused 'elastic_force' entry was removed with this table.)"""
import numpy as np
from GeoHawk.simulations.common.engine_registry import engine_module

DX = 2.0 ** -4
N, W, NT = 32, 6, 120
SP = (DX,) * 3
#: The engine (engine registry name) each name accepted by ``engine(name)`` runs: this file's conformance mark
#: set. The test file hands it to GeoHawk.testing.conformance, so each engine loaded below belongs to test cases
#: that are skipped by name when that engine is not installed: one case per engine, not a dependency of this helper.
ENGINE_OF = {'acoustic': 'acoustic', 'acoustic_vd_force': 'acoustic_vd', 'telegrapher': 'telegrapher',
             'maxwell': 'maxwell'}
FACES = ("x-", "x+", "z-", "z+")
EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
zz = np.arange(N)[None, None, :]; xx = np.arange(N)[:, None, None]
H = (1 + 0.25 * np.sin(2 * np.pi * zz / 11.0) * np.cos(2 * np.pi * xx / 13.0)) * np.ones((N, 1, N))   # smooth +-25 %


def ricker(nt, dt, f0):
    t = np.arange(nt) * dt; a = (np.pi * f0 * (t - 1.2 / f0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def engine(name):
    o = np.ones((N, 1, N))
    if name == 'acoustic':
        M = engine_module('acoustic', 'forward')
        dt = 0.3 * DX / (2600.0 * np.sqrt(2) * 1.5)
        e = M.AcousticDevito(grid=M.Grid(shape=(N, 1, N), spacing=SP, nt=NT, dt=dt),
                             materials=M.MaterialGrid(velocity=2000.0 * H, spacing=SP), pde_type='cpml_type1',
                             space_order=4, pml=M.PMLParams(width=W, faces=FACES, R_0=1e-6, power=3.0), dtype='float64')
        return M, e, dt, 2000.0 / (6 * DX), 'p', 'p'
    if name == 'acoustic_vd_force':
        M = engine_module('acoustic_vd', 'forward')
        dt = 0.3 * DX / (1900.0 * np.sqrt(2) * 7 / 6)
        e = M.AcousticVDDevito(grid=M.Grid(shape=(N, 1, N), spacing=SP, nt=NT, dt=dt),
                               materials=M.MaterialGrid(velocity=1500.0 * H, density=1000.0 * H[::-1], spacing=SP),
                               pde_type='cpml_type2', space_order=4,
                               pml=M.PMLParams(width=W, faces=FACES, R_0=1e-6, power=3.0), dtype='float64')
        return M, e, dt, 1500.0 / (6 * DX), 'fz', 'p'
    if name == 'telegrapher':
        M = engine_module('telegrapher', 'forward')
        c = 1.0 / np.sqrt(MU0 * EPS0 * 4.0)
        dt = 0.3 * DX / (c * 1.3 * np.sqrt(2) * 7 / 6)
        e = M.TelegrapherDevito(grid=M.Grid(shape=(N, 1, N), spacing=SP, nt=NT, dt=dt),
                                materials=M.MaterialGrid(epsilon=EPS0 * 4.0 / H ** 2, mu=MU0 * o, sigma=1e-3 * H, spacing=SP),
                                pde_type='damping', space_order=4,
                                pml=M.PMLParams(width=W, faces=FACES, R_0=1e-6, power=3.0), dtype='float64')
        return M, e, dt, c / (6 * DX), 'E', 'E'
    if name == 'maxwell':
        M = engine_module('maxwell', 'forward')
        c = 1.0 / np.sqrt(MU0 * EPS0 * 4.0)
        dt = 0.4 * DX / (c * 1.3 * np.sqrt(2) * 7 / 6)
        e = M.MaxwellDevito(grid=M.Grid(shape=(N, 1, N), spacing=SP, nt=NT, dt=dt),
                            materials=M.MaterialGrid(epsilon=EPS0 * 4.0 / H ** 2, mu=MU0 * o, sigma=1e-3 * H, spacing=SP),
                            pde_type='tm_cpml_type1', space_order=4,
                            pml=M.PMLParams(width=W, faces=FACES, R_0=1e-6, power=3.0), dtype='float64')
        return M, e, dt, c / (6 * DX), 'Ey', 'Ey'
    raise KeyError(name)


SRC = {'on': (14.0, 15.0), 'near': (14.0 - 3e-12, 15.0), 'off': (14.37, 15.61)}
RECZ = {'on': 20.0, 'near': 20.0, 'off': 20.4}


def run(name, case):
    M, e, dt, f0, sc, rc = engine(name)
    from GeoHawk.containers import AcquisitionPhysicalSpace
    sx, sz = SRC[case]
    src = AcquisitionPhysicalSpace(locations=[[sx * DX, 0.0, sz * DX]], waveforms={sc: ricker(NT, dt, f0)[:, None]},
                                   dt=dt, nt=NT)
    xs = [8.0, 14.0, 20.0, 26.0]
    rz = RECZ[case] + (0.5 if rc == 'vz' else 0.0)       # vz sits half a cell up in z
    rec = AcquisitionPhysicalSpace(locations=[[x * DX, 0.0, rz * DX] for x in xs],
                                   waveforms={rc: np.zeros((NT, len(xs)))}, dt=dt, nt=NT)
    res = e.forward_propagation(sparse_injections=[src], sparse_extractions=[rec])
    return np.asarray(res.sparse_extractions[0].waveforms[rc], np.float64)




_LIBRARY_DEFAULT = None


def mode(name):
    """Switch the injection hook (gates and strikes only): 'pernode' = the LIBRARY'S OWN setting as found (O165-A,
    s * w_k * m_k, unless a strike has flipped it -- so a strike on the library default reaches every gate);
    'o154' = one material value per point (the behaviour before O165-A); 'corner' = Devito's own base-corner read
    (pos_only), the red twin of gate 4. ``restore()`` puts back the setting found on the first call."""
    import GeoHawk.simulations.devito_utils as DU
    global _LIBRARY_DEFAULT
    if _LIBRARY_DEFAULT is None:
        _LIBRARY_DEFAULT = (DU._NODE_SAMPLING, DU._PER_NODE_MATERIAL)
    DU._NODE_SAMPLING, DU._PER_NODE_MATERIAL = {'pernode': _LIBRARY_DEFAULT, 'o154': (True, False),
                                                'corner': (False, True)}[name]


def restore():
    """Put the hook switches back to the values found before the first ``mode`` call (not to a hard-coded value)."""
    import GeoHawk.simulations.devito_utils as DU
    if _LIBRARY_DEFAULT is not None:
        DU._NODE_SAMPLING, DU._PER_NODE_MATERIAL = _LIBRARY_DEFAULT


# Explicit pytest plugin for child O165 probes; ordinary fixture imports do not register hooks.
import os
import sys
import types

import pytest

SHIFT = float(os.environ.get('O165_SHIFT', '0.4'))
WHO = os.environ.get('O165_WHO', 'both')
AX = {'x': 0, 'z': 2}[os.environ.get('O165_AXIS', 'z')]
MOVED = {'src': 0, 'rec': 0}


def _wrap(cls, dx):
    def make(*a, **k):
        acq = cls(*a, **k)
        wav = getattr(acq, 'waveforms', {}) or {}
        is_rec = all(not np.any(np.asarray(v)) for v in wav.values() if hasattr(v, '__len__'))
        kind = 'rec' if is_rec else 'src'
        if WHO in ('both', kind):
            loc = np.array(acq.locations, dtype=np.float64)
            loc[:, AX] += SHIFT * dx
            acq.locations = loc
            MOVED[kind] += 1
        return acq
    return make


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(session, config, items):
    done = set()
    for it in items:
        m = it.module
        if id(m) in done:
            continue
        done.add(id(m))
        dx = float(getattr(m, 'DX'))
        _patch(m, dx)
        # Since toolbox P1-d (2026-10-23) a test module's builders (_acq, _engine, ...) may live in a GeoHawk.testing
        # module and be imported back by name; they build their acquisitions from THAT module's globals, so the same
        # replacement is made there too (once per module). Measured: without this the telegrapher gate moved nothing.
        for v in list(vars(m).values()):
            home = getattr(v, '__module__', None) if isinstance(v, types.FunctionType) else None
            h = sys.modules.get(home) if home and home.startswith('GeoHawk.testing.') else None
            if h is not None and id(h) not in done:
                done.add(id(h))
                _patch(h, dx)


def _patch(m, dx):
    """Replace the acquisition class seen by the code of namespace `m` (directly or through its AV alias)."""
    if hasattr(m, 'AcquisitionPhysicalSpace'):
        m.AcquisitionPhysicalSpace = _wrap(m.AcquisitionPhysicalSpace, dx)
    if hasattr(m, 'AV') and hasattr(m.AV, 'AcquisitionPhysicalSpace'):
        m.AV = _AcquisitionProxy(m.AV, _wrap(m.AV.AcquisitionPhysicalSpace, dx))


class _AcquisitionProxy:
    """Stands in for a module: AcquisitionPhysicalSpace is the wrapped class, every other name is read from the
    original object when it is used. Reading on use, not copying dir() up front, keeps every name of an object
    that cannot list its names in advance -- a lazy engine-module handle (GeoHawk.testing.conformance) lists only
    its own attributes (toolbox P1-e2 review L3; fixed in P1-e3)."""

    def __init__(self, original, acquisition):
        self._original = original
        self.AcquisitionPhysicalSpace = acquisition

    def __getattr__(self, name):                         # only called for names not set in __init__
        return getattr(self._original, name)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    before = dict(MOVED)
    yield
    moved = {k: MOVED[k] - before[k] for k in MOVED}
    print(f"\n[O165 plugin] {item.nodeid}: shift {SHIFT} cells on axis {AX}, who={WHO}, moved {moved}")


def pytest_sessionfinish(session, exitstatus):
    print(f"\n[O165 plugin] session total moved {MOVED} (shift {SHIFT}, axis {AX}, who {WHO})")

    # The parent gate verifies the actual loaded plugin and all library portions, not just the
    # command-line spelling. Only paths needed for this isolation check are reported.
    import json
    from pathlib import Path
    import GeoHawk
    import GeoHawk.containers
    print("[O165 provenance] " + json.dumps({
        "plugin": str(Path(__file__).resolve()),
        "cwd": str(Path.cwd().resolve()),
        "pythonpath": os.environ.get("PYTHONPATH", ""),
        "core_origin": str(Path(GeoHawk.containers.__file__).resolve()),
        "has_location": GeoHawk.__spec__.has_location,
        "loader_kind": type(GeoHawk.__spec__.loader).__name__,
        "portions": [str(Path(p).resolve()) for p in GeoHawk.__path__],
    }, sort_keys=True))
