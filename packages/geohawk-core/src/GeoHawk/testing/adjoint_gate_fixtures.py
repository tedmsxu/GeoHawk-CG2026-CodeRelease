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
"""Shared parts of the test file ``tests/GeoHawk/simulations/test_adjoint_gate.py``, moved here verbatim (toolbox P1-d,
TESTING-HELPERS, 2026-10-23) so that other test files can use them without importing a test
module. The test file imports them back under the same names.

Names: ENGINES, ENGINE_OF, EPS0, MU0, _CSUM4, _acoustic, _acoustic_vd, _acoustic_vd_force, _acoustic_vd_solver, _elastic, _elastic_moment, _elastic_tti, _maxwell, _telegrapher.
"""
import numpy as np
from GeoHawk.containers import AcquisitionPhysicalSpace, Grid, PMLParams
from GeoHawk.simulations.common.engine_registry import engine_module


EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6

_CSUM4 = 7.0 / 6.0          # staggered order-4 |c_m| sum: the CFL order factor

def _acoustic(dtype):
    _mod = engine_module('acoustic', 'forward')
    AcousticDevito, MaterialGrid = _mod.AcousticDevito, _mod.MaterialGrid
    N, DX, V0, nt = 44, 5.0, 2000.0, 180
    dt = 0.35 * DX / (V0 * np.sqrt(2) * _CSUM4)
    g = Grid(shape=(N, 1, N), spacing=(DX, DX, DX), nt=nt, dt=dt)
    m = MaterialGrid(velocity=np.full((N, 1, N), V0), spacing=(DX, DX, DX))
    p = PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    obj = AcousticDevito(grid=g, materials=m, pde_type='cpml_type1', space_order=4,
                         pml=p, dtype=dtype)
    A, B = (15 * DX, 0.0, 27 * DX), (29 * DX, 0.0, 13 * DX)
    return obj, dt, nt, 'p', 'p', A, B

def _telegrapher(dtype):
    _mod = engine_module('telegrapher', 'forward')
    TelegrapherDevito, MaterialGrid = _mod.TelegrapherDevito, _mod.MaterialGrid
    N, DX, nt = 44, 0.05, 180
    v = 1.0 / np.sqrt(MU0 * EPS0 * 4.0)
    dt = 0.35 * DX / (v * np.sqrt(2))
    g = Grid(shape=(N, 1, N), spacing=(DX, DX, DX), nt=nt, dt=dt)
    m = MaterialGrid(epsilon=np.full((N, 1, N), EPS0 * 4.0), mu=np.full((N, 1, N), MU0),
                     sigma=np.zeros((N, 1, N)), spacing=(DX, DX, DX))
    p = PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    obj = TelegrapherDevito(grid=g, materials=m, pde_type='damping', space_order=4,
                            pml=p, dtype=dtype)
    A, B = (15 * DX, 0.0, 27 * DX), (29 * DX, 0.0, 13 * DX)
    return obj, dt, nt, 'E', 'E', A, B

def _elastic(dtype):
    _mod = engine_module('elastic_iso', 'forward')
    ElasticDevito, MaterialGrid = _mod.ElasticDevito, _mod.MaterialGrid
    N, DX, vp, nt = 44, 5.0, 3000.0, 180
    dt = 0.35 * DX / (vp * np.sqrt(2) * _CSUM4)
    g = Grid(shape=(N, 1, N), spacing=(DX, DX, DX), nt=nt, dt=dt)
    o = np.ones((N, 1, N))
    m = MaterialGrid(vp=vp * o, vs=1700.0 * o, rho=2200.0 * o, spacing=(DX, DX, DX))
    p = PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    obj = ElasticDevito(grid=g, materials=m, pde_type='cpml', space_order=4, pml=p, dtype=dtype)
    A, B = (15 * DX, 0.0, 27 * DX), (29 * DX, 0.0, 13 * DX)
    return obj, dt, nt, 'fz', 'vz', A, B

def _elastic_tti(dtype):
    ElasticTTIDevito = engine_module('elastic_tti', 'forward').ElasticTTIDevito
    MaterialGridTTI = engine_module('elastic_tti', 'forward_utils').MaterialGridTTI
    N, DX, vp, nt = 40, 5.0, 3000.0, 170
    dt = 0.30 * DX / (vp * np.sqrt(2) * _CSUM4)
    o = np.ones((N, 1, N))
    # WEAK anisotropy on purpose: a tilted, strongly anisotropic medium is Becache-Fauqueux-Joly
    # INADMISSIBLE and the engine refuses the PML by design (D-13). That is a PML-admissibility
    # contract, not an adjointness question -- the gate must not be entangled with it.
    m = MaterialGridTTI.from_thomsen(vp0=vp * o, vs0=1700.0 * o, rho=2200.0 * o,
                                     epsilon=0.05 * o, delta=0.03 * o, gamma=0.02 * o,
                                     theta=0.0 * o, phi=0.0 * o, spacing=(DX, DX, DX))
    g = Grid(shape=(N, 1, N), spacing=(DX, DX, DX), nt=nt, dt=dt)
    p = PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    obj = ElasticTTIDevito(grid=g, materials=m, pde_type='cpml', space_order=4,
                           pml=p, dtype=dtype)
    A, B = (14 * DX, 0.0, 25 * DX), (26 * DX, 0.0, 12 * DX)
    return obj, dt, nt, 'fz', 'vz', A, B

def _maxwell(dtype):
    _mod = engine_module('maxwell', 'forward')
    MaxwellDevito, MaterialGrid = _mod.MaxwellDevito, _mod.MaterialGrid
    N, DX, nt = 32, 0.05, 150
    v = 1.0 / np.sqrt(MU0 * EPS0 * 4.0)
    dt = 0.4 * DX / (v * np.sqrt(3))
    g = Grid(shape=(N, N, N), spacing=(DX, DX, DX), nt=nt, dt=dt)
    o = np.ones((N, N, N))
    m = MaterialGrid(epsilon=EPS0 * 4.0 * o, mu=MU0 * o, sigma=0.0 * o, spacing=(DX, DX, DX))
    p = PMLParams(width=6, faces=("x-", "x+", "y-", "y+", "z-", "z+"), R_0=1e-6, power=3.0)
    obj = MaxwellDevito(grid=g, materials=m, pde_type='cpml_type1', space_order=4,
                        pml=p, dtype=dtype)
    A, B = (11 * DX, 15 * DX, 19 * DX), (21 * DX, 17 * DX, 10 * DX)
    return obj, dt, nt, 'Ey', 'Ey', A, B

# maxwell_firedrake is deliberately ABSENT: the Firedrake column has been PAUSED since 2026-08-25
# -- not under development, not removed; what exists keeps working and its two test files keep
# running. (Stated here rather than cited: the agent notes that used to carry this decision are a
# workspace document and do not ship with the repository, so a citation to them would dangle for
# anyone who only has this clone.)
# It also could not be added as-is -- its verb takes point_sources/receivers/nt/dt
# rather than the channel API, so `_operator_pair` below does not fit it. If the column is ever
# resumed, its own operator-pair wrapper is the first step; until then five engines is the
# complete answer, not a partial one.
def _elastic_moment(dtype):
    """The elastic engine again, driven through its MOMENT-RATE channel instead of a force.

    A separate entry rather than a change to `_elastic`, because the two ask different
    questions. `(fz, vz)` is a DIAGONAL block of the field-space matrix -- force and velocity
    are the reciprocal pair of elastodynamics -- so its self-adjointness is the standard
    statement. `(Mxz, txz)` is the pair the moment channel needs, and it is self-adjoint for a
    different reason: the discrete scheme is self-adjoint with respect to the energy metric
    diag(rho_i, C^-1, 1/H_ij), which makes a stress-slot injection dual to a stress extraction
    scaled by 1/H. In a HOMOGENEOUS medium that 1/H is one global constant, so it cancels out of
    the ratio and the pair reads 1 like every other entry here.

    Which is also this entry's limit, stated so it is not mistaken for more: a homogeneous pass
    cannot distinguish the correct 1/H(x) from any other constant. The position dependence is
    what has to be measured, and it is -- on a heterogeneous medium, against the predicted
    H(B)/H(A), in `test_elastic_moment_source.py`, where computing H does not clutter the
    universal table.

    The probes sit on the tau_xz lattice (node + h/2 on both staggered axes) rather than on
    nodes. Not for adjointness -- an interpolated probe is applied to BOTH sides and cancels,
    so this gate is blind to it -- but because that is how the Jacobian's cell sources will
    address staggered legs, and a gate should exercise the geometry its caller will use."""
    _mod = engine_module('elastic_iso', 'forward')
    ElasticDevito, MaterialGrid = _mod.ElasticDevito, _mod.MaterialGrid
    N, DX, vp, nt = 44, 5.0, 3000.0, 180
    dt = 0.35 * DX / (vp * np.sqrt(2) * _CSUM4)
    g = Grid(shape=(N, 1, N), spacing=(DX, DX, DX), nt=nt, dt=dt)
    o = np.ones((N, 1, N))
    m = MaterialGrid(vp=vp * o, vs=1700.0 * o, rho=2200.0 * o, spacing=(DX, DX, DX))
    p = PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    obj = ElasticDevito(grid=g, materials=m, pde_type='cpml', space_order=4, pml=p, dtype=dtype)
    h = 0.5 * DX
    A, B = (15 * DX + h, 0.0, 27 * DX + h), (29 * DX + h, 0.0, 13 * DX + h)
    return obj, dt, nt, 'Mxz', 'txz', A, B

def _acoustic_vd_solver(dtype, rho_lo, rho_hi):
    _mod = engine_module('acoustic_vd', 'forward')
    AcousticVDDevito, MaterialGrid = _mod.AcousticVDDevito, _mod.MaterialGrid
    N, DX, V0, nt = 44, 5.0, 2000.0, 180
    dt = 0.35 * DX / (V0 * np.sqrt(2) * _CSUM4)
    g = Grid(shape=(N, 1, N), spacing=(DX, DX, DX), nt=nt, dt=dt)
    rho = np.full((N, 1, N), rho_lo)
    rho[:, :, N // 2:] = rho_hi
    m = MaterialGrid(velocity=np.full((N, 1, N), V0), density=rho, spacing=(DX, DX, DX))
    p = PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    obj = AcousticVDDevito(grid=g, materials=m, pde_type='cpml_type2', space_order=4,
                           pml=p, dtype=dtype)
    A, B = (15 * DX, 0.0, 27 * DX), (29 * DX, 0.0, 13 * DX)
    return obj, dt, nt, A, B

def _acoustic_vd(dtype):
    """The variable-density acoustic column through its PRESSURE channel, HOMOGENEOUS -- as
    every other entry in this table is.

    The fixture is homogeneous for a measured reason, not for convenience. A 'p'-in/'p'-out
    pair is self-reciprocal only in the ENERGY metric: on a heterogeneous medium the two arms
    differ by the exact diagonal kappa(B)/kappa(A), measured here to 1e-15 (0.750, 0.640 and
    0.480 on three media that separate a density explanation from a bulk-modulus one). That
    is physics, not a defect, and it is gated in test_acoustic_vd_adjoint.py where the factor
    can be STATED. Putting a heterogeneous medium here instead would only force this table's
    uniform instrument to carry an engine-specific expected_ratio."""
    obj, dt, nt, A, B = _acoustic_vd_solver(dtype, 2000.0, 2000.0)
    return obj, dt, nt, 'p', 'p', A, B

def _acoustic_vd_force(dtype):
    """The same engine through its OTHER channel -- a body force into the velocity row, read
    back on a velocity -- and on a HETEROGENEOUS density, which this pair tolerates.

    Measured: ratio 1.0 to 1e-15 with rho stepping 1800 -> 2400 across the model. The
    buoyancy that scales the injection cancels against the density weight of the velocity
    row's energy metric, so this pair is self-reciprocal in the plain metric while the
    pressure pair above is not. Keeping it heterogeneous means this table exercises the
    staggered buoyancy on both arms, which is the coefficient the column exists for."""
    obj, dt, nt, A, B = _acoustic_vd_solver(dtype, 1800.0, 2400.0)
    return obj, dt, nt, 'fz', 'vz', A, B

#: Toolbox P1-e: the engine folder(s) each entry of ENGINES runs (engine registry names): this file's
#: conformance mark set. The test files hand it to GeoHawk.testing.conformance, so a case whose engine is not
#: installed is skipped by name; the engine loads in the builders above are that enumeration, not a dependency.
ENGINE_OF = {'acoustic': 'acoustic', 'acoustic_vd': 'acoustic_vd', 'acoustic_vd_force': 'acoustic_vd',
             'telegrapher': 'telegrapher', 'elastic': 'elastic_iso', 'elastic_moment': 'elastic_iso',
             'elastic_tti': 'elastic_tti', 'maxwell': 'maxwell'}

ENGINES = {
    "acoustic":    _acoustic,
    "acoustic_vd": _acoustic_vd,
    "acoustic_vd_force": _acoustic_vd_force,
    "telegrapher": _telegrapher,
    "elastic":     _elastic,
    "elastic_moment": _elastic_moment,
    "elastic_tti": _elastic_tti,
    "maxwell":     _maxwell,
}
