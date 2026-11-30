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

"""PECParams and the boundary_condition list API (2026-07-18).

Discovered while preparing the paper's absorbing-boundary figure: the RAW
staggered truncation is NOT a clean PEC box. Before O137 the zero halo pinned
tangential H on every '-' face (magnetic wall, R = +1) while the unpaired '+' H
sample left every '+' face an electric wall (R = -1), so opposite walls reflected
with OPPOSITE signs (measured mirror residuals of O(1) after one bounce). Since
O137 that sample is frozen and the raw truncation is a magnetic wall on every
face -- symmetric, but still not a PEC. PECParams(mode='conductor') paints a conductor shell on
the engine's private padded material copy, giving a true symmetric electric
wall through the validated semi-implicit conduction update.

  container/parse   validation rules of PECParams and the boundary_condition
                    list (face partition, single PML, mutual exclusion with
                    pml=, unclaimed-face warning) -- CPU, milliseconds;
  painting          shell geometry on a PML-padded grid (mixed PML+PEC faces)
                    -- constructor only, no Operator, CPU;
  solver gate       THE test this feature exists for: a centred source in an
                    odd PEC box must produce mirror-identical traces at
                    symmetric receivers to round-off, while a box with ONE raw
                    (magnetic) face demonstrably fails the same check.

Tolerances follow the house rule (healthy baseline x ~1e3): PEC pair equality
measured ~1e-15 -> gate 1e-11; the one-raw-face asymmetry measures O(1e-1)
-> demonstration floor 1e-4.
"""
import warnings

import numpy as np
import pytest
from GeoHawk.testing.conformance import engine_module_or_skip

# Where this file lives: every case here builds the Maxwell engine (MD), so the file ships with the Maxwell
# part, geohawk-maxwell (moved from geohawk-core's tests, CORE-TESTS-M0, architect ruling CLAUDE_R0_PLACEMENT
# section 20: a test goes to the lowest part that holds everything all of its cases need).
from GeoHawk.testing.tinycase import MD, EPS0, MU0, ricker

PEC_PAIR = 1e-11           # PEC box mirror pair equality (measured ~1e-15, fp64)
RAW_ASYM_FLOOR = 1e-4      # raw truncation must FAIL symmetry by at least this

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


# =====================================================================================
# Container validation (pure python)
# =====================================================================================
def test_pecparams_validation():
    p = MD.PECParams(faces=("x-", "x+"))
    assert p.mode == "conductor" and p.width is None and p.sigma == 1.0e6
    with pytest.raises(ValueError):
        MD.PECParams(faces=("x?",))
    with pytest.raises(ValueError):
        MD.PECParams(faces=("x-",), width=0)
    with pytest.raises(ValueError):
        MD.PECParams(faces=("x-",), mode="mirror")
    with pytest.raises(ValueError):
        MD.PECParams(faces=("x-",), sigma=0.0)


# =====================================================================================
# boundary_condition parsing rules (constructor level, no Operator)
# =====================================================================================
N6 = ("x-", "x+", "y-", "y+", "z-", "z+")


def _gm(shape=(24, 24, 24), dx=0.03):
    sp = (dx, dx, dx)
    dt = 0.4 * dx / (3e8 * np.sqrt(3))
    g = MD.Grid(shape=shape, spacing=sp, nt=10, dt=dt)
    m = MD.MaterialGrid(np.full(shape, 3.2 * EPS0), np.full(shape, MU0),
                        np.zeros(shape), spacing=sp)
    return g, m


def test_pecparams_lives_with_the_maxwell_engine_and_the_engine_refuses_foreign_classes():
    """O103 (user ruling 2026-10-03): PECParams is defined in maxwell/forward.py, not re-exported by
    containers; a RigidWallParams handed to Maxwell is refused with the accepted names."""
    with pytest.raises(ImportError):
        from GeoHawk.containers import PECParams as _moved  # noqa: F401
    import GeoHawk.containers as Cn
    assert not hasattr(Cn, 'PECParams') and 'PECParams' not in Cn.__all__
    assert 'PECParams' in MD.__all__ and MD.PECParams.__module__ == MD.__name__
    # The foreign boundary class comes from the variable-density acoustic engine, a separate installable part
    # (geohawk-acoustic-vd). This file ships with geohawk-maxwell (architect ruling CLAUDE_R0_PLACEMENT section 20,
    # install matrix M0), where that part may be absent: then this one case is skipped, and the reason names it.
    RigidWallParams = engine_module_or_skip('acoustic_vd', 'forward').RigidWallParams
    g, m = _gm()
    with pytest.raises(TypeError, match="PMLParams and PECParams"):
        MD.MaxwellDevito(g, m, boundary_condition=[RigidWallParams(faces=('z-',))], dtype="float64")


def test_pml_and_boundary_condition_are_mutually_exclusive():
    g, m = _gm()
    pml = MD.PMLParams(width=4, faces=N6, R_0=1e-5, power=3.0)
    with pytest.raises(ValueError, match="not both"):
        MD.MaxwellDevito(g, m, pml=pml, boundary_condition=[pml], dtype="float64")


def test_at_most_one_pmlparams_entry():
    g, m = _gm()
    a = MD.PMLParams(width=4, faces=("x-", "x+"), R_0=1e-5, power=3.0)
    b = MD.PMLParams(width=4, faces=("y-", "y+"), R_0=1e-5, power=3.0)
    with pytest.raises(ValueError, match="at most one PMLParams"):
        MD.MaxwellDevito(g, m, boundary_condition=[a, b], dtype="float64")


def test_face_claimed_twice_raises():
    g, m = _gm()
    pml = MD.PMLParams(width=4, faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                       R_0=1e-5, power=3.0)
    pec = MD.PECParams(faces=("z+",))
    with pytest.raises(ValueError, match="claimed by both"):
        MD.MaxwellDevito(g, m, boundary_condition=[pml, pec], dtype="float64")


def test_unclaimed_faces_warn():
    g, m = _gm()
    pec = MD.PECParams(faces=("x-", "x+"))
    with pytest.warns(UserWarning, match="unclaimed"):
        MD.MaxwellDevito(g, m, boundary_condition=[pec], dtype="float64")


def test_pin_mode_not_implemented():
    g, m = _gm()
    pec = MD.PECParams(faces=N6, mode="pin")
    with pytest.raises(NotImplementedError):
        MD.MaxwellDevito(g, m, boundary_condition=[pec], dtype="float64")


# =====================================================================================
# Shell painting geometry (constructor level; mixed PML + PEC faces on a padded grid)
# =====================================================================================
def test_shell_painting_on_padded_grid():
    g, m = _gm(shape=(24, 24, 24))
    pml = MD.PMLParams(width=4, faces=("z-", "z+"), R_0=1e-5, power=3.0)
    pec = MD.PECParams(faces=("x-", "x+", "y-", "y+"), width=2, sigma=1.0e6)
    solver = MD.MaxwellDevito(g, m, boundary_condition=[pml, pec],
                              space_order=4, dtype="float64")
    s = solver.materials.sigma
    # The wall grows the grid OUTWARD like the PML does (user ruling 2026-10-02): x and y
    # gain 2+2 wall cells, z gains 4+4 absorber cells, and the 24^3 model is all still there.
    assert solver.grid.shape == (28, 28, 32)
    assert s.shape == (28, 28, 32)
    assert np.all(s[:2, :, :] == 1.0e6)                  # x- wall = the ADDED cells, spans padded z
    assert np.all(s[-2:, :, :] == 1.0e6)                 # x+ wall
    assert np.all(s[:, :2, :] == 1.0e6)                  # y- wall
    assert np.all(s[:, -2:, :] == 1.0e6)                 # y+ wall
    assert np.all(s[2:-2, 2:-2, :] == 0.0)               # the whole model + z-PML unpainted
    # the caller's array is never touched (engine works on a private copy)
    assert np.all(m.sigma == 0.0)


def test_width_default_is_half_space_order():
    g, m = _gm()
    pec = MD.PECParams(faces=N6)                          # width=None
    solver = MD.MaxwellDevito(g, m, boundary_condition=[pec],
                              space_order=8, dtype="float64")
    assert solver.grid.shape == (32, 32, 32)              # 24 + 4 + 4 on every axis
    s = solver.materials.sigma
    assert np.all(s[:4, :, :] == 1.0e6) and np.all(s[4:-4, 4:-4, 4:-4] == 0.0)


def test_wall_grows_outward_and_never_consumes_model_cells():
    """User ruling 2026-10-02: a boundary condition must never take cells from the model.

    Before that date the shell was painted over the outermost model cells, so a 6-cell axis
    with a 3-cell wall on each side was REFUSED ('too few cells for a shell plus an
    interior'). Now it is legal: the grid grows to 12 and the proof that the wall took
    nothing is that the model's own (deliberately non-uniform) permittivity survives cell
    for cell inside the grown grid, and a source placed at the model's x = 0 edge lands
    3 cells in -- just past the wall, where the model edge now is."""
    shape, dx = (6, 24, 24), 0.03
    sp = (dx, dx, dx)
    dt = 0.4 * dx / (3e8 * np.sqrt(3))
    eps = 3.2 * EPS0 * (1.0 + np.arange(6) / 10.0)[:, None, None] * np.ones(shape)
    g = MD.Grid(shape=shape, spacing=sp, nt=10, dt=dt)
    m = MD.MaterialGrid(eps, np.full(shape, MU0), np.zeros(shape), spacing=sp)
    pec = MD.PECParams(faces=("x-", "x+"), width=3)
    with pytest.warns(UserWarning, match="unclaimed"):   # y/z faces deliberately left raw
        solver = MD.MaxwellDevito(g, m, boundary_condition=[pec], dtype="float64")
    assert solver.grid.shape == (12, 24, 24)
    assert np.array_equal(solver.materials.as_array('epsilon')[3:-3], eps)   # every model cell intact
    s = solver.materials.sigma
    assert np.all(s[:3, :, :] == 1.0e6) and np.all(s[-3:, :, :] == 1.0e6)
    assert np.all(s[3:-3, :, :] == 0.0)
    acq = MD.AcquisitionPhysicalSpace(locations=[[0.0, 0.3, 0.3]],
                                      waveforms={"Ez": np.zeros((10, 1))}, dt=dt, nt=10)
    a = solver._padded_acq(acq)
    assert np.allclose(a.locations[0], [3 * dx, 0.3, 0.3])      # shifted past the x- wall
    assert np.allclose(acq.locations[0], [0.0, 0.3, 0.3])       # the caller's object untouched
    assert np.array_equal(m.as_array('epsilon'), eps)           # and so is the caller's model


def test_pec_on_the_invariant_axis_of_a_2d_problem_is_refused():
    """A wall normal to the singleton axis of a 2-D TM problem would grow that axis and the
    problem would silently stop being 2-D; the size guard used to catch this, outward
    padding would not, so it is refused by name."""
    n, dx = 24, 0.03
    sp = (dx, dx, dx)
    dt = 0.4 * dx / (3e8 * np.sqrt(2))
    shape = (n, 1, n)
    g = MD.Grid(shape=shape, spacing=sp, nt=10, dt=dt)
    m = MD.MaterialGrid(np.full(shape, 3.2 * EPS0), np.full(shape, MU0),
                        np.zeros(shape), spacing=sp)
    pec = MD.PECParams(faces=("y-",), width=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="invariant"):
            MD.MaxwellDevito(g, m, pde_type="tm", boundary_condition=[pec], dtype="float64")


# =====================================================================================
# Solver-level mirror-symmetry gate (the reason this feature exists)
# =====================================================================================
def _pec_box_traces(tmp_path, boundary):
    """Centred source in an ODD box; symmetric receiver pairs along x and y."""
    N, nt, dx = 41, 450, 0.03
    c = N // 2                                            # 20 = exact centre node
    sp = (dx, dx, dx)
    dt = 0.4 * dx / ((1.0 / np.sqrt(EPS0 * MU0)) * np.sqrt(3))
    g = MD.Grid(shape=(N, N, N), spacing=sp, nt=nt, dt=dt)
    m = MD.MaterialGrid(np.full((N, N, N), 3.2 * EPS0), np.full((N, N, N), MU0),
                        np.zeros((N, N, N)), spacing=sp)
    Acq = MD.AcquisitionPhysicalSpace
    src = Acq(locations=[[c * dx] * 3], waveforms={"Ez": ricker(nt, dt, cycles=6.0)},
              dt=dt, nt=nt)
    rec_cells = [(c + 6, c, c), (c - 6, c, c), (c, c + 6, c), (c, c - 6, c)]
    rec = Acq(locations=[[i * dx, j * dx, k * dx] for i, j, k in rec_cells],
              waveforms={"Ez": np.zeros((nt, 4))}, dt=dt, nt=nt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)      # unclaimed faces (control run)
        solver = MD.MaxwellDevito(g, m, pde_type="cpml", space_order=4,
                                  boundary_condition=boundary, dtype="float64")
    out = solver.fwd(sparse_injections=[src], sparse_extractions=[rec]).sparse_extractions[0]
    return np.asarray(out.waveforms["Ez"], dtype=np.float64)


def _pair(tr, i, j):
    return float(np.abs(tr[:, i] - tr[:, j]).max() / np.abs(tr).max())


@_cluster_only
def test_pec_box_is_mirror_symmetric_and_raw_truncation_is_not(tmp_path):
    """PEC box: +x/-x and +y/-y receiver pairs identical to round-off. Control: the
    same box with its x+ face left RAW fails the +/-x check by orders of magnitude (an
    electric wall facing a magnetic one).

    The control used to be the fully raw box (no boundary spec), which failed through the
    '-'-face-PMC / '+'-face-PEC hybrid. O137 fixed exactly that (the raw truncation is a
    magnetic wall on every face), so the fully raw box is now SYMMETRIC -- recorded here as a
    reading, and asserted, because it is the fix's own signature on this fixture."""
    pec = _pec_box_traces(tmp_path, [MD.PECParams(faces=N6, width=2)])
    assert _pair(pec, 0, 1) < PEC_PAIR, f"PEC +/-x pair: {_pair(pec, 0, 1):.3e}"
    assert _pair(pec, 2, 3) < PEC_PAIR, f"PEC +/-y pair: {_pair(pec, 2, 3):.3e}"
    one_raw = _pec_box_traces(tmp_path, [MD.PECParams(faces=tuple(f for f in N6 if f != 'x+'),
                                                      width=2)])
    raw = _pec_box_traces(tmp_path, [])
    print(f"\nPEC pairs x {_pair(pec, 0, 1):.3e} y {_pair(pec, 2, 3):.3e}; x+ raw: x pair "
          f"{_pair(one_raw, 0, 1):.3e}; fully raw box: x {_pair(raw, 0, 1):.3e} y {_pair(raw, 2, 3):.3e}")
    assert _pair(one_raw, 0, 1) > RAW_ASYM_FLOOR, (
        f"a box with one raw face is unexpectedly symmetric: {_pair(one_raw, 0, 1):.3e}")
    assert _pair(raw, 0, 1) < PEC_PAIR and _pair(raw, 2, 3) < PEC_PAIR, (
        f"the fully raw box is asymmetric again ({_pair(raw, 0, 1):.3e}): the '+' faces no "
        f"longer terminate like the '-' faces (O137)")
