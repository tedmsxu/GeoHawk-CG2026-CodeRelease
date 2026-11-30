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

"""Is the receiver EXTRACTION the transpose of a bare sparse INJECTION? (O32, 2026-09-04)

    <R u, r>  ==  <u, R^T r>

R is the library's own extraction (:func:`build_receiver_terms` -> ``rec.interpolate``); R^T is a
bare ``inject`` at the same coordinates into the same field with NO scaling of any kind. One time
level, no propagation, no material update: this is the DATA SIDE alone.

WHAT THIS GATE PROVES, AND WHAT IT DOES NOT. It proves those two operators are transposes. It
proves NOTHING about any gradient, Jacobian or imaging condition: a gradient can be wrong with
this green, and this can be red while a gradient's dot-product test is green. That is not a
weakness of either test, it is what they respectively certify -- a dot-product test certifies the
transpose of the pair as IMPLEMENTED, so two sides wrong in the same way pass it. Every adjoint in
this library that hand-builds an R^T instead of reusing the engine's channel is exposed to exactly
that, and nothing else in the suite covers it.

WHY THE HALF-CELL STAGGER IS THE VARIABLE. Devito's sparse operations treat data as
node-positioned and ignore ``staggered``, so the library subtracts
:func:`stagger_coordinate_shift` from the coordinates. That compensation must be applied to BOTH
sides or neither: applying it to one is a half-cell disagreement between the two footprints. The
elastic engine passes ``stagger_compensate=True`` on its source and receiver paths alike; a
hand-built R^T is where the two can diverge.

Arms C and D are MUST-BE-RED arms with a magnitude floor rather than a bare "non-zero": a
non-zero assertion would be satisfied by 1e-16 of rounding and would stop separating a broken
pair from a working one. C is red even with the receiver ON the lattice, and that is derivable
rather than surprising -- the stagger shift moves the injection point by half a cell whether or
not the receiver sits on the lattice, so "on lattice" removes the sub-cell offset, not the
stagger. C and D are one defect; position changes the size, not the fact.

WHAT THE GATE KEYS ON -- CONSISTENCY, NOT CORRECTNESS. Measured (2026-09-04, the mutation
pre-registered with this gate): drop the compensation from the EXTRACTION side as well, so that
NEITHER side compensates, and the residual returns to 0.000e+00 (on lattice) and 1.735e-16
(sub-cell) -- green. So this gate cannot tell you the stagger compensation is RIGHT; it tells you
the two sides AGREE. A pair that consistently ignores the stagger passes here and is still
sampling half a cell away from the physical point. That is a separate claim, checked where the
receivers are validated against their component's lattice:
:func:`check_on_component_lattice` (defined in ``elastic_iso/forward_utils.py``) is called on
``receivers.locations`` by the TIME-JACOBIAN builders (``elastic_iso/jacobian_time.py``,
``elastic_vti/jacobian_time.py``), by ``run_born_coupled`` (``elastic_iso/born.py``; sources
since O24, receivers since O71) and by ``run_gradient_coupled`` (``elastic_iso/gradient.py``;
O77, receivers against ``data_component``). Note the limit: the PLAIN FORWARD does not check receiver
positions at all, so "both sides consistently ignore the stagger" is unguarded there. Stating
this because a gate whose scope is misread gets cited for more than it shows -- and the first
version of this very paragraph pointed at the wrong file and implied coverage that does not
exist.

TWO GUARDS, each because it caught a probe that was silently dead:
  * ``dtype=np.float64`` is explicit on the Grid. Devito's Grid defaults to float32 and the
    fields inherit it; A and B then read ~2e-08, which looks like a small real defect and is
    only single precision.
  * :func:`_assert_live` fails the run if either operator returns all zeros. A first version used
    a size-1 third axis; ``spacing = extent/(shape-1)`` divided by zero, the interpolation weights
    became NaN, and ALL FOUR ARMS read 0.0 and passed. A dead probe reports four green arms.
"""
import numpy as np
import pytest
from devito import Grid as DevitoGrid, Operator
from devito.types import SparseTimeFunction, TimeFunction

from GeoHawk.simulations.devito_utils import stagger_coordinate_shift

N, DX, NT, NREC = 24, 5.0, 2, 5
#: the must-be-red floor for arms C and D -- see the rationale on the test below.
_FLOOR = 1e-3
_SEED = 5


def _grid():
    # fp64 EXPLICIT (see the module docstring); 2-D on purpose -- a size-1 axis makes devito's
    # spacing divide by zero and poisons every weight.
    return DevitoGrid(shape=(N, N), extent=((N - 1) * DX, (N - 1) * DX), dtype=np.float64)


def _staggered_field(dg, name):
    """A field staggered along the second axis -- the vz lattice."""
    return TimeFunction(name=name, grid=dg, time_order=1, space_order=4,
                        staggered=dg.dimensions[1])


def _coords(sub_cell):
    base = np.array([[8 * DX, (6 + i) * DX] for i in range(NREC)], dtype=np.float64)
    if sub_cell:
        base[:, 0] += 0.37 * DX
        base[:, 1] += 0.29 * DX
    return base


def _assert_live(arr, what):
    assert np.isfinite(arr).all(), f"{what} is not finite -- the operator is broken, not merely wrong"
    assert np.abs(arr).max() > 0, (
        f"{what} is identically zero: this probe has NO resolution and every arm would pass for "
        f"the wrong reason. Check the grid spacing and the interpolation weights.")


def _pair(comp_extract, comp_inject, sub_cell, seed=_SEED):
    """Return (<R u, r>, <u, R^T r>, normalised residual)."""
    dg = _grid()
    u = _staggered_field(dg, 'u')
    shift = stagger_coordinate_shift(u, dg, (0, 1))
    c = _coords(sub_cell)
    rng = np.random.default_rng(seed)

    rec = SparseTimeFunction(name='rec', grid=dg, npoint=NREC, nt=NT, dtype=np.float64)
    rec.coordinates.data[:] = c - shift if comp_extract else c
    ufield = rng.standard_normal((N, N))
    u.data[:] = 0.0
    u.data[1] = ufield                      # the .forward slot at t = 0
    Operator(rec.interpolate(expr=u.forward))(time_M=0)
    Ru = np.array(rec.data[0], dtype=np.float64)
    _assert_live(Ru, "R u")

    src = SparseTimeFunction(name='src', grid=dg, npoint=NREC, nt=NT, dtype=np.float64)
    src.coordinates.data[:] = c - shift if comp_inject else c
    rvec = rng.standard_normal(NREC)
    src.data[:] = 0.0
    src.data[0] = rvec
    w = _staggered_field(dg, 'w')
    w.data[:] = 0.0
    Operator(src.inject(field=w.forward, expr=src))(time_M=0)
    RTr = np.array(w.data[1], dtype=np.float64)
    _assert_live(RTr, "R^T r")

    lhs = float(np.dot(Ru, rvec))
    rhs = float(np.sum(ufield * RTr))
    den = float(np.linalg.norm(Ru) * np.linalg.norm(rvec))
    assert den > 0, "the normalising scale is zero -- the residual below would be meaningless"
    return lhs, rhs, abs(lhs - rhs) / den


@pytest.mark.parametrize("sub_cell,label", [(False, "on lattice"), (True, "sub-cell")])
def test_the_pair_is_an_exact_transpose_when_both_sides_compensate(sub_cell, label):
    """Arms A and B. Consistent compensation -> machine precision at either receiver position."""
    lhs, rhs, rel = _pair(True, True, sub_cell)
    print(f"\n[O32 both-compensated, {label}] <Ru,r> {lhs:.6e}  <u,RTr> {rhs:.6e}  rel {rel:.3e}")
    assert rel <= 1e-14, f"{label}: transpose pair broken at {rel:.3e}"

    if sub_cell:
        # The rho claim, asserted where it CAN fail. R and R^T weights are purely geometric, so a
        # "uniform vs heterogeneous rho" arm would have no path to a positive; this does.
        a = _pair(True, True, True)[0]
        b = _pair(True, True, True)[0]
        assert a == b, "the extraction is not reproducible, so the rho claim cannot be tested"


# The floor is NOT in the test id (pytest.param(..., id=...)): parametrising on it would put the
# threshold into the id, so any later change to the threshold would rename the test and show up
# in the regression table as a VANISHED plus a NEW rather than as the same gate with a different
# bound. Ids name the geometry; the bound is an implementation detail of the assertion.
@pytest.mark.parametrize("sub_cell,label,floor", [
    pytest.param(False, "on lattice", _FLOOR, id="on-lattice"),
    pytest.param(True, "sub-cell", _FLOOR, id="sub-cell"),
])
def test_a_one_sided_stagger_compensation_breaks_the_pair(sub_cell, label, floor):
    """Arms C and D -- MUST BE RED, with a magnitude floor.

    HOW THE FLOOR IS CHOSEN, because "an order of magnitude below the reading I got" is how you
    build a lottery. The clean arms sit at ~1e-16 and the broken arms at ~1e-2: fourteen orders
    of magnitude apart. The bound belongs in that gap, placed by WHAT IT MUST SEPARATE, not
    hugged against a single fixture's number. Measured across two geometries (2026-09-04):

        arm                    N = 24      N = 40
        on lattice (C)         2.508e-02   3.609e-02
        sub-cell   (D)         2.017e-01   1.521e-02

    D varies by more than a decade across geometries -- 2.017e-01 at N = 24, 1.521e-02 at
    N = 40, and no lower down to N = 128 (second read) -- and the variation is NON-MONOTONIC in
    the grid size: it tracks the receivers' SUB-CELL PHASE, not the mesh. "A bigger grid gives a
    smaller reading" is the wrong mental model, and a floor calibrated on any single geometry is
    calibrated on a single phase. A floor of 1e-2 -- one decade under D's N = 24 reading -- left
    only 1.5x of margin at N = 40 and would have turned an ordinary fixture change into a red
    that reads as "the gate lost its resolution". _FLOOR = 1e-3 sits an order of magnitude under
    the SMALLEST reading measured and thirteen orders over the clean arms, so it keeps the whole
    discrimination while surviving the geometry variation actually observed.

    DO NOT RELAX THESE FLOORS TO MAKE THE ARMS "LESS STRICT". They are not only the must-be-red
    assertion; they are also what catches a DEGENERATE FIXTURE, and that second job is invisible
    in the green arms. Measured (second read, reproduced independently 2026-09-04): a CONSTANT
    field `u` PASSES `_assert_live` -- `max|Ru| > 0` holds -- while the extraction-only arms then
    read ~2.5e-17, so it is the FLOOR, not the liveness check, that fails such a fixture.
    `_assert_live` only catches all-zero or non-finite. Relaxing the floor would silently remove
    the protection against a fixture that is non-zero but degenerate, and A and B would stay
    green throughout.

    A bare "non-zero" assertion would be satisfied by 1e-16 of rounding and would stop telling a
    broken pair from a working one at all.

    space_order does NOT enter: devito's sparse weights come from the sparse function's own
    interpolation radius, not the field's FD order, and the readings are bit-identical at
    so = 2, 4 and 8. This gate is inert to it, so it is not swept here and must not be reported
    as coverage of it.
    """
    _, _, rel = _pair(True, False, sub_cell)
    print(f"\n[O32 one-sided, {label}] rel {rel:.3e} (must be >= {floor:.0e})")
    assert rel >= floor, (
        f"{label}: a one-sided stagger compensation read {rel:.3e}, below the floor {floor:.0e}. "
        f"Either the compensation stopped mattering -- in which case this gate no longer "
        f"demonstrates it can produce a positive -- or the two sides are no longer independent.")
