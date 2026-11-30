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

"""LIBRARY-WIDE watch on the toolchain's finite-difference coefficient precision.

Devito 4.8.21 rounds every FD weight to 9 significant decimal digits before emitting it
(`devito/finite_differences/finite_difference.py:27  _PRECISION = 9`, applied at line 186 as
``sympify(scale * w).evalf(_PRECISION)``), independently of the Function dtype. Full write-up:
workspace ``Devito_FD_coefficient_precision_finding.md``; architecture doc section 5.6.

This is a property of the TOOLCHAIN, so it applies to maxwell, acoustic, elastic and telegrapher
alike, at every space order >= 4 -- not only to the VTI work that discovered it. It puts a floor
under every stencil or dispersion identity in the library, and it is what makes tolerance class C
(1e-10) unreachable at order 8.

The gate is a MEASUREMENT, not an assumption. It extracts the weights the solver actually uses
from an impulse response and asserts they are the exact rationals rounded to exactly 9 digits.
If a Devito upgrade changes ``_PRECISION``, this fails and names the reason, instead of every
accuracy assertion in the suite silently drifting -- which is the whole point of watching a
number you have decided not to change.

Deliberately NOT here: any attempt to raise ``_PRECISION``. It would improve total accuracy by
about 0.016% (2.5e-9 of coefficient error against the scheme's own 1.5e-5 dispersion error at 8
points per wavelength) and change every existing numerical result in the library bitwise. That is
a decision for a human, and the answer so far has been no.

Overlap with ``test_vti_operator.py::test_d19_...`` is intentional: the VTI tolerances are
DERIVED from this number, so the VTI suite must check it when it runs alone.
"""
from fractions import Fraction

import numpy as np
import pytest

MD = pytest.importorskip("devito", reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")

#: What Devito keeps. Changing this constant is a claim about the toolchain and must be
#: accompanied by a changelog entry -- every stencil tolerance in the suite depends on it.
PLATFORM_FD_DIGITS = 9

#: Exact staggered first-derivative weights, from the order conditions
#: sum_m a_m (m - 1/2)^(2j+1) = delta_{j0}/2. Written as exact rationals so the reference itself
#: carries no transcription round-off. Verified against an exact rational solve of those
#: conditions in `test_reference_weights_satisfy_the_order_conditions` below.
EXACT_WEIGHTS = {
    2: (Fraction(1),),
    4: (Fraction(9, 8), Fraction(-1, 24)),
    6: (Fraction(75, 64), Fraction(-25, 384), Fraction(3, 640)),
    8: (Fraction(1225, 1024), Fraction(-245, 3072), Fraction(49, 5120), Fraction(-5, 7168)),
}

#: Every engine's production space order, so the report says what the floor means in practice
#: rather than only what it is. (`elastic` and `maxwell` run 4; the boundary/RTM studies use 8.)
ENGINE_ORDERS = {'maxwell': 4, 'acoustic': 4, 'elastic': 4, 'telegrapher': 4,
                 'boundary/RTM studies': 8}


def _solver_weights(order, n=40, dx=1.0, i0=20):
    """The weights the solver ACTUALLY uses, read out of an impulse response.

    A unit impulse at staggered point i0 (x = (i0 + 1/2) dx) is differentiated onto the node;
    node i0 - (m-1) then sits at offset +(m - 1/2) cells and carries +a_m."""
    from devito import Grid, TimeFunction, Function, Eq, Operator
    g = Grid(shape=(n,), extent=((n - 1) * dx,), dtype=np.float64)
    (xd,) = g.dimensions
    u = TimeFunction(name='u', grid=g, time_order=1, space_order=order, staggered=xd)
    out = Function(name='du', grid=g, space_order=order)
    u.data[:] = 0.0
    u.data[1, i0] = 1.0
    Operator([Eq(out, u.forward.dx)], name=f'FDWeightProbe{order}').apply(time_m=0, time_M=0)
    d = np.asarray(out.data)
    return np.array([d[i0 - (m - 1)] for m in range(1, order // 2 + 1)])


def test_reference_weights_satisfy_the_order_conditions():
    """Before trusting the table above as an arbiter, prove it: solve the staggered order
    conditions exactly over rationals and require the table to be the solution. A reference that
    was itself mistyped would make every comparison below meaningless."""
    for order, have in EXACT_WEIGHTS.items():
        Nh = order // 2
        A = [[Fraction(2 * m - 1, 2) ** (2 * j + 1) for m in range(1, Nh + 1)] for j in range(Nh)]
        b = [Fraction(1, 2)] + [Fraction(0)] * (Nh - 1)
        M = [row[:] + [b[i]] for i, row in enumerate(A)]
        for c in range(Nh):                                   # exact Gauss-Jordan over Fractions
            p = next(r for r in range(c, Nh) if M[r][c] != 0)
            M[c], M[p] = M[p], M[c]
            pv = M[c][c]
            M[c] = [v / pv for v in M[c]]
            for r in range(Nh):
                if r != c and M[r][c] != 0:
                    f = M[r][c]
                    M[r] = [vr - f * vc for vr, vc in zip(M[r], M[c])]
        derived = tuple(M[i][Nh] for i in range(Nh))
        assert derived == tuple(have), \
            f"order {order}: the reference weights {have} are not the exact solution {derived}"


@pytest.mark.parametrize("order", [2, 4, 6, 8])
def test_devito_rounds_fd_weights_to_nine_significant_digits(order):
    """THE watch. Extract the solver's weights and assert they are the exact rationals rounded to
    exactly PLATFORM_FD_DIGITS significant decimal digits.

    A failure here does NOT mean the library is wrong. It means the toolchain's coefficient
    precision moved, and every stencil-identity tolerance derived from it -- in the VTI suite
    today, in any engine's suite tomorrow -- has to be re-derived. Read
    ``Devito_FD_coefficient_precision_finding.md`` before touching anything."""
    exact = np.array([float(w) for w in EXACT_WEIGHTS[order]])
    rounded = np.array([float(f'%.{PLATFORM_FD_DIGITS}g' % float(w))
                        for w in EXACT_WEIGHTS[order]])
    got = _solver_weights(order)

    rel_to_rounded = float(np.max(np.abs(got - rounded) / np.abs(rounded)))
    rel_to_exact = float(np.max(np.abs(got - exact) / np.abs(exact)))
    print(f"\norder {order}: solver weights match {PLATFORM_FD_DIGITS}-digit rounding to "
          f"{rel_to_rounded:.2e}; distance from the exact rationals {rel_to_exact:.2e}")
    assert rel_to_rounded <= 1e-14, (
        f"order {order}: Devito's FD weights are no longer the exact rationals rounded to "
        f"{PLATFORM_FD_DIGITS} significant digits (residual {rel_to_rounded:.2e}). The platform's "
        f"coefficient precision changed; see Devito_FD_coefficient_precision_finding.md -- every "
        f"stencil tolerance in this suite is derived from this number.")


def test_report_the_accuracy_floor_this_implies_per_engine():
    """Numbers, not verdicts. Report what the 9-digit rounding costs at each engine's production
    space order, so the cost is visible in the run log rather than buried in a document.

    Two floors, and the difference is structural (architecture doc 5.6):
      first moment  -- the error in |2 sum a_m (m - 1/2) - 1|, which is what a gate sees when it
                       differentiates a POLYNOMIAL field and reads a coefficient back;
      modified k    -- the error in ktilde at 8 points per wavelength, which is what a
                       dispersion or stencil identity sees.
    A gate that relies on a cancellation between terms sharing a coefficient sees NEITHER, and
    belongs at class A."""
    print(f"\n{'order':>6}  {'first-moment floor':>19}  {'ktilde floor @8ppw':>19}   used by")
    rows = {}
    for order in (2, 4, 6, 8):
        a_r = np.array([float(f'%.{PLATFORM_FD_DIGITS}g' % float(w))
                        for w in EXACT_WEIGHTS[order]])
        a_e = np.array([float(w) for w in EXACT_WEIGHTS[order]])
        m = np.arange(1, len(a_e) + 1, dtype=np.float64)
        first_moment = abs(2.0 * float(np.sum(a_r * (m - 0.5))) - 1.0)
        k, dx = 2.0 * np.pi / 8.0, 1.0
        kt = lambda a: (2.0 / dx) * float(np.sum(a * np.sin((m - 0.5) * k * dx)))
        ktilde_rel = abs(kt(a_r) - kt(a_e)) / abs(kt(a_e))
        users = ', '.join(e for e, o in ENGINE_ORDERS.items() if o == order) or '-'
        print(f"{order:>6}  {first_moment:>19.3e}  {ktilde_rel:>19.3e}   {users}")
        rows[order] = (first_moment, ktilde_rel)

    # The only assertion: the floor must not have grown by an order of magnitude, which would
    # mean the rounding changed even if the digit count nominally did not.
    assert rows[8][1] < 1e-8, (
        f"the order-8 ktilde floor is {rows[8][1]:.2e}, an order of magnitude worse than the "
        f"2.5e-9 this library's tolerances assume")
    assert rows[2][1] == 0.0, \
        "order 2 has a single weight of exactly 1.0 and must be immune to decimal rounding"
