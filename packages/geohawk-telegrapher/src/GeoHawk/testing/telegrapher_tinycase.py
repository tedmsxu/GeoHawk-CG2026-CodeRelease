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

"""The tiny case of the telegrapher engine (a helper of the geohawk-telegrapher distribution; toolbox P1-e3).

The telegrapher engine solves the scalar damped electromagnetic wave equation
mu * eps * E_tt + mu * sigma * E_t - Lap(E) = S for one collocated field 'E' (no staggering). Its tiny case
is the shared half :class:`GeoHawk.testing.em_tinycase.EMTinyCase` (grid, materials and acquisitions
written to .npz and read back) with a TelegrapherDevito solver. Until toolbox P1-e3 it was a branch inside
the Maxwell helper (GeoHawk.testing.tinycase), which made that helper need both engines.
"""
from GeoHawk.testing.em_tinycase import EMTinyCase

#: The equation key of the telegrapher (the engine's PDE_TYPES value), as the tests write it.
TELEGRAPHER_KEY = "telegrapher_equation_damp_BC"


class TelegrapherTinyCase(EMTinyCase):
    """``run(TELEGRAPHER_KEY, shape, src_cell, rec_cells, comp='E', ...)`` returns (traces, dt), as the Maxwell
    TinyCase does. The solver is TelegrapherDevito with a 4th-order stencil in space; `cpml_plus_extra` and
    `engine` do not apply to this engine and are ignored."""

    def _solver(self, pde, grid, materials, pml, cpml_plus_extra, dtype, engine):
        if pde != TELEGRAPHER_KEY:
            raise KeyError(f"{pde!r}: the telegrapher's tiny case runs {TELEGRAPHER_KEY!r} only")
        from GeoHawk.simulations.telegrapher.forward import TelegrapherDevito
        return TelegrapherDevito(grid=grid, materials=materials, space_order=4, pml=pml, dtype=dtype)
