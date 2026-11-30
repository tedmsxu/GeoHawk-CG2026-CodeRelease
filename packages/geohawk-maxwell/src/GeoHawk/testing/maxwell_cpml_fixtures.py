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
"""Shared parts of the test file ``tests/GeoHawk/simulations/test_maxwell_cpml.py``, moved here verbatim (toolbox P1-d,
TESTING-HELPERS, 2026-10-23) so that other test files can use them without importing a test
module. The test file imports them back under the same names.

Names: FACES6, _write_case.
"""
import numpy as np
from GeoHawk.testing.tinycase import MD, EPS0, MU0, ricker


FACES6 = ("x-", "x+", "y-", "y+", "z-", "z+")

# =====================================================================================
# Reverse-time tools (the two workspace builders + band save + reverse operator)
# =====================================================================================
def _write_case(d, N, NT, dt, dx, comp="Ez"):
    sp = (dx, dx, dx)
    shape = (N, N, N)
    MD.Grid(shape=shape, spacing=sp, nt=NT, dt=dt).save(str(d / "g.npz"), overwrite=True)
    MD.MaterialGrid(np.full(shape, EPS0), np.full(shape, MU0), np.zeros(shape),
                    spacing=sp).save(str(d / "m.npz"), overwrite=True)
    c0 = N // 2
    wav = ricker(NT, dt, cycles=24.0)
    Acq = MD.AcquisitionPhysicalSpace
    Acq(locations=[[c0 * dx] * 3], waveforms={comp: wav}, dt=dt, nt=NT
        ).save(str(d / "s.npz"), overwrite=True)
    return c0
