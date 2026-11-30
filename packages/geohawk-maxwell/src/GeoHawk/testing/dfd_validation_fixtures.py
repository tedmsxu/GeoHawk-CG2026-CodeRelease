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
"""Shared parts of the test file ``tests/GeoHawk/simulations/test_dfd_validation.py``, moved here verbatim (toolbox P1-d,
TESTING-HELPERS, 2026-10-23) so that other test files can use them without importing a test
module. The test file imports them back under the same names.

Names: _gm.
"""
import numpy as np
from GeoHawk.testing.tinycase import MD, EPS0, MU0


def _gm():
    g = MD.Grid(shape=(6, 6, 6), spacing=(0.03,) * 3, nt=10, dt=1e-11)
    m = MD.MaterialGrid(np.full((6,) * 3, EPS0), np.full((6,) * 3, MU0),
                        np.zeros((6,) * 3), spacing=(0.03,) * 3)
    return g, m
