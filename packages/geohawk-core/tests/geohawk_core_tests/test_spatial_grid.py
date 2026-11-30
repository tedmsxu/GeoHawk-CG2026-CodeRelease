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

"""Gates for the SpatialGrid / Grid split (2026-08-07).

SpatialGrid is the schema of things that occupy space without marching in time
(a migration image volume); Grid adds the REQUIRED time axis. The gates below pin
the two properties that make the split safe: Grid's constructor signature is
unchanged, and Grid still refuses to exist without nt/dt.
"""

import numpy as np
import pytest

from GeoHawk.containers import SpatialGrid, Grid


def test_grid_signature_is_unchanged():
    """Positional Grid(shape, spacing, nt, dt) must still work: origin is kw_only
    in the base precisely so inheriting it cannot shift nt/dt."""
    g = Grid((10, 1, 12), (1.0, 1.0, 0.5), 100, 1e-3)
    assert (g.shape, g.spacing, g.nt, g.dt) == ((10, 1, 12), (1.0, 1.0, 0.5), 100, 1e-3)
    assert g.origin == (0.0, 0.0, 0.0)
    g2 = Grid(shape=(4, 1, 4), spacing=(1.0,) * 3, nt=5, dt=1e-3, origin=(1.0, 2.0, 3.0))
    assert g2.origin == (1.0, 2.0, 3.0)


def test_grid_still_requires_a_real_time_axis():
    """The whole point of the split: a spatial-only object must NOT be a Grid with
    invented nt/dt -- Grid keeps demanding them."""
    with pytest.raises(TypeError, match="nt"):
        Grid(shape=(5, 1, 5), spacing=(1.0,) * 3)


def test_grid_is_a_spatial_grid():
    assert isinstance(Grid((5, 1, 5), (1.0,) * 3, 10, 1e-3), SpatialGrid)


def test_spatial_grid_needs_no_time_axis():
    sg = SpatialGrid(shape=(201, 1, 121), spacing=(0.1, 0.1, 0.05))
    assert sg.origin == (0.0, 0.0, 0.0)
    assert not hasattr(sg, "dt")


def test_geometry_helpers():
    sg = SpatialGrid(shape=(5, 1, 3), spacing=(0.5, 0.5, 2.0), origin=(1.0, 0.0, -1.0))
    assert sg.extent == (2.0, 0.0, 4.0)                  # node-based: (n-1)*spacing
    ax, ay, az = sg.axes()
    np.testing.assert_allclose(ax, [1.0, 1.5, 2.0, 2.5, 3.0])
    np.testing.assert_allclose(ay, [0.0])
    np.testing.assert_allclose(az, [-1.0, 1.0, 3.0])
    assert all(a.dtype == np.float64 for a in (ax, ay, az))


def test_fields_are_normalized_and_validated():
    sg = SpatialGrid(shape=np.array([4, 1, 6]), spacing=[0.25, 0.25, 0.5])
    assert sg.shape == (4, 1, 6) and all(isinstance(n, int) for n in sg.shape)
    assert sg.spacing == (0.25, 0.25, 0.5)
    with pytest.raises(ValueError, match="3 entries"):
        SpatialGrid(shape=(4, 6), spacing=(0.25, 0.5))
    with pytest.raises(ValueError, match=">= 1"):
        SpatialGrid(shape=(0, 1, 6), spacing=(0.25, 0.25, 0.5))
    with pytest.raises(ValueError, match="> 0"):
        SpatialGrid(shape=(4, 1, 6), spacing=(0.25, 0.0, 0.5))
    # the validation is INHERITED, so Grid is guarded too
    with pytest.raises(ValueError, match="> 0"):
        Grid(shape=(4, 1, 6), spacing=(0.25, -1.0, 0.5), nt=10, dt=1e-3)
