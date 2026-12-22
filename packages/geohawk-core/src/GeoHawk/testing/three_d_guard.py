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

"""The three-active-axes LABEL for tests that advance a wavefield along x, y and z.

What this module used to be (O66, 2026-09-04 .. 2026-10-02): a run-time guard that refused every
three-dimensional march on this workstation unless it ran inside a cluster job, with a record of
what it refused, a child-interpreter installer and an exit-status gate. On 2026-10-02 the user
lifted that order ("remove the guard and allow local 3D runs at any time", O100): the workstation may run three-dimensional
work at any time. The guard, its record and its child installer are removed; the history is in
LIBRARY_CHANGELOG.md.

What stays is the one thing the marked test files import: ``cluster_only_marker()``. It now
returns a plain informational marker, ``three_active_axes``, registered by tests/conftest.py and
acted on by nothing. Its use is selection -- ``pytest -m three_active_axes`` picks the checks that
march three axes (267 at c84ee9c), which is what a runner needs to balance the heavy work across
cards -- and nothing else. The function keeps its old name so the marked files need not change; the
marker is renamed so that nothing in a test report can still read as "cluster only".

WHERE IT LIVES (toolbox plan section 7, addendum F.2 (c); P2-prep-4, 2026-10-24). This file was
tests/_three_d_guard.py, which a test could import only because tests/conftest.py puts tests/ on
sys.path. Once each distribution ships its own tests (packages/<dist>/tests/...), that folder is not
on the path of an installed distribution, and every marked test would fail to import. So it moved
into GeoHawk.testing, the shared test helpers that are installed with the library, and a test now
writes ``from GeoHawk.testing.three_d_guard import cluster_only_marker``.
"""
import pytest

#: Registered in tests/conftest.py (pytest_configure). A label; no hook skips or refuses on it.
MARK_NAME = "three_active_axes"


def cluster_only_marker():
    """The marker a test carries when it advances a wavefield along three active axes.

    Kept under its historical name because the marked test files import it by this name; since
    2026-10-02 (O100) it is a label only -- see the module docstring."""
    return getattr(pytest.mark, MARK_NAME)


def carries_cluster_marker(item) -> bool:
    """True when a collected test carries the three-active-axes label."""
    return item.get_closest_marker(MARK_NAME) is not None


__all__ = ["MARK_NAME", "cluster_only_marker", "carries_cluster_marker"]
