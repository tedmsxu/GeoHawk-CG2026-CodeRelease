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

"""Backward-compatible marker for tests with three active spatial axes.

Use pytest -m three_active_axes to select these tests. The marker imposes
no execution restrictions and can be imported from all installed engines.
"""
import pytest

#: Registered in tests/conftest.py (pytest_configure). A label; no hook skips or refuses on it.
MARK_NAME = "three_active_axes"


def cluster_only_marker():
    """The marker a test carries when it advances a wavefield along three active axes.

    Kept under its historical name because the marked test files import it by this name; since
    2026-10-02 it is a label only -- see the module docstring."""
    return getattr(pytest.mark, MARK_NAME)


def carries_cluster_marker(item) -> bool:
    """True when a collected test carries the three-active-axes label."""
    return item.get_closest_marker(MARK_NAME) is not None


__all__ = ["MARK_NAME", "cluster_only_marker", "carries_cluster_marker"]
