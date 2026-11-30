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
"""Register the shared public pytest plugin once, including nested package test roots."""


def pytest_configure(config):
    from GeoHawk.testing import pytest_plugin as plugin

    manager = config.pluginmanager
    name = 'GeoHawk.testing.pytest_plugin'
    registered = manager.get_plugin(name)
    if registered is not None and registered is not plugin:
        raise RuntimeError('GeoHawk public pytest plugin name is bound to a different module object')
    if not manager.is_registered(plugin):
        manager.register(plugin, name=name)
