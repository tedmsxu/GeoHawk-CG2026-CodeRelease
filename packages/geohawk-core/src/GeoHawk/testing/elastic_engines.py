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

"""Test helpers: the elastic engine class, Born entry and gradient entry that belong to a material.

Before ENGINE-SPLIT elastic (2026-10) one engine class, ``ElasticDevito``, marched both an isotropic rock
(``MaterialGrid``: vp, vs, rho) and a VTI rock (``MaterialGridVTI``: five stiffnesses and rho), and one Born
routine and one gradient routine took either family's perturbations. Since the split each family has its
own engine class (``elastic_iso.forward.ElasticDevito``, ``elastic_vti.forward.ElasticVTIDevito``) and its
own Born and gradient entries, and each one REFUSES the other family's material by name (user ruling
2026-10-16).

Many tests build one fixture for both families (a parameter 'elastic' / 'vti', or an isotropic reference
next to a VTI run). These helpers pick the class or the entry from the material itself -- its
``ENGINE_PACKAGE`` -- so such a test keeps one code path for both families, exactly as before the split.
They add nothing else: the arguments go through unchanged. Library code never uses them; a user picks the
engine class of the material they built.
"""
# WHERE THIS FILE LIVES (architect record R0_PLACEMENT section 37 (4), 2026-10-28; package CORE-TESTS-M0). It is used by
# cross-engine test files that ship with geohawk-core (test_dimensional_scaling.py, test_injection_node_sampling_o154.py,
# test_jacobian_boundary_route_source_band_o138.py, test_force_order_b.py) as well as by the VTI tests. Until 2026-10-28 it
# belonged to geohawk-elastic-vti-inversion, so in an installation with the isotropic elastic engine but without VTI the
# ISOTROPIC cases of those core files were skipped under the name of the VTI inversion part -- a part they do not need.
# It now belongs to geohawk-core, and it imports no engine itself: each helper asks the engine registry
# (GeoHawk.simulations.common.engine_registry) for the one module the material's family needs, when the helper is
# called. If that module is not installed, the calling test case is SKIPPED with the conformance skip reason
# (GeoHawk.testing.conformance.SKIP_PREFIX) naming the missing engine module -- never an error, never a silent drop.
# In the mother repository every engine is installed, so nothing is skipped there.
import pytest

from GeoHawk.simulations.common import engine_registry
from GeoHawk.testing.conformance import SKIP_PREFIX


def _module(engine, module):
    """``GeoHawk.simulations.<engine>.<module>`` through the registry, or a skip of the calling test naming it."""
    if not engine_registry.is_installed(engine, module):
        pytest.skip(f'{SKIP_PREFIX} {engine}.{module}')
    return engine_registry.engine_module(engine, module)


def _is_vti(materials):
    return getattr(materials, 'ENGINE_PACKAGE', None) == 'elastic_vti'


def elastic_engine(**kw):
    """``ElasticVTIDevito(**kw)`` for a VTI material, ``ElasticDevito(**kw)`` otherwise."""
    if _is_vti(kw.get('materials')):
        return _module('elastic_vti', 'forward').ElasticVTIDevito(**kw)
    return _module('elastic_iso', 'forward').ElasticDevito(**kw)


def run_born_coupled(dFD, grid, materials, *args, **kw):
    """The streaming Born forward of the material's family (elastic_vti.born or elastic_iso.born)."""
    if _is_vti(materials):
        entry = _module('elastic_vti', 'born').run_born_coupled
    else:
        entry = _module('elastic_iso', 'born').run_born_coupled
    return entry(dFD, grid, materials, *args, **kw)


def run_gradient_coupled(dFD, grid, materials, *args, **kw):
    """The streaming gradient of the material's family (elastic_vti.gradient or elastic_iso.gradient)."""
    if _is_vti(materials):
        entry = _module('elastic_vti', 'gradient').run_gradient_coupled
    else:
        entry = _module('elastic_iso', 'gradient').run_gradient_coupled
    return entry(dFD, grid, materials, *args, **kw)
