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

"""Shared fixtures for the Maxwell engine's regression tests (a helper of the geohawk-maxwell distribution:
it needs the Maxwell engine and no other; toolbox P1-e3).

These are MINIATURIZED versions of the workspace QC experiments (test_devito_*QC folders):
small grids, CPU, float64. The workspace QCs remain the deep validation; these exist so that
`pytest tests/` catches a regression the moment it is introduced -- every one of the four bugs
found on 2026-07-12/13 (CPML '+'-face asymmetry, missing 2D-TM z-boundary, float32 coordinates,
the lossy half-cell material shift) had been latent for months precisely because no symmetry or
analytic check ran routinely.

Devito compiles one C kernel per Operator (~10-30 s the first time, then disk-cached), so the
suite is slow on a cold cache and fast afterwards.
"""
import os

# The backend was selected by tests/conftest.py (pytest_configure), which runs before this module
# is imported -- the only moment DEVITO_LANGUAGE can still take effect. Reading it here is purely
# informational. See tests/conftest.py for why torch forces the CPU fallback.
DEVITO_BACKEND = os.environ.get("DEVITO_LANGUAGE", "openmp")

import numpy as np
import pytest
from GeoHawk.simulations.common.engine_registry import engine_module, is_installed
# The engine-free half (grid, materials, acquisitions on disk; constants; the wavelet), from geohawk-core. The
# constants and the wavelet are re-exported: the Maxwell tests import them from here.
from GeoHawk.testing.em_tinycase import C0, EPS0, MU0, EMTinyCase, ricker  # noqa: F401

# The Maxwell engine's forward module, through the engine registry (toolbox P1-e). Without devito, or without
# the Maxwell engine, importing this helper raises pytest's module-level skip, so every test module that
# imports it is skipped at collection. (Until toolbox P1-e2, tests/GeoHawk/simulations/conftest.py imported this
# helper at its top, and a run of that folder then stopped while loading the conftest, pytest exit code 1; since
# P1-e2 the conftest imports it inside the `tiny` fixture.) With maxwell/forward.py present but broken, the real
# import error is raised (measured: exit code 4), where the old pytest.importorskip reported it as "needs devito".
pytest.importorskip("devito", reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")
if not is_installed("maxwell", "forward"):
    pytest.skip("needs the Maxwell engine (geohawk-maxwell)", allow_module_level=True)
MD = engine_module("maxwell", "forward")

# old solver-key -> new pde_type (the hard-switched constructor enum). The telegrapher moved to
# its OWN engine (TelegrapherDevito) 2026-07-15, so it is NOT a MaxwellDevito pde_type; its tiny case is
# GeoHawk.testing.telegrapher_tinycase.TelegrapherTinyCase (toolbox P1-e3: a helper of the telegrapher's
# own distribution, so that this Maxwell helper needs no second engine).
PDE_MAP = {"maxwell_equations_CPML_type1": "cpml",
           "maxwell_equations_CPML_type0": "cpml_type0",
           "maxwell_equations_CPML_TM_mode": "tm",
           "maxwell_equations_lossy": "lossy",
           "maxwell_equations_without_BC": "no_bc"}


class TinyCase(EMTinyCase):
    """The tiny case of the Maxwell engine: :class:`GeoHawk.testing.em_tinycase.EMTinyCase` (grid, materials and
    acquisitions written to .npz and read back) with a MaxwellDevito solver. `pde` is one of the PDE_MAP keys;
    `engine` (optional) is a module whose MaxwellDevito is used instead of MD's (e.g. a deliberately broken copy, used to show that a test can fail)."""

    def _solver(self, pde, grid, materials, pml, cpml_plus_extra, dtype, engine):
        if pde not in PDE_MAP:
            raise KeyError(f"{pde!r} is not a Maxwell equation key {sorted(PDE_MAP)}; the telegrapher's tiny case "
                             "is GeoHawk.testing.telegrapher_tinycase.TelegrapherTinyCase")
        cls = (engine or MD).MaxwellDevito
        return cls(grid=grid, materials=materials, pde_type=PDE_MAP[pde], space_order=4,
                   pml=pml, cpml_plus_extra=cpml_plus_extra, dtype=dtype)


@pytest.fixture
def tiny(tmp_path):
    """The same small Maxwell experiment, registered only by tests that need its engine.

    Keeping this fixture with its existing helper prevents the common session plugin from requiring
    Maxwell in releases whose selected tests use other engines (toolbox P2, test dependency isolation).
    """
    return TinyCase(tmp_path)
