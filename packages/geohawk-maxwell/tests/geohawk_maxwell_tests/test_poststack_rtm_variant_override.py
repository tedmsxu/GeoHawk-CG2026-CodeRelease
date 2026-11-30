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

"""poststack_rtm can be told which CPML storage generation to migrate on.

Why this exists.  The post-stack migration is mechanically a forward march (the zero-offset
section is time-reversed and injected), so it is the one reverse-time verb that can run on the
single-slot 'type3' workspace without touching any path that reads a previous time level.  But
'type3' is deliberately not a registered pde_type (no forward executor exists; registering it
would hand a caller a double-buffer forward and a single-slot reverse workspace, half engaged),
so until this change the ONLY way to migrate on type3 was the private propagator function.  The
public verb now takes an explicit ``cpml_variant`` override; ``None`` keeps the pde_type's own
generation, so every existing caller is unchanged.

What these checks do NOT do: march.  Three active axes belong on the cluster (user order
2026-09-04), and the wiring can be read without a time loop: the builder is replaced, on the
test side, by a stand-in that records what it was asked for and then refuses to continue.  The
bitwise gate for the migrated IMAGE (type3 vs type2, glacier conditions) is a separate,
cluster-marked file.

No knob was added to the library for this; the stand-in is a test-side monkeypatch.
"""
import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0

import GeoHawk.simulations.maxwell.forward_propagators as MP
import GeoHawk.simulations.maxwell.poststack_rtm as MP_poststack_rtm
from GeoHawk.containers import AcquisitionPhysicalSpace, Grid, PMLParams, WavefieldParams
from GeoHawk.simulations.maxwell.forward import MaterialGrid, MaxwellDevito

_N, _NT, _DX = 8, 6, 0.1


class _Refusal(RuntimeError):
    """Raised by the stand-in builder: the test has seen what it needs, nothing may march."""


def _solver():
    shape = (_N,) * 3
    grid = Grid(shape=shape, spacing=(_DX,) * 3, nt=_NT, dt=1e-11)
    mats = MaterialGrid(np.full(shape, epsilon_0, np.float32), np.full(shape, mu_0, np.float32),
                        np.zeros(shape, np.float32), spacing=(_DX,) * 3)
    pml = PMLParams(width=2, R_0=1e-5, power=2.5, kappa_max=7.0, kappa_power=2.5, a_max=1e9,
                    n=1.0, faces=("x-", "x+", "y-", "y+", "z-", "z+"))
    return MaxwellDevito(grid, mats, pde_type="cpml_type2", space_order=2, pml=pml, dtype="float32")


def _section():
    c = _N // 2 * _DX
    return AcquisitionPhysicalSpace(locations=[[c, c, c]],
                                    waveforms={"Ey": np.zeros((_NT, 1), np.float32)}, dt=1e-11, nt=_NT)


def _image_request():
    return [WavefieldParams(components=["Ey"], time_snapshot_indexes=[_NT],
                            spatial_step_interval=(1, 1, 1), storage="memory")]


def _capture_variant(monkeypatch):
    """Stand-in for the workspace builder AS SEEN BY the propagator (patched where it is looked up,
    not where it is defined: the propagator imported the name at module load)."""
    seen = {}

    def stand_in(dFD, grid, materials, sim_dtype, variant="type0"):
        seen["variant"] = variant
        raise _Refusal("captured; refusing to build a workspace in a wiring test")

    monkeypatch.setattr(MP, "build_maxwell_cpml_workspace", stand_in)
    monkeypatch.setattr(MP_poststack_rtm, "build_maxwell_cpml_workspace", stand_in)
    return seen


def test_an_explicit_type3_override_reaches_the_builder(monkeypatch):
    seen = _capture_variant(monkeypatch)
    with pytest.raises(_Refusal):
        _solver().poststack_rtm(sparse_injections=[_section()],
                                wavefield_extractions=_image_request(), cpml_variant="type3")
    assert seen.get("variant") == "type3", seen


def test_no_override_keeps_the_pde_types_own_generation(monkeypatch):
    """Every existing caller passes nothing: the generation must stay the pde_type's own
    ('type1' for cpml_type2 -- the slab-psi reverse-time family), not silently become type3.

    The fixture names cpml_type2 EXPLICITLY, so item 18's alias flip does not reach it: that is
    the point of an explicit name, and it is why this assertion still reads 'type1'."""
    seen = _capture_variant(monkeypatch)
    sol = _solver()
    with pytest.raises(_Refusal):
        sol.poststack_rtm(sparse_injections=[_section()], wavefield_extractions=_image_request())
    assert seen.get("variant") == sol._variant == "type1", (seen, sol._variant)


def test_an_unknown_generation_is_refused_before_anything_is_built():
    """The real builder guards the name in its first statement; the override must not add a
    second, looser gate in front of it."""
    with pytest.raises(ValueError, match="unknown"):
        _solver().poststack_rtm(sparse_injections=[_section()],
                                wavefield_extractions=_image_request(), cpml_variant="type9")
