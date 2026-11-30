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

"""Gates for post-stack RTM on the 2-D TM solver (2026-08-09).

Until now poststack_rtm was only ever exercised on the 3-D solvers; asking the TM
engine for a migration died inside the CPML assembly with a shape-broadcast error,
which reads like a bug in the user's model rather than an unimplemented combination.
The TM route now runs on the 3-field TM workspace and takes its active dimensions
from that workspace instead of the hardcoded (0, 1, 2).
"""

import numpy as np
import pytest

import GeoHawk.simulations.maxwell.forward as MX
from GeoHawk.containers import WavefieldParams as WP

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
N, NT, DX, DT = 61, 200, 0.04, 6.0e-11
F0 = 200e6
PML = 10


def _case(x_d_cells=None, z_d_cells=14):
    """A synthetic zero-offset section over one point diffractor, on a TM slab."""
    shape = (N, 1, N)
    grid = MX.Grid(shape=shape, spacing=(DX,) * 3, nt=NT, dt=DT)
    mats = MX.MaterialGrid(epsilon=np.full(shape, 4 * EPS0), mu=np.full(shape, MU0),
                           sigma=np.zeros(shape), spacing=(DX,) * 3)
    v = 1.0 / np.sqrt(4 * EPS0 * MU0)
    x_d = ((N // 2) if x_d_cells is None else x_d_cells) * DX
    z_d = z_d_cells * DX
    x_tr = np.arange(N // 2) * (2 * DX)
    t = np.arange(NT) * DT
    sec = np.zeros((NT, len(x_tr)))
    for k, x in enumerate(x_tr):
        a = (np.pi * F0 * (t - 2.0 * np.hypot(x - x_d, z_d) / v)) ** 2
        sec[:, k] = (1 - 2 * a) * np.exp(-a)
    data = MX.AcquisitionPhysicalSpace(
        locations=np.stack([x_tr, np.zeros(len(x_tr)), np.zeros(len(x_tr))], axis=1),
        waveforms={"Ey": sec}, dt=DT, nt=NT)
    pml = MX.PMLParams(width=PML, faces=("x-", "x+", "z-", "z+"), R_0=1e-6, power=3.0)
    sol = MX.MaxwellDevito(grid, mats, pde_type="tm", space_order=4,
                           boundary_condition=[pml])
    return sol, data, x_d, z_d


def _migrate(sol, data, indexes=(NT,)):
    res = sol.poststack_rtm(
        sparse_injections=[data],
        wavefield_extractions=[WP(components=["Ey"], time_snapshot_indexes=list(indexes),
                                  spatial_step_interval=(1, 1, 1), storage="memory")])
    return res.wavefield_extractions[0]["Ey"]


def test_tm_poststack_focuses_at_the_diffractor():
    sol, data, x_d, z_d = _case()
    img = np.squeeze(_migrate(sol, data)[-1])          # the frame at step nt IS the image
    assert img.ndim == 2, "a TM image is a plane"
    core = np.abs(img)[PML:-PML, PML:-PML]
    ix, iz = np.unravel_index(np.argmax(core), core.shape)
    assert abs(ix * DX - x_d) < 2 * DX, f"x focus {ix*DX:.2f} vs {x_d:.2f}"
    assert abs(iz * DX - z_d) < 2 * DX, f"z focus {iz*DX:.2f} vs {z_d:.2f}"


def test_tm_poststack_image_is_mirror_symmetric():
    """A diffractor on the grid's mirror axis, recorded by a symmetric spread, must
    migrate to an image symmetric about that axis -- a structural check that needs no
    reference solution."""
    sol, data, x_d, _ = _case()
    img = np.squeeze(_migrate(sol, data)[-1])
    core = img[PML:-PML, PML:-PML]
    flip = core[::-1, :]
    rel = np.abs(core - flip).max() / np.abs(core).max()
    assert rel < 5e-3, f"TM image is not x-mirror symmetric: {rel:.2e}"


def test_movie_frame_is_earlier_than_the_image():
    """An index below nt is a migration-movie frame: it must differ from the image and
    the run must still deliver both."""
    sol, data, _, _ = _case()
    frames = _migrate(sol, data, indexes=(NT // 2, NT))
    assert frames.shape[0] == 2
    movie, image = np.squeeze(frames[0]), np.squeeze(frames[1])
    assert np.abs(movie).max() > 0 and np.abs(image).max() > 0
    assert not np.array_equal(movie, image)


def test_tm_does_not_warn_about_its_invariant_axis(recwarn):
    """The TM slab is invariant along its singleton axis: no derivative is ever taken
    across those two faces, so leaving them unclaimed is correct. Warning about it once
    per run is noise -- but a genuinely missing IN-PLANE face must still warn."""
    shape = (N, 1, N)
    grid = MX.Grid(shape=shape, spacing=(DX,) * 3, nt=20, dt=DT)
    mats = MX.MaterialGrid(epsilon=np.full(shape, 4 * EPS0), mu=np.full(shape, MU0),
                           sigma=np.zeros(shape), spacing=(DX,) * 3)

    def build(faces, pde="tm", g=grid, m=mats):
        with pytest.warns() as rec:
            import warnings
            warnings.warn("sentinel", UserWarning)      # so the block never fails empty
            MX.MaxwellDevito(g, m, pde_type=pde, space_order=4,
                             boundary_condition=[MX.PMLParams(width=PML, faces=faces,
                                                              R_0=1e-6, power=3.0)])
        return any("unclaimed" in str(r.message) for r in rec)

    assert not build(("x-", "x+", "z-", "z+")), "TM warned about its invariant axis"
    assert build(("x-", "x+", "z-")), "a genuinely unclaimed in-plane face must warn"

    n3 = 21
    g3 = MX.Grid(shape=(n3,) * 3, spacing=(DX,) * 3, nt=20, dt=DT)
    m3 = MX.MaterialGrid(epsilon=np.full((n3,) * 3, 4 * EPS0), mu=np.full((n3,) * 3, MU0),
                         sigma=np.zeros((n3,) * 3), spacing=(DX,) * 3)
    assert build(("x-", "x+", "z-", "z+"), pde="cpml", g=g3, m=m3), \
        "3-D must still warn about unclaimed y faces"
