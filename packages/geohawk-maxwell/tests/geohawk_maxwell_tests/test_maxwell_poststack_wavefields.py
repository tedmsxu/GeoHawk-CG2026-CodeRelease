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

"""Post-stack RTM wavefield outputs (2026-07-15): the migration can emit the wavefield at ANY
propagation step, as full volumes (WavefieldParams) or 2D slices
(WavefieldSliceParams), in RAM (storage='memory') or on disk (storage='disk_stream').

The load-bearing invariant is IMAGE == SNAPSHOT @ nt: the migrated image is, by definition, the frame
at propagation step nt, so a memory snapshot recorded there must be bit-identical to res.image. The
other gates pin early-stop (< nt), super-run (> nt), memory==disk, and slice==volume-slice. fp64 on
the GPU backend is bit-deterministic here (single injection point -> no atomic contention).
"""
import os
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD, EPS0, MU0, ricker

FACES6 = ("x-", "x+", "y-", "y+", "z-", "z+")

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _solver_and_data(pde="cpml"):
    N, NT, dx = 21, 90, 0.03
    c0v = 1.0 / np.sqrt(EPS0 * MU0)
    dt = 0.4 * dx / (c0v * np.sqrt(3))
    shape = (N, N, N)
    g = MD.Grid(shape=shape, spacing=(dx,) * 3, nt=NT, dt=dt)
    m = MD.MaterialGrid(epsilon=np.full(shape, 3.2 * EPS0), mu=np.full(shape, MU0),
                        sigma=np.zeros(shape), spacing=(dx,) * 3)
    solver = MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                              pml=MD.PMLParams(width=6, faces=FACES6, R_0=1e-5, power=3.0),
                              dtype="float64")
    c = N // 2
    Acq = MD.AcquisitionPhysicalSpace
    data = Acq(locations=[[c * dx, c * dx, 2 * dx]],
               waveforms={"Ey": ricker(NT, dt, cycles=24.0)}, dt=dt, nt=NT)
    return solver, data, NT


def _W(times, storage, directory=None):
    return MD.WavefieldParams(
        components=["Ey"], time_snapshot_indexes=times, spatial_step_interval=(1, 1, 1),
        storage=storage, directory=directory)


@_cluster_only
def test_image_is_the_frame_at_nt():
    """THE gate (verb form): the image = the entry frame at step nt, and it is invariant to
    what else the entry requests (a superset request returns the identical nt frame)."""
    solver, data, NT = _solver_and_data()
    img = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W([NT], "memory")]
                               ).wavefield_extractions[0]["Ey"]
    both = solver.poststack_rtm(sparse_injections=[data],
                                wavefield_extractions=[_W([NT - 10, NT], "memory")]
                                ).wavefield_extractions[0]["Ey"]
    assert img.shape[0] == 1 and both.shape[0] == 2
    assert np.array_equal(img[0], both[1]), "the nt frame must not depend on the request set"


@_cluster_only
def test_early_stop_frame_matches_full_run():
    """A snapshot at K < nt is identical whether the run stops at K or continues to nt (causality)."""
    solver, data, NT = _solver_and_data()
    K = NT - 10
    early = solver.poststack_rtm(sparse_injections=[data],
                                 wavefield_extractions=[_W([K], "memory")]
                                 ).wavefield_extractions[0]["Ey"][0]      # runs only to K
    full = solver.poststack_rtm(sparse_injections=[data],
                                wavefield_extractions=[_W([K, NT], "memory")]
                                ).wavefield_extractions[0]["Ey"][0]       # runs to nt
    assert np.array_equal(early, full)


@_cluster_only
def test_super_run_keeps_image_at_nt():
    """A snapshot beyond nt keeps res.image at step nt and still yields the late (de-focused) frame."""
    solver, data, NT = _solver_and_data()
    ref = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W([NT], "memory")]
                               ).wavefield_extractions[0]["Ey"][0]
    r = solver.poststack_rtm(sparse_injections=[data],
                             wavefield_extractions=[_W([NT, NT + 20], "memory")]
                             ).wavefield_extractions[0]["Ey"]
    assert np.array_equal(r[0], ref), "image must stay the step-nt frame under super-run"
    assert r.shape[0] == 2 and np.all(np.isfinite(r[1]))


@_cluster_only
def test_memory_equals_disk(tmp_path):
    """storage='memory' arrays are bit-identical to the storage='disk_stream' memmaps."""
    solver, data, NT = _solver_and_data()
    mem = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W([NT - 5, NT], "memory")]
                               ).wavefield_extractions[0]["Ey"]
    d = str(tmp_path / "wf")
    solver.poststack_rtm(sparse_injections=[data],
                         wavefield_extractions=[_W([NT - 5, NT], "disk_stream", directory=d)])
    disk = np.load(os.path.join(d, "wavefield_Ey.npy"))
    assert np.array_equal(mem, disk)


@_cluster_only
def test_slice_matches_full_volume():
    """A recorded 2D slice equals that slice of the full-volume snapshot at the same step."""
    solver, data, NT = _solver_and_data()
    vol = solver.poststack_rtm(sparse_injections=[data],
                               wavefield_extractions=[_W([NT], "memory")]
                               ).wavefield_extractions[0]["Ey"][0]       # padded (Nx,Ny,Nz)
    ymid = vol.shape[1] // 2
    S = MD.WavefieldSliceParams(
        components=["Ey"], time_snapshot_indexes=[NT], spatial_slice_indexes={"y": [ymid]},
        spatial_step_interval=(1, 1, 1), storage="memory")
    sl = solver.poststack_rtm(sparse_injections=[data],
                              slice_extractions=[S]).slice_extractions[0][("Ey", "y", ymid)][0]
    assert np.array_equal(sl, vol[:, ymid, :])


def test_nothing_requested_raises():
    """No extraction entries -> the verb has nothing to produce -> loud error."""
    solver, data, NT = _solver_and_data()
    with pytest.raises(ValueError, match="produces nothing"):
        solver.poststack_rtm(sparse_injections=[data])
