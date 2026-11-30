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

"""Gates for the 2026-07-30 injection-mode contract (the mode='add'|'set' field) and the
PlaneWaveInjection wavefield_injections entry.

The mode field is the ADD-vs-SET disambiguation of the channel API: sparse injection is
additive (soft source; 'set' = hard source is future work), wavefield injection is a state
write (SET; 'add' = Born virtual source is future work), and extraction never has a mode.
These gates pin (1) the container contract (validation + npz roundtrip + legacy default),
(2) every LOUD rejection path, and (3) the PlaneWaveInjection functional path: the t=0
frame a run extracts must BE the cosine the entry described.

The checks that call a reverse-time wavefield reconstruction (boundary band, checkpoint or hybrid)
were moved unchanged to test_injection_modes_reconstruction.py on 2026-10-16, so that a release
without the reconstruction tools can still ship this file. The shared helpers stay here.
"""
import numpy as np
import pytest

from GeoHawk.containers import (
    AcquisitionPhysicalSpace as Acq,
    WavefieldParams as WF,
    PlaneWaveInjection,
)
from GeoHawk.simulations.devito_utils import (
    normalize_channel, merge_sparse_entries, apply_source_geometry, resolve_wavefield_injections)

from GeoHawk.testing.injection_modes_fixtures import (  # noqa: F401  (moved by toolbox P1-d; used by this file and its importers)
    EPS0,
    MU0)

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _acq(mode=None, nloc=1):
    return Acq(locations=[[1.0, 1.0, 1.0]] * nloc,
               waveforms={'E': np.zeros((8, nloc), np.float32)}, dt=1e-9, nt=8, mode=mode)


# ---------------------------------------------------------------- container contract
def test_mode_validation_and_roundtrip(tmp_path):
    # invalid values die at construction, on both container families
    with pytest.raises(ValueError, match="mode"):
        _acq(mode='overwrite')
    with pytest.raises(ValueError, match="mode"):
        WF(components=['E'], time_snapshot_indexes=[0], spatial_step_interval=(1, 1, 1),
           storage='memory', mode='blend')
    # npz roundtrip keeps mode; a file WITHOUT the key (legacy) loads as None
    a = _acq(mode='add')
    f = tmp_path / "a.npz"
    a.save(str(f), overwrite=True)
    assert Acq.load(str(f)).mode == 'add'
    w = WF(components=['E'], time_snapshot_indexes=[0], spatial_step_interval=(1, 1, 1),
           storage='memory', mode='set')
    fw = tmp_path / "w.npz"
    w.save(str(fw), overwrite=True)
    assert WF.load(str(fw)).mode == 'set'
    legacy = _acq()
    fl = tmp_path / "l.npz"
    legacy.save(str(fl), overwrite=True)
    assert Acq.load(str(fl)).mode is None


# ---------------------------------------------------------------- loud rejections
def test_extraction_entries_reject_mode():
    ok = _acq()
    assert normalize_channel([ok], 'sparse_extractions') == [ok]
    with pytest.raises(ValueError, match="INJECTION property"):
        normalize_channel([_acq(mode='add')], 'sparse_extractions')
    with pytest.raises(ValueError, match="INJECTION property"):
        normalize_channel([WF(components=['E'], time_snapshot_indexes=[0],
                              spatial_step_interval=(1, 1, 1), storage='memory', mode='set')],
                          'wavefield_extractions')


def test_sparse_hard_source_rejected_and_mode_uniformity():
    with pytest.raises(ValueError, match="hard source"):
        apply_source_geometry({}, _acq(mode='set'), engine='gate-test')
    # mixed modes across entries cannot share one merged run
    with pytest.raises(ValueError, match="mode"):
        merge_sparse_entries([_acq(mode='add'), _acq()], 'sparse_injections')


def test_wavefield_injection_species_and_rejections():
    pw = PlaneWaveInjection(component='E', k=(1.0, 0.0, 0.0))
    frames = WF(components=['E'], time_snapshot_indexes=[0], spatial_step_interval=(1, 1, 1),
                storage='memory')
    assert resolve_wavefield_injections([pw], engine='g') is pw
    # recorded-frame entries lost their consuming verb with the ER removal (2026-07-31)
    with pytest.raises(ValueError, match="no consuming verb"):
        resolve_wavefield_injections([frames], engine='g')
    with pytest.raises(TypeError, match="PlaneWaveInjection"):
        resolve_wavefield_injections([object()], engine='g')
    with pytest.raises(ValueError, match="fixed to 'set'"):
        PlaneWaveInjection(component='E', k=(1.0, 0.0, 0.0), mode='add')
    with pytest.raises(ValueError, match="partner"):
        PlaneWaveInjection(component='E', k=(1.0, 0.0, 0.0), kind='plane_wave')


# ---------------------------------------------------------------- functional gate
def test_plane_wave_injection_seeds_the_cosine(tmp_path):
    """fwd(wavefield_injections=[PlaneWaveInjection(...)]) must place amplitude*cos(k.x) in the
    field: the t=0 frame extracted from the SAME run equals the analytic cosine on the interior
    (the entry is the formula; extraction is the arbiter). Disk extraction -- the telegrapher
    fwd path has no in-RAM sink."""
    from GeoHawk.simulations.telegrapher.forward import TelegrapherDevito, Grid, MaterialGrid

    N, DX, NT = 32, 0.05, 4
    C = 1 / np.sqrt(EPS0 * MU0)
    DT = 0.4 * DX / (C * np.sqrt(3))
    shape, sp = (N, N, 1), (DX, DX, DX)
    grid = Grid(shape=shape, spacing=sp, nt=NT, dt=DT)
    mats = MaterialGrid(np.full(shape, EPS0, np.float64), np.full(shape, MU0, np.float64),
                        np.zeros(shape, np.float64), spacing=sp)
    L = N * DX
    kx = 2 * np.pi * 3 / L                       # domain-fitting mode
    pw = PlaneWaveInjection(component='E', k=(kx, 0.0, 0.0), amplitude=2.5)
    sol = TelegrapherDevito(grid=grid, materials=mats, pml=None, dtype='float64')
    sol.fwd(wavefield_injections=[pw],
            wavefield_extractions=[WF(components=['E'], time_snapshot_indexes=[0, NT - 1],
                                      spatial_step_interval=(1, 1, 1),
                                      directory=str(tmp_path), base_filename='pwgate',
                                      storage='disk_stream')])
    frames = np.load(tmp_path / "pwgate_E.npy")     # (2, nx, ny); single-rank file, no pml pad
    frame0 = np.squeeze(np.asarray(frames[0], np.float64))
    x = (np.arange(N) * DX)[:, None]
    expected = 2.5 * np.cos(kx * x) * np.ones((1, N))
    inner = (slice(2, -2), slice(2, -2))
    err = np.max(np.abs(frame0[inner] - expected[inner])) / 2.5
    assert err < 1e-12, f"t=0 frame != seeded cosine (rel {err:.2e})"
    # and the mode actually evolves (it is a live field, not a stuck buffer)
    frame_last = np.squeeze(np.asarray(frames[1], np.float64))
    assert np.max(np.abs(frame_last - frame0)) > 0


# ---------------------------------------------------------------- slice injection (cut 3)
@_cluster_only
def test_slice_injection_content_at_t0(tmp_path):
    """Default-fwd slice injection content gate: with NO source, SETting slice S into plane
    y=cy at step 0 makes the t=0 frame exactly S on that plane and exactly 0 elsewhere
    (extraction is the arbiter; the ER-based masked-frame twin died with the ER verb)."""
    from GeoHawk.simulations.maxwell.forward import (
        MaxwellDevito, Grid, MaterialGrid, PMLParams, WavefieldParams as WFP,
        WavefieldSliceParams as SLP)

    N, DX, NT = 40, 0.05, 8
    C = 1 / np.sqrt(EPS0 * MU0)
    DT = 0.4 * DX / (C * np.sqrt(3))
    cy = N // 2
    shape, sp = (N, N, N), (DX, DX, DX)
    grid = Grid(shape=shape, spacing=sp, nt=NT, dt=DT)
    mats = MaterialGrid(np.full(shape, 3.2 * EPS0, np.float32), np.full(shape, MU0, np.float32),
                        np.zeros(shape, np.float32), spacing=sp)
    pml_w = 8
    npad = N + 2 * pml_w
    cy_pad = cy + pml_w
    rng = np.random.default_rng(7)
    S = (rng.standard_normal((npad, npad)) *
         np.hanning(npad)[:, None] * np.hanning(npad)[None, :]).astype(np.float32)
    np.save(tmp_path / f"slc_Ey_y{cy_pad}.npy", S[None])
    slc = SLP(components=['Ey'], time_snapshot_indexes=[0], spatial_step_interval=(1, 1, 1),
              spatial_slice_indexes={'y': [cy_pad]},
              directory=str(tmp_path), base_filename='slc', storage='disk_stream')
    wf = WFP(components=['Ey'], time_snapshot_indexes=[0, NT - 1], spatial_step_interval=(1, 1, 1),
             directory=str(tmp_path), base_filename='chk', storage='disk_stream')
    solver = MaxwellDevito(grid=grid, materials=mats, pde_type='cpml_type2', space_order=4,
                           pml=PMLParams(width=pml_w, faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                                         R_0=1e-6, power=3.0), dtype='float32')
    solver.fwd(slice_injections=[slc], wavefield_extractions=[wf])
    frames = np.load(tmp_path / "chk_Ey.npy")
    f0 = frames[0]
    assert np.array_equal(f0[:, cy_pad, :], S), "the injected plane must BE the slice, bit-for-bit"
    other = np.delete(f0, cy_pad, axis=1)
    assert np.abs(other).max() == 0.0, "everything off the injected plane must stay zero at t=0"
    assert np.abs(frames[1]).max() > 0, "the plane must radiate"


def test_slice_injection_rejections():
    from GeoHawk.simulations.devito_utils import resolve_slice_injections
    from GeoHawk.containers import WavefieldSliceParams as SLP
    e = SLP(components=['Ey'], time_snapshot_indexes=[0], spatial_step_interval=(1, 1, 1),
            spatial_slice_indexes={'y': [4]}, storage='memory')
    assert resolve_slice_injections([e], engine='g', allowed=True) is e
    with pytest.raises(ValueError, match="not supported"):
        resolve_slice_injections([e], engine='g', allowed=False)
    # names the CANONICAL class, not the deprecated alias: the message this asserts
    # on is what tells a caller which type was expected, so it has to track the
    # rename (2026-08-15 (f)) rather than the alias that keeps old code importing.
    with pytest.raises(TypeError, match="WavefieldSliceParams"):
        resolve_slice_injections([object()], engine='g', allowed=True)
    with pytest.raises(ValueError, match="not\\s+implemented"):
        resolve_slice_injections(
            [SLP(components=['Ey'], time_snapshot_indexes=[0], spatial_step_interval=(1, 1, 1),
                 spatial_slice_indexes={'y': [4]}, storage='memory', mode='add')],
            engine='g', allowed=True)


@_cluster_only
def test_default_fwd_slice_injection_reset_idempotence(tmp_path):
    """DEFAULT-fwd mid-march slice injection (2026-07-31): extracting the plane y=cy at step T and
    SETting it straight back at the same step must leave the rest of the march BIT-IDENTICAL --
    re-writing the state with itself is a no-op. Pins the buffer-slot arithmetic, the plane
    indexing and the injection timing in one equality."""
    from GeoHawk.simulations.maxwell.forward import (
        MaxwellDevito, Grid, MaterialGrid, PMLParams, AcquisitionPhysicalSpace as Acq,
        WavefieldParams as WFP, WavefieldSliceParams as SLP)

    N, DX, NT, T, T2 = 40, 0.05, 60, 24, 50
    C = 1 / np.sqrt(EPS0 * MU0)
    DT = 0.4 * DX / (C * np.sqrt(3))
    cy = N // 2
    shape, sp = (N, N, N), (DX, DX, DX)
    grid = Grid(shape=shape, spacing=sp, nt=NT, dt=DT)
    mats = MaterialGrid(np.full(shape, 3.2 * EPS0, np.float32), np.full(shape, MU0, np.float32),
                        np.zeros(shape, np.float32), spacing=sp)
    pml_w = 8
    cy_pad = cy + pml_w
    wav = np.exp(-((np.arange(NT) - 12.0) / 4.0) ** 2).reshape(-1, 1).astype(np.float32)
    src = Acq(locations=[[cy * DX, cy * DX, cy * DX]], waveforms={'Ey': wav}, dt=DT, nt=NT)

    def solver():
        return MaxwellDevito(grid=grid, materials=mats, pde_type='cpml_type2', space_order=4,
                             pml=PMLParams(width=pml_w, faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                                           R_0=1e-6, power=3.0), dtype='float32')

    # run A: extract the plane at T and the full frame at T2
    slc_out = SLP(components=['Ey'], time_snapshot_indexes=[T], spatial_step_interval=(1, 1, 1),
                  spatial_slice_indexes={'y': [cy_pad]},
                  directory=str(tmp_path), base_filename='plane', storage='disk_stream')
    wf_a = WFP(components=['Ey'], time_snapshot_indexes=[T2], spatial_step_interval=(1, 1, 1),
               directory=str(tmp_path), base_filename='refA', storage='disk_stream')
    solver().fwd(sparse_injections=[src], slice_extractions=[slc_out],
                 wavefield_extractions=[wf_a])

    # run B: same march, but SET the extracted plane back at the SAME step T
    slc_in = SLP(components=['Ey'], time_snapshot_indexes=[T], spatial_step_interval=(1, 1, 1),
                 spatial_slice_indexes={'y': [cy_pad]},
                 directory=str(tmp_path), base_filename='plane', storage='disk_stream')
    wf_b = WFP(components=['Ey'], time_snapshot_indexes=[T2], spatial_step_interval=(1, 1, 1),
               directory=str(tmp_path), base_filename='refB', storage='disk_stream')
    solver().fwd(sparse_injections=[src], slice_injections=[slc_in],
                 wavefield_extractions=[wf_b])

    a = np.load(tmp_path / "refA_Ey.npy")
    b = np.load(tmp_path / "refB_Ey.npy")
    assert np.abs(a).max() > 0, "the march must carry a live field"
    assert np.array_equal(a, b), (
        f"re-SETting the extracted plane at its own step perturbed the march "
        f"(max|diff| {np.abs(a - b).max():.3e})")

    # and the combo guard is loud
    from GeoHawk.simulations.maxwell.forward import BoundaryBandParams
    bw = BoundaryBandParams(directory=str(tmp_path / "bw"))
    with pytest.raises(ValueError, match="boundary_extractions"):
        solver().fwd(sparse_injections=[src], slice_injections=[slc_in],
                     boundary_extractions=[bw])


@_cluster_only
def test_fwd_multi_stream_extractions(tmp_path):
    """A3 gate: fwd takes ANY number of wavefield/slice extraction entries, each independent,
    and 'memory' entries return per-entry on the mirrored res channels. Cross-checks: two
    single-time memory streams == the rows of one two-time disk stream; two slice streams
    == the planes of the corresponding full frames."""
    from GeoHawk.simulations.maxwell.forward import (
        MaxwellDevito, Grid, MaterialGrid, PMLParams, AcquisitionPhysicalSpace as Acq,
        WavefieldParams as WFP, WavefieldSliceParams as SLP)

    N, DX, NT, T1, T2 = 32, 0.05, 30, 12, 26
    C = 1 / np.sqrt(EPS0 * MU0)
    DT = 0.4 * DX / (C * np.sqrt(3))
    c = N // 2
    shape, sp = (N, N, N), (DX, DX, DX)
    grid = Grid(shape=shape, spacing=sp, nt=NT, dt=DT)
    mats = MaterialGrid(np.full(shape, 3.2 * EPS0, np.float32), np.full(shape, MU0, np.float32),
                        np.zeros(shape, np.float32), spacing=sp)
    wav = np.exp(-((np.arange(NT) - 8.0) / 3.0) ** 2).reshape(-1, 1).astype(np.float32)
    src = Acq(locations=[[c * DX] * 3], waveforms={'Ey': wav}, dt=DT, nt=NT)
    pml_w = 6
    cy_pad = c + pml_w
    sol = MaxwellDevito(grid=grid, materials=mats, pde_type='cpml_type2', space_order=4,
                        pml=PMLParams(width=pml_w, faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                                      R_0=1e-6, power=3.0), dtype='float32')

    def W(times, storage, base):
        return WFP(components=['Ey'], time_snapshot_indexes=times, spatial_step_interval=(1, 1, 1),
                   directory=str(tmp_path), base_filename=base, storage=storage)

    def S(times, base):
        return SLP(components=['Ey'], time_snapshot_indexes=times, spatial_step_interval=(1, 1, 1),
                   spatial_slice_indexes={'y': [cy_pad]},
                   directory=str(tmp_path), base_filename=base, storage='memory')

    res = sol.fwd(sparse_injections=[src],
                  wavefield_extractions=[W([T1], 'memory', 'm1'), W([T2], 'memory', 'm2'),
                                         W([T1, T2], 'disk_stream', 'dk')],
                  slice_extractions=[S([T1], 's1'), S([T2], 's2')])
    m1 = res.wavefield_extractions[0]['Ey']
    m2 = res.wavefield_extractions[1]['Ey']
    assert res.wavefield_extractions[2] is None, "disk entries mirror as None"
    disk = np.load(tmp_path / "dk_Ey.npy")
    assert np.abs(disk).max() > 0
    assert np.array_equal(m1[0], disk[0]) and np.array_equal(m2[0], disk[1]), \
        "each memory stream must equal its row of the independent disk stream"
    s1 = res.slice_extractions[0][('Ey', 'y', cy_pad)][0]
    s2 = res.slice_extractions[1][('Ey', 'y', cy_pad)][0]
    assert np.array_equal(s1, m1[0][:, cy_pad, :]) and np.array_equal(s2, m2[0][:, cy_pad, :]), \
        "each slice stream must equal the plane of the matching full frame"


def test_frame_loaders_are_lazy_and_do_not_copy_the_stack(tmp_path):
    """Frame stacks read back for injection must stay ON DISK until each frame is used
    (audit 2026-08-14, S4#18).

    Both loaders used `np.load(path).astype(sim_dtype)`, which pulls the whole stack into RAM
    and then copies it -- `astype` copies unconditionally, including when the dtype already
    matches, which is the normal case (the frames were written by the same engine at the same
    precision). Peak was 2x the stack: 100 frames of 400^3 fp32 = 25.6 GB -> 51.2 GB, times the
    component count. Both consumers use each frame once, in time order, so a memmap is the right
    shape and the dtype conversion belongs at the use site.

    Asserted structurally (the array is a memmap, i.e. not resident) rather than by measuring
    RSS, which is noisy and allocator-dependent."""
    import numpy as np
    from GeoHawk.simulations.devito_utils import load_wavefield_frames, load_wavefield_slice_frames
    from GeoHawk.containers import (WavefieldParams as WPx,
                                       WavefieldSliceParams as WSx)

    n_t, nx, nz = 6, 12, 10
    stack = np.arange(n_t * nx * nz, dtype=np.float32).reshape(n_t, nx, nz)
    np.save(tmp_path / "fr_E.npy", stack)
    wp = WPx(components=['E'], time_snapshot_indexes=list(range(n_t)),
             spatial_step_interval=(1, 1, 1), storage='disk_stream',
             directory=str(tmp_path), base_filename='fr')
    got = load_wavefield_frames(wp, {'E': object()}, np.float32)
    assert isinstance(got['E'], np.memmap), (
        "load_wavefield_frames materialised the whole stack; it must memmap and convert one "
        "frame at a time (peak 2x the stack otherwise)")
    assert np.array_equal(np.asarray(got['E'][3]), stack[3]), "frame content changed"

    sl = np.arange(n_t * nx, dtype=np.float32).reshape(n_t, nx)
    np.save(tmp_path / "sl_E_z4.npy", sl)
    sp = WSx(components=['E'], time_snapshot_indexes=list(range(n_t)),
             spatial_slice_indexes={'z': [4]}, spatial_step_interval=(1, 1, 1),
             storage='disk_stream', directory=str(tmp_path), base_filename='sl')
    gots = load_wavefield_slice_frames(sp, {'E': object()}, np.float32)
    key = next(iter(gots))
    assert isinstance(gots[key], np.memmap), (
        "load_wavefield_slice_frames materialised the whole slice stack")
    assert np.array_equal(np.asarray(gots[key][2]), sl[2]), "slice content changed"

