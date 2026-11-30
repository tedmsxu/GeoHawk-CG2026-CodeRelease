# SPDX-License-Identifier: AGPL-3.0-or-later
# This file is part of GeoHawk (AGPL-3.0-or-later; see the LICENSE file at the repository root).
"""Gates for the 2026-08-02 CHUNKED + ASYNC slice extraction.

n_chunk on a slices entry swaps the per-step host copy for a device-resident (n_chunk, plane)
buffer filled by a Devito Eq (the time loop never stops), pulled once per block and written by
the AsyncChunkWriter thread. The contract is BIT-IDENTICAL output, so the gates are equalities:
chunked == per-step, memory == disk_stream, and requested steps deliberately NOT aligned to
block boundaries (rows are picked inside the block).
"""
import numpy as np
import pytest
from GeoHawk.testing.conformance import lazy_engine_module, requires_engines

# WHY THE ENGINES ARE NOT IMPORTED HERE (CORE-TESTS-M0, architect ruling CLAUDE_R0_PLACEMENT section 20).
# This file ships with geohawk-core, the part every GeoHawk installation has, because the chunked slice writer is
# one contract for four engines: Maxwell (the first four gates) and isotropic elastic, telegrapher and
# constant-density acoustic (the last gate). Any engine may be absent from an installation, so no engine is
# imported when the file is read: MX is a "lazy" handle on the Maxwell engine module that imports it the first
# time a name of it is used, i.e. inside a test (the last gate imports its three engines inside its own body).
# Each case carries the conformance mark naming every engine it runs; when one is not installed, that case alone
# is skipped with the reason "conformance: engine not installed: <engine>".
MX = lazy_engine_module('maxwell', 'forward')

# O66 (user order 2026-09-04; architect ruling D, 2026-09-14): every check in this file advances a
# three-dimensional wavefield -- 6 of 6 refused by the guard in the 09-06 inventory run
# (o66/run1_inventory_1516) -- so the whole FILE carries the cluster mark: there is nothing here that
# would be left behind by marking it per file.
from GeoHawk.testing.three_d_guard import cluster_only_marker

pytestmark = cluster_only_marker()

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6


def _case(NT=40, N=32):
    C = 1 / np.sqrt(EPS0 * MU0)
    DX = 0.05
    DT = 0.4 * DX / (C * np.sqrt(3))
    shape, sp = (N, N, N), (DX, DX, DX)
    grid = MX.Grid(shape=shape, spacing=sp, nt=NT, dt=DT)
    mats = MX.MaterialGrid(np.full(shape, 3.2 * EPS0), np.full(shape, MU0),
                        np.zeros(shape), spacing=sp)
    c = N // 2
    wav = np.exp(-((np.arange(NT) - 8.0) / 3.0) ** 2).reshape(-1, 1)
    src = MX.AcquisitionPhysicalSpace(locations=[[c * DX] * 3], waveforms={'Ey': wav}, dt=DT, nt=NT)
    pml_w = 6
    sol = lambda: MX.MaxwellDevito(grid=grid, materials=mats, pde_type='cpml', space_order=4,
                                pml=MX.PMLParams(width=pml_w, faces=("x-", "x+", "y-", "y+",
                                                                  "z-", "z+"),
                                              R_0=1e-6, power=3.0), dtype='float64')
    return sol, src, NT, c + pml_w


def _slp(times, y_idx, n_chunk=None, storage='memory', directory=None, base='slc', stride=1):
    return MX.WavefieldSliceParams(components=['Ey'], time_snapshot_indexes=times,
               spatial_step_interval=(stride, stride, stride),
               spatial_slice_indexes={'y': [y_idx]}, storage=storage,
               directory=directory, base_filename=base, n_chunk=n_chunk)


@requires_engines('maxwell')
@pytest.mark.parametrize("times,n_chunk", [
    (list(range(1, 40)), 8),        # DENSE (a frame per step) -- the case chunking is for
    ([0, 5, 17, 33], 8),            # sparse AND deliberately off block boundaries
    ([7, 9], 4),                    # both inside one block
])
def test_chunked_equals_per_step(times, n_chunk):
    """THE gate: same request, chunked vs per-step, bit-for-bit."""
    sol, src, NT, yi = _case()
    ref = sol().fwd(sparse_injections=[src],
                    slice_extractions=[_slp(times, yi)]
                    ).slice_extractions[0][('Ey', 'y', yi)]
    got = sol().fwd(sparse_injections=[src],
                    slice_extractions=[_slp(times, yi, n_chunk=n_chunk)]
                    ).slice_extractions[0][('Ey', 'y', yi)]
    assert np.abs(ref).max() > 0
    assert ref.shape == got.shape == (len(times), *ref.shape[1:])
    assert np.array_equal(ref, got), (
        f"chunked(n_chunk={n_chunk}) != per-step (max|diff| {np.abs(ref - got).max():.3e})")


@requires_engines('maxwell')
def test_chunked_memory_equals_disk(tmp_path):
    sol, src, NT, yi = _case()
    times = [3, 11, 26, 39]
    mem = sol().fwd(sparse_injections=[src],
                    slice_extractions=[_slp(times, yi, n_chunk=6)]
                    ).slice_extractions[0][('Ey', 'y', yi)]
    sol().fwd(sparse_injections=[src],
              slice_extractions=[_slp(times, yi, n_chunk=6, storage='disk_stream',
                                      directory=str(tmp_path), base='ck')])
    disk = np.load(tmp_path / f"ck_Ey_y{yi}.npy")
    assert np.array_equal(mem, disk), "chunked memory != chunked disk_stream"


#: volume snapshot times of the mixed-streams gate: VOL_T[0] is a chunk time (t_chunk[1] = 12), where the
#: slice and the volume must agree; 15 is the original request, kept as a second frame of stream (i).
VOL_T = [12, 15]


@requires_engines('maxwell')
def test_chunked_with_stride_and_mixed_streams(tmp_path):
    """Strided planes stay bit-identical (the device buffer is full-res, the stride is applied
    host-side), and a chunked entry composes with a per-step entry AND a full-volume stream --
    with the result channels still mirroring the REQUEST order."""
    sol, src, NT, yi = _case()
    t_chunk, t_step = [4, 12, 28], [9, 21]
    ref_c = sol().fwd(sparse_injections=[src],
                      slice_extractions=[_slp(t_chunk, yi, stride=2)]
                      ).slice_extractions[0][('Ey', 'y', yi)]
    res = sol().fwd(sparse_injections=[src],
                    slice_extractions=[_slp(t_chunk, yi, n_chunk=5, stride=2),
                                       _slp(t_step, yi, base='ps')],
                    wavefield_extractions=[MX.WavefieldParams(components=['Ey'], time_snapshot_indexes=VOL_T,
                                               spatial_step_interval=(1, 1, 1),
                                               storage='memory')])
    got_c = res.slice_extractions[0][('Ey', 'y', yi)]
    got_s = res.slice_extractions[1][('Ey', 'y', yi)]
    assert np.array_equal(ref_c, got_c), "strided chunked slice != strided per-step slice"
    ref_s = sol().fwd(sparse_injections=[src],
                      slice_extractions=[_slp(t_step, yi)]
                      ).slice_extractions[0][('Ey', 'y', yi)]
    assert np.array_equal(ref_s, got_s), "the per-step entry changed when a chunked entry joined"
    vol = res.wavefield_extractions[0]['Ey']
    assert np.all(np.isfinite(vol))
    # (i) the full-volume stream is unchanged when the two slice streams join it: a run that asks
    # for the volume alone must return the same frames, bitwise.
    ref_vol = sol().fwd(sparse_injections=[src],
                        wavefield_extractions=[MX.WavefieldParams(components=['Ey'], time_snapshot_indexes=VOL_T,
                                                   spatial_step_interval=(1, 1, 1), storage='memory')]
                        ).wavefield_extractions[0]['Ey']
    assert np.abs(ref_vol).max() > 0, "the volume stream is identically zero -- nothing is compared"
    assert np.array_equal(ref_vol, vol), "the volume stream changed when the slice streams joined it"
    # (ii) the strided slice at a time equals the matching plane of the volume at that time, bitwise.
    # CONVENTION (checked, not assumed): both arrays live on the PADDED grid -- the volume is returned
    # padded (N + 2 * pml_w per axis) and `yi` from _case() is already a padded index (c + pml_w); the
    # slice's stride starts at padded index 0, so its plane is vol[::2, yi, ::2] with no offset and no crop.
    k = t_chunk.index(VOL_T[0])
    plane = vol[0][::2, yi, ::2]
    assert plane.shape == got_c[k].shape, (plane.shape, got_c[k].shape)
    assert np.abs(plane).max() > 0, "the compared plane is identically zero -- nothing is compared"
    assert np.array_equal(got_c[k], plane), (
        f"strided slice at t={VOL_T[0]} != that plane of the volume at t={VOL_T[0]} "
        f"(max|diff| {np.abs(got_c[k] - plane).max():.3e})")


@requires_engines(('elastic_iso', 'telegrapher', 'acoustic'))
def test_chunked_equals_per_step_elastic_and_telegrapher(tmp_path):
    """The mechanism is shared, but each engine wires it with its OWN local names (elastic: F/ad;
    telegrapher: field_map/active_dims) -- so each gets its own bit-identity gate. Acoustic
    joined on 2026-08-02 when its local run_and_stream fork was retired."""
    import GeoHawk.simulations.elastic_iso.forward as EL
    import GeoHawk.simulations.telegrapher.forward as TG
    import GeoHawk.simulations.acoustic.forward as AC

    N, NT, DX = 24, 40, 10.0
    times, n_chunk = [3, 11, 27, 38], 7
    # ---- elastic ----
    VP, VS, RHO = 3000.0, 1700.0, 2200.0
    DT = 0.25 * DX / (VP * np.sqrt(3) * 1.2)
    g = EL.Grid(shape=(N,) * 3, spacing=(DX,) * 3, nt=NT, dt=DT)
    m = EL.MaterialGrid(vp=np.full((N,) * 3, VP), vs=np.full((N,) * 3, VS),
                        rho=np.full((N,) * 3, RHO), spacing=(DX,) * 3, origin=(0,) * 3)
    PML = 6
    sol = lambda: EL.ElasticDevito(grid=g, materials=m, pde_type='cpml', space_order=4,
                                   pml=EL.PMLParams(width=PML, faces=("x-", "x+", "y-", "y+",
                                                                      "z-", "z+"),
                                                    R_0=1e-4, power=3.0), dtype='float64')
    c = N // 2
    wav = np.exp(-((np.arange(NT) - 8.0) / 3.0) ** 2).reshape(-1, 1)
    src = EL.AcquisitionPhysicalSpace(
        locations=[[c * DX] * 3], waveforms={'p': wav}, dt=DT, nt=NT)
    yi = c + PML

    # elastic/telegrapher fwd do not plumb storage='memory' extractions back yet (only maxwell
    # does), so these gates compare the DISK output -- which is the contract that matters anyway.
    def E(mod, nc, base):
        return mod.WavefieldSliceParams(
            components=['vz'], time_snapshot_indexes=times, spatial_step_interval=(1, 1, 1),
            spatial_slice_indexes={'y': [yi]}, storage='disk_stream',
            directory=str(tmp_path), base_filename=base, n_chunk=nc)

    sol().fwd(sparse_injections=[src], slice_extractions=[E(EL, None, 'elp')])
    sol().fwd(sparse_injections=[src], slice_extractions=[E(EL, n_chunk, 'elc')])
    ref = np.load(tmp_path / f"elp_vz_y{yi}.npy")
    got = np.load(tmp_path / f"elc_vz_y{yi}.npy")
    assert np.abs(ref).max() > 0 and np.array_equal(ref, got), "elastic chunked != per-step"

    # ---- telegrapher ----
    EPS, MU = 3.2 * EPS0, MU0
    c0 = 1 / np.sqrt(EPS * MU)
    DTt = 0.4 * 0.05 / (c0 * np.sqrt(3))
    gt = TG.Grid(shape=(N,) * 3, spacing=(0.05,) * 3, nt=NT, dt=DTt)
    mt = TG.MaterialGrid(epsilon=np.full((N,) * 3, EPS), mu=np.full((N,) * 3, MU),
                         sigma=np.zeros((N,) * 3), spacing=(0.05,) * 3)
    solt = lambda: TG.TelegrapherDevito(grid=gt, materials=mt, space_order=4,
                                        pml=TG.PMLParams(width=PML, faces=("x-", "x+", "y-", "y+",
                                                                           "z-", "z+"),
                                                         R_0=1e-4, power=3.0), dtype='float64')
    srct = TG.AcquisitionPhysicalSpace(
        locations=[[c * 0.05] * 3], waveforms={'E': wav}, dt=DTt, nt=NT)

    def Et(nc, base):
        return TG.WavefieldSliceParams(
            components=['E'], time_snapshot_indexes=times, spatial_step_interval=(1, 1, 1),
            spatial_slice_indexes={'y': [yi]}, storage='disk_stream',
            directory=str(tmp_path), base_filename=base, n_chunk=nc)

    solt().fwd(sparse_injections=[srct], slice_extractions=[Et(None, 'tgp')])
    solt().fwd(sparse_injections=[srct], slice_extractions=[Et(n_chunk, 'tgc')])
    reft = np.load(tmp_path / f"tgp_E_y{yi}.npy")
    gott = np.load(tmp_path / f"tgc_E_y{yi}.npy")
    assert np.abs(reft).max() > 0 and np.array_equal(reft, gott), "telegrapher chunked != per-step"

    # ---- acoustic: was the odd one out (local run_and_stream); since 2026-08-02 it uses the
    #      shared implementation, so it gets the SAME bit-identity gate as the others ----
    ga = AC.Grid(shape=(N,) * 3, spacing=(DX,) * 3, nt=NT,
                 dt=0.3 * DX / (2000.0 * np.sqrt(3)))      # slices are a 3D construct
    ma = AC.MaterialGrid(velocity=np.full((N,) * 3, 2000.0), spacing=(DX,) * 3)
    APML = 4
    sola = lambda: AC.AcousticDevito(grid=ga, materials=ma, pde_type='cpml', space_order=4,
                                     pml=AC.PMLParams(width=APML,
                                                      faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                                                      R_0=1e-4, power=2.0), dtype='float64')
    srca = AC.AcquisitionPhysicalSpace(
        locations=[[c * DX] * 3], waveforms={'p': wav}, dt=ga.dt, nt=NT)
    yia = c + APML

    def Ea(nc, base):
        return AC.WavefieldSliceParams(
            components=['p'], time_snapshot_indexes=times, spatial_step_interval=(1, 1, 1),
            spatial_slice_indexes={'y': [yia]}, storage='disk_stream',
            directory=str(tmp_path), base_filename=base, n_chunk=nc)

    sola().fwd(sparse_injections=[srca], slice_extractions=[Ea(None, 'acp')])
    sola().fwd(sparse_injections=[srca], slice_extractions=[Ea(n_chunk, 'acc')])
    refa = np.load(tmp_path / f"acp_p_y{yia}.npy")
    gota = np.load(tmp_path / f"acc_p_y{yia}.npy")
    assert np.abs(refa).max() > 0 and np.array_equal(refa, gota), "acoustic chunked != per-step"
