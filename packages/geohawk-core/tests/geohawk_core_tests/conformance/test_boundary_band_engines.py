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

"""Gates for the shared BoundaryBandParams with seed_levels (2026-07-30).

seed_levels pins the seeds-file layout: 1 = first-order-in-time engines (Maxwell, elastic; legacy
layout unchanged), 2 = second-order-in-time engines (acoustic p, telegrapher E; seeds hold TWO
consecutive levels). Gates:
  (1) containers: seed_levels roundtrips through the manifest; legacy manifests (no key) load as 1.
  (2) acoustic: band save (shared store) -> band-route source reconstruction hits ROUND-OFF vs the
      true forward (fp64), proving the store migration did not pollute the validated machinery.
  (3) telegrapher: NEW band save -- band rows equal the wavefield shell, seeds equal the last two
      frames (content gate; reconstruction lands with the adj work).
"""
import os
import warnings

import numpy as np
import pytest

# Devito precondition (audit A-1, 2026-10-25). This line used to import MD from GeoHawk.testing.tinycase, kept
# only for its side effects: MD (the Maxwell engine module) was never used here. The devito backend itself is chosen by
# GeoHawk.testing.pytest_plugin (geohawk-core) before any test module is imported, so the one effect still needed is
# "this module needs devito". tinycase.py belongs to geohawk-maxwell, so the old import also made this test need the
# Maxwell engine, which it does not use. Without devito the old import failed at collection (ModuleNotFoundError: devito,
# raised through em_tinycase -> simulations/common/forward_utils.py before tinycase's own skip was reached); this plain
# import fails the same way at the same line, so the outcome without devito is unchanged.
import devito  # noqa: F401  # devito precondition, formerly via GeoHawk.testing.tinycase (maxwell)
from GeoHawk.containers import BoundaryBandParams
from GeoHawk.testing.conformance import lazy_engine_module, requires_engines

# Install matrix M0 (architect ruling CLAUDE_R0_PLACEMENT section 20): this file ships with geohawk-core, and core
# alone holds NO wave-equation engine. The band-store checks below run three engines (constant-density acoustic,
# variable-density acoustic, telegrapher), and several checks need none at all (the container and the band-seed
# helpers live in core). So no engine is imported when the file is read: AC, AV and TG are "lazy" handles that
# import the engine module the first time a name of it is used, i.e. inside a test. Each check that runs an engine
# carries a requires_engines(...) mark (the conformance_engine mark of the engine registry) naming every engine it
# runs; when one of them is not installed the check is SKIPPED with that engine's name in the reason.
AC = lazy_engine_module('acoustic', 'forward')
AV = lazy_engine_module('acoustic_vd', 'forward')
TG = lazy_engine_module('telegrapher', 'forward')

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6


def _bh(nt, dt, f0):
    """Blackman-Harris pulse -- sample 0 is EXACTLY zero, so the chunked band save (which starts its
    marching at level 1) and a plain forward inject identical sources."""
    from GeoHawk.data_processing.wavelets import create_blackman_harris_pulse
    return create_blackman_harris_pulse(center_frequency=f0, time_step=dt,
                                        num_samples=nt, dtype=np.float64).reshape(-1, 1)


def test_seed_levels_roundtrip_and_legacy_default(tmp_path):
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="x", components=('p',),
                            seed_levels=2, band_width=4)
    bw.save(overwrite=True)
    assert BoundaryBandParams.load(bw.manifest_path()).seed_levels == 2
    # legacy manifest (saved without the key) -> defaults to 1 (first-order layout)
    bw1 = BoundaryBandParams(directory=str(tmp_path), base_filename="y", band_width=4)
    bw1.save(overwrite=True)
    d = dict(np.load(bw1.manifest_path(), allow_pickle=True))
    d.pop('seed_levels')
    np.savez(bw1.manifest_path(), **d)
    assert BoundaryBandParams.load(bw1.manifest_path()).seed_levels == 1


@requires_engines('acoustic', module='wavefield_reconstruction')  # runs this engine (these engines); skipped by name when absent (M0)
def test_acoustic_band_reconstruction_roundoff(tmp_path):
    """Forward saves the shared-contract store; the band route reconstructs it to round-off.

    THE ARBITER IS FULL FRAMES, not a trace: an independent forward writes `p` at two levels and
    the reconstruction is compared to those frames on the interior (outside PML + band shell),
    fp64, rel < 1e-9. Frames carry no receiver interpolation and no time-registration convention,
    which is why they are the arbiter here.

    (This docstring previously described a trace comparison with a best-lag searched over +-2 "to
    absorb the receiver-vs-level timing convention". No such search exists in the body -- the test
    was rewritten to compare frames and the docstring was not. The convention it referred to is
    also gone: Maxwell forward traces became level-indexed on 2026-08-15, and the acoustic engine
    was already level-indexed via correct_receiver_time_registration.)"""
    N, NT, DX, V = 61, 320, 10.0, 2000.0
    DT = 0.3 * DX / (V * np.sqrt(3))
    g = AC.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = AC.MaterialGrid(velocity=np.full((N, 1, N), V), spacing=(DX,) * 3)
    pml = AC.PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=2.0)
    c = N // 2
    src = AC.AcquisitionPhysicalSpace(
        locations=[[c * DX, 0.0, 20 * DX]], waveforms={"p": _bh(NT, DT, V / (14 * DX))},
        dt=DT, nt=NT)
    probe_cell = (c + 6, 0, 30)

    def solver():
        return AC.AcousticDevito(grid=g, materials=m, pde_type='cpml', space_order=4,
                                 pml=pml, dtype='float64')

    # truth: independent forward FULL FRAMES at the checked levels (frames are the arbiter)
    P = pml.width
    LV = [NT // 3, 2 * NT // 3]
    solver().fwd(sparse_injections=[src],
                 wavefield_extractions=[AC.WavefieldParams(
                     components=['p'], time_snapshot_indexes=LV, spatial_step_interval=(1, 1, 1),
                     directory=str(tmp_path), base_filename='act', storage='disk_stream')])
    truth_fr = np.squeeze(np.load(str(tmp_path / 'act_p.npy'))).astype(np.float64)

    # band save (shared store) -> reconstruct with a probe at the PADDED index of the same node
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="ac", fd_order=4, n_chunk=64)
    solver().fwd(sparse_injections=[src], boundary_extractions=[bw])
    band = np.load(bw.band_path(), mmap_mode='r')
    assert band.ndim == 3 and band.shape[1] == 1, "shared contract: (nt+1, n_comp, band_points)"
    assert bw.components == ('p',) and bw.seed_levels == 2 and bw.variant == 'acoustic_cpml'
    seeds = np.load(bw.seed_path())
    # spatial part = the engine's ACTIVE (collapsed) padded shape -- 2D run -> 2 spatial axes
    assert seeds.shape[:2] == (2, 1), "seeds (seed_levels, n_comp, *active_padded)"
    res = solver().boundary_wavefield_reconstruction(
        boundary_injections=[bw], sparse_injections=[src],
        wavefield_extractions=[AC.WavefieldParams(
            components=['p'], time_snapshot_indexes=LV, spatial_step_interval=(1, 1, 1),
            storage='memory')])
    rec_fr = res.wavefield_extractions[0]['p']
    inner = np.zeros(truth_fr[0].shape, dtype=bool)
    w = P + bw.band_width
    inner[w:-w, w:-w] = True
    scale = np.abs(truth_fr).max() + 1e-30
    for i, lv in enumerate(LV):
        rel = np.max(np.abs((np.asarray(rec_fr[i], np.float64) - truth_fr[i])[inner])) / scale
        assert rel < 1e-9, f"acoustic band reconstruction level {lv}: rel {rel:.3e}"



@requires_engines('acoustic_vd')  # runs this engine (these engines); skipped by name when absent (M0)
def test_acoustic_vd_band_reconstruction_roundoff(tmp_path):
    """The sixth column through the SAME ruler as the scalar acoustic row above: forward
    writes the shared-contract store, the band route replays it, full frames are the arbiter
    on the interior, fp64, rel < 1e-9.

    What is different about this column and is pinned here rather than assumed: the roster
    is a FUNCTION of the active axes (a 2-D x-z run stores ('vx', 'vz', 'p'), velocities
    first, no 'vy'), the seed is ONE level (a first-order system), and the variant is
    'cpml'. Since O15 the manifest also carries the writing engine ('acoustic_vd') and its
    material-folding declaration; this row asserts components / seed_levels / variant and,
    below, that a store's identity is a BEHAVIOUR of every reverse. The column's own 16
    reconstruction gates (test_acoustic_vd_reconstruction.py) cover the sign trap and the
    body-force ordering term; this row only establishes that the shared store contract
    holds for it."""
    N, NT, DX, V, RHO1, RHO2 = 61, 320, 10.0, 2000.0, 1000.0, 1300.0
    DT = 0.3 * DX / (V * 1.15 * (7.0 / 6.0))
    rho = np.full((N, 1, N), RHO1)
    rho[:, :, N // 2:] = RHO2                     # a density interface: the reason it exists
    g = AV.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = AV.MaterialGrid(velocity=np.full((N, 1, N), V), density=rho, spacing=(DX,) * 3)
    pml = AV.PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=2.0)
    c = N // 2
    src = AV.AcquisitionPhysicalSpace(
        locations=[[c * DX, 0.0, 20 * DX]], waveforms={"p": _bh(NT, DT, V / (14 * DX))},
        dt=DT, nt=NT)

    def solver():
        return AV.AcousticVDDevito(grid=g, materials=m, pde_type='cpml_type2', space_order=4,
                                   pml=pml, dtype='float64')

    P = pml.width
    LV = [NT // 3, 2 * NT // 3]
    mem = lambda comps: AV.WavefieldParams(components=list(comps), time_snapshot_indexes=LV,
                                           spatial_step_interval=(1, 1, 1), storage='memory')
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="avd", fd_order=4, n_chunk=64,
                            dtype=np.float64)
    solver().fwd(sparse_injections=[src], boundary_extractions=[bw])
    assert tuple(bw.components) == ('vx', 'vz', 'p'), tuple(bw.components)
    assert bw.seed_levels == 1
    assert bw.variant == 'cpml', bw.variant
    band = np.load(bw.band_path(), mmap_mode='r')
    assert band.ndim == 3 and band.shape[1] == 3, "shared contract: (nt+1, n_comp, band_points)"
    truth = solver().fwd(sparse_injections=[src],
                         wavefield_extractions=[mem(bw.components)]).wavefield_extractions[0]
    rec = solver().boundary_wavefield_reconstruction(
        boundary_injections=[bw], sparse_injections=[src],
        wavefield_extractions=[mem(bw.components)]).wavefield_extractions[0]
    w = P + bw.band_width
    for comp in bw.components:
        t = np.asarray(truth[comp], np.float64).squeeze()
        r = np.asarray(rec[comp], np.float64).squeeze()
        scale = np.abs(t).max() + 1e-30
        for i, lv in enumerate(LV):
            rel = np.max(np.abs((r[i] - t[i])[w:-w, w:-w])) / scale
            assert rel < 1e-9, f"acoustic_vd band reconstruction {comp} level {lv}: rel {rel:.3e}"


@requires_engines(('acoustic_vd', 'acoustic'))  # runs this engine (these engines); skipped by name when absent (M0)
def test_the_reverse_of_another_engine_refuses_a_first_order_store(tmp_path):
    """A store's identity must be a BEHAVIOUR of the reverse verb, not a field a reader may
    ignore. Written red on purpose (strict xfail, car 2) and turned live by O15: the scalar
    acoustic reverse refuses the acoustic_vd store on its roster / seed_levels / engine tag --
    before O15 it consumed it silently and returned 4.19e4x-wrong finite fields."""
    N, NT, DX, V, RHO1, RHO2 = 41, 120, 10.0, 2000.0, 1000.0, 1300.0
    DT = 0.3 * DX / (V * 1.15 * (7.0 / 6.0))
    rho = np.full((N, 1, N), RHO1)
    rho[:, :, N // 2:] = RHO2
    g = AV.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = AV.MaterialGrid(velocity=np.full((N, 1, N), V), density=rho, spacing=(DX,) * 3)
    pml = AV.PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=2.0)
    c = N // 2
    src = AV.AcquisitionPhysicalSpace(
        locations=[[c * DX, 0.0, 14 * DX]], waveforms={"p": _bh(NT, DT, V / (14 * DX))},
        dt=DT, nt=NT)
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="avd", fd_order=4, n_chunk=40,
                            dtype=np.float64)
    AV.AcousticVDDevito(grid=g, materials=m, pde_type='cpml_type2', space_order=4, pml=pml,
                        dtype='float64').fwd(sparse_injections=[src], boundary_extractions=[bw])
    assert tuple(bw.components) == ('vx', 'vz', 'p') and bw.seed_levels == 1
    ac = AC.AcousticDevito(grid=g, materials=AC.MaterialGrid(velocity=np.full((N, 1, N), V),
                                                             spacing=(DX,) * 3),
                           pde_type='cpml', space_order=4, pml=pml, dtype='float64')
    with pytest.raises(ValueError, match="(?i)written by .*acoustic_vd|expects band components"):
        ac.boundary_wavefield_reconstruction(
            boundary_injections=[bw], sparse_injections=[src],
            wavefield_extractions=[AC.WavefieldParams(components=['p'],
                                                      time_snapshot_indexes=[NT // 2],
                                                      spatial_step_interval=(1, 1, 1),
                                                      storage='memory')])
    assert bw.engine == 'acoustic_vd'                    # the identity was written


@requires_engines('telegrapher')  # runs this engine (these engines); skipped by name when absent (M0)
def test_telegrapher_band_save_content(tmp_path):
    """The new telegrapher band store: band rows == the E wavefield sampled on the shell, and
    seeds == the last two full frames (checked against an independent snapshots run, fp64)."""
    N, NT, DX = 61, 240, 0.05
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    DT = 0.4 * DX / (c0 * np.sqrt(3))
    g = TG.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = TG.MaterialGrid(epsilon=np.full((N, 1, N), 3.2 * EPS0), mu=np.full((N, 1, N), MU0),
                        sigma=np.zeros((N, 1, N)), spacing=(DX,) * 3)
    pml = TG.PMLParams(width=10, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=3.0)
    c = N // 2
    src = TG.AcquisitionPhysicalSpace(
        locations=[[c * DX, 0.0, c * DX]], waveforms={"E": _bh(NT, DT, c0 / (16 * DX))},
        dt=DT, nt=NT)

    def solver():
        return TG.TelegrapherDevito(grid=g, materials=m, space_order=4, pml=pml, dtype='float64')

    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="tg", fd_order=4, n_chunk=50)
    res = solver().fwd(sparse_injections=[src], boundary_extractions=[bw])
    assert res.boundary_extractions[0] is bw
    assert bw.components == ('E',) and bw.seed_levels == 2 and bw.variant == 'telegrapher_damp'
    band = np.load(bw.band_path())                       # (nt+1, 1, n_band)
    # The seed no longer STORES the absorbing rim (2026-08-18): it is sliced out at capture,
    # `restore()` pads it back with zeros, and the manifest records how much was cut.
    from GeoHawk.simulations.common.forward_utils import BandSeed
    assert bw.seed_trim == pml.width
    raw = np.load(bw.seed_path())
    assert raw.shape[-2:] == tuple(s - 2 * pml.width for s in (N + 2 * pml.width,) * 2), \
        "the stored seed must be the INTERIOR, not the padded volume"
    seeds = BandSeed.load(bw.seed_path(), bw.seed_levels, bw.components,
                          trim=bw.seed_trim).restore()   # (2, 1, nx_pad, nz_pad) -- active dims

    # independent truth: full-domain snapshots (disk_stream) at levels within [0, nt-1]
    from GeoHawk.containers import WavefieldParams
    LV = [60, 150, NT - 1]
    snaps = WavefieldParams(components=['E'], time_snapshot_indexes=LV,
                                            spatial_step_interval=(1, 1, 1),
                                            directory=str(tmp_path), base_filename='tgsnap',
                                            storage='disk_stream')
    solver().fwd(sparse_injections=[src], wavefield_extractions=[snaps])
    fr = np.load(os.path.join(str(tmp_path), 'tgsnap_E.npy')).astype(np.float64)
    frames = {lv: np.squeeze(fr[i]) for i, lv in enumerate(LV)}

    from GeoHawk.simulations.common.forward_utils import boundary_band_mask
    pshape = frames[LV[0]].shape                          # padded active shape
    mask = boundary_band_mask(pshape, pml.width, bw.band_width)
    scale = max(np.max(np.abs(frames[lv])) for lv in LV) + 1e-30
    for lv in LV[:2]:
        err = np.max(np.abs(band[lv, 0] - frames[lv][mask])) / scale
        assert err < 1e-12, f"band row {lv} != wavefield shell: rel {err:.3e}"
    # seeds: [1] = E^{nt-1} vs the independent snapshot; [0] = E^nt vs the band's own last row
    # on the INTERIOR: the rim is not stored, so `restore` returns zeros there by design
    _in = (slice(pml.width, -pml.width),) * 2
    err1 = np.max(np.abs(np.squeeze(seeds[1, 0])[_in] - frames[NT - 1][_in])) / scale
    assert err1 < 1e-12, f"seed[1] != E^(nt-1): rel {err1:.3e}"
    err0 = np.max(np.abs(np.squeeze(seeds[0, 0])[mask] - band[NT, 0])) / scale
    assert err0 < 1e-12, f"seed[0] shell != band[nt]: rel {err0:.3e}"


@requires_engines('telegrapher', module='wavefield_reconstruction')  # runs this engine (these engines); skipped by name when absent (M0)
def test_telegrapher_band_reconstruction_machine_precision(tmp_path):
    """LOSSLESS (sigma==0) telegrapher: band save -> band-route reconstruction hits MACHINE
    PRECISION (fp64). The gate compares FULL FRAMES (reconstruction vs an independent plain-forward
    snapshot) on the reconstruction domain = the region ENCLOSED by the band ring; measured
    ~5e-15 relative. (A point-receiver truth is NOT used as the primary gate: examples.seismic
    Receivers carry fp32 coordinates/data, which alone injects ~1e-6 -- the probe trace is checked
    against that looser bound only to pin the plumbing.)"""
    N, NT, DX = 61, 300, 0.05
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    DT = 0.4 * DX / (c0 * np.sqrt(3))
    g = TG.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = TG.MaterialGrid(epsilon=np.full((N, 1, N), 3.2 * EPS0), mu=np.full((N, 1, N), MU0),
                        sigma=np.zeros((N, 1, N)), spacing=(DX,) * 3)
    pml = TG.PMLParams(width=10, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=3.0)
    c = N // 2
    src = TG.AcquisitionPhysicalSpace(
        locations=[[c * DX, 0.0, c * DX]], waveforms={"E": _bh(NT, DT, c0 / (16 * DX))},
        dt=DT, nt=NT)

    def solver():
        return TG.TelegrapherDevito(grid=g, materials=m, space_order=4, pml=pml, dtype='float64')

    # independent truth: plain forward, full-domain snapshots
    from GeoHawk.containers import WavefieldParams
    LV = [40, 120, 200]
    snaps = WavefieldParams(components=['E'], time_snapshot_indexes=LV,
                                            spatial_step_interval=(1, 1, 1),
                                            directory=str(tmp_path), base_filename='tgt',
                                            storage='disk_stream')
    solver().fwd(sparse_injections=[src], wavefield_extractions=[snaps])
    fr = np.squeeze(np.load(os.path.join(str(tmp_path), 'tgt_E.npy'))).astype(np.float64)

    # band save -> reconstruct, frames at the same levels (+ level 0 for the rest check)
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="tgr", fd_order=4, n_chunk=64)
    solver().fwd(sparse_injections=[src], boundary_extractions=[bw])
    P = pml.width
    res = solver().boundary_wavefield_reconstruction(
        boundary_injections=[bw], sparse_injections=[src],
        wavefield_extractions=[TG.WavefieldParams(
            components=['E'], time_snapshot_indexes=[0] + LV, spatial_step_interval=(1, 1, 1),
            storage='memory')])
    rec_all = res.wavefield_extractions[0]['E']          # rows: [0]+LV

    # reconstruction domain = strictly inside the band ring
    inner = np.zeros(fr[0].shape, dtype=bool)
    w = P + bw.band_width
    inner[w:-w, w:-w] = True
    scale = max(np.abs(fr[i]).max() for i in range(len(LV))) + 1e-30
    worst = 0.0
    for i, lv in enumerate(LV):
        rel = np.max(np.abs((np.asarray(rec_all[1 + i], np.float64) - fr[i])[inner])) / scale
        worst = max(worst, rel)
        assert rel < 1e-12, f"level {lv}: NOT machine precision: rel {rel:.3e}"
    print(f"telegrapher lossless reconstruction, interior frames: worst rel = {worst:.3e}")
    rest = np.max(np.abs(np.asarray(rec_all[0], np.float64)[inner])) / scale
    assert rest < 1e-12, f"rest-at-t0 violated: rel {rest:.3e}"


# --- shell thickness vs the operator's reach (2026-08-18) ------------------------------------
#
# `band_width` was validated only as `> 0`, and it defaults to `fd_order`, whose own default is
# 4 -- so a user who never mentions the order got a 4-cell shell WHATEVER the engine ran at. A
# shell thinner than the reverse stencil's reach does not fail; it returns a quietly wrong
# reconstruction. MEASURED (3-D Maxwell, sigma=0, fp64, nt=2000, N=48, deep-probe relative L2):
#
#     maxwell      order 4   width 1  2.400e-01 | width 2  1.764e-14
#                  order 8   width 3  4.226e-03 | width 4  1.414e-14
#     telegrapher  order 8   width 3  1.786e-04 | width 4  6.281e-14
#     elastic      order 8   width 3  1.327e-03 | width 4  2.063e-14
#     acoustic     order 8   width 6  7.952e-08 | width 7  2.520e-13      <- NOT space_order//2
#
# Three engines need space_order//2; ACOUSTIC needs space_order-1, because its Laplacian is
# split through TimeFunction intermediates and one step therefore differentiates twice. A single
# formula would have been right three times and silently wrong once -- which is why the reach is
# a measured TABLE (`band_shell_reach`). Acoustic's tail shows how gentle the failure looks:
# 2.7e-05, 1.7e-06, 7.9e-08 at widths 4, 5, 6, three rows that all read as converged.

def test_container_refuses_a_shell_thinner_than_the_stencil_reach():
    with pytest.raises(ValueError, match="thinner than the reverse stencil"):
        BoundaryBandParams(fd_order=22, band_width=4)          # needs 11
    assert BoundaryBandParams(fd_order=22, band_width=11).band_width == 11   # exactly enough
    assert BoundaryBandParams(fd_order=22).band_width == 22                  # default = fd_order


def test_inherited_shell_thickness_is_retargeted_at_the_running_order():
    """The bug this closes: the container's fd_order default (4) has nothing to do with the
    order the ENGINE runs at, and the engines write the true order into the manifest only AFTER
    the save -- too late to change the geometry."""
    from GeoHawk.simulations.common.forward_utils import resolve_band_width, band_shell_reach
    bw = BoundaryBandParams()                       # user said nothing: fd_order 4, width 4
    assert bw.band_width_is_default and bw.band_width == 4
    assert resolve_band_width(bw, 22, engine='maxwell') == 11    # what maxwell needs at order 22
    assert bw.fd_order == 22
    # the SAME inherited container lands on a different thickness per engine -- the point of
    # the measured table -- and an unrecognised engine gets the conservative space_order
    assert band_shell_reach(22, 'acoustic') == 21 and band_shell_reach(22, 'elastic') == 11
    assert band_shell_reach(22, 'an_engine_nobody_measured') == 22
    with pytest.raises(ValueError, match="thinner than the reverse stencil"):
        resolve_band_width(BoundaryBandParams(fd_order=8, band_width=4), 8, engine='acoustic')
    assert resolve_band_width(BoundaryBandParams(fd_order=8, band_width=4), 8,
                              engine='maxwell') == 4            # same numbers, different engine

    chosen = BoundaryBandParams(fd_order=4, band_width=4)       # user CHOSE 4
    assert not chosen.band_width_is_default
    with pytest.raises(ValueError, match="thinner than the reverse stencil"):
        resolve_band_width(chosen, 22, engine='test')           # never silently grown


def test_reverse_refuses_a_store_written_by_a_different_operator(tmp_path):
    """A store can be handed to a different run than the one that wrote it. Two independent
    things must then hold: the shell covers THIS reach, and the values came from THIS stencil."""
    from GeoHawk.simulations.common.wavefield_reconstruction import validate_band_manifest

    class _G:
        shape, nt = (20, 20, 20), 4

    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="w", components=('Ez',),
                            fd_order=4, band_width=4, dtype=np.float64,
                            shape=(20, 20, 20), nt=4, band_points=3)
    bw.save(overwrite=True)
    np.save(bw.band_path(), np.zeros((5, 1, 3), np.float64))
    # same operator -> only the (absent) seeds would be missing, and that check is switched off
    validate_band_manifest(bw, _G(), np.float64, engine='t', require_seeds=False, space_order=4)
    # order 8 needs width 4 and the store HAS 4 -- the thickness is fine, so what is left is the
    # provenance: these values came out of the order-4 stencil and only its inverse undoes them
    with pytest.raises(ValueError, match="different operator"):
        validate_band_manifest(bw, _G(), np.float64, engine='t', require_seeds=False,
                               space_order=8)
    # order 22 needs 11: now the shell itself is too thin, and BOTH problems are reported
    with pytest.raises(ValueError, match="band_width"):
        validate_band_manifest(bw, _G(), np.float64, engine='t', require_seeds=False,
                               space_order=22)
    # thick enough for order 6 (needs 3) but written by the order-4 stencil -> still refused
    thick = BoundaryBandParams(directory=str(tmp_path), base_filename="w", components=('Ez',),
                               fd_order=4, band_width=4, dtype=np.float64,
                               shape=(20, 20, 20), nt=4, band_points=3)
    with pytest.raises(ValueError, match="different operator"):
        validate_band_manifest(thick, _G(), np.float64, engine='t', require_seeds=False,
                               space_order=6)


def test_a_bad_store_on_disk_still_loads_so_it_can_be_inspected(tmp_path):
    """Reading is not constructing. The first version of this gate raised inside `load()`, which
    made a bad store impossible to even OPEN -- the manifest is the record of what happened, so
    refusing to read it hides the evidence. Construction still fails fast; loading warns."""
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="thin", components=('Ez',),
                            fd_order=2, band_width=1)
    bw.fd_order = 8                      # what a forward at order 8 writes back into the manifest
    bw.save(overwrite=True)
    with pytest.warns(RuntimeWarning, match="not trustworthy"):
        back = BoundaryBandParams.load(bw.manifest_path())
    assert back.band_width == 1 and back.fd_order == 8
    # and a healthy store loads silently
    ok = BoundaryBandParams(directory=str(tmp_path), base_filename="ok", components=('Ez',),
                            fd_order=8, band_width=4)
    ok.save(overwrite=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")    # any warning here is a failure
        assert BoundaryBandParams.load(ok.manifest_path()).band_width == 4


# --- BandSeed: the class that owns the seed's layout (2026-08-18) -----------------------------
#
# The layout rule -- seed_levels == 1 has NO level axis, > 1 does -- used to live as four
# independent expressions in four engines. These gates pin it in one place, and pin that the
# dense file is BYTE-IDENTICAL to what those four lines produced, because every band store
# already on disk was written by them.

def test_bandseed_reproduces_the_four_legacy_expressions_bit_for_bit():
    from GeoHawk.simulations.common.forward_utils import BandSeed
    rng = np.random.default_rng(7)
    sh = (9, 1, 11)

    # maxwell / elastic: one level, no level axis
    f = [rng.standard_normal(sh) for _ in range(6)]
    legacy = np.stack([np.asarray(x).copy() for x in f]).astype(np.float64).reshape((6,) + sh)
    seed = BandSeed.capture([f], tuple('abcdef'), np.float64, 1, shape=sh)
    assert np.array_equal(seed.array, legacy) and seed.array.shape == (6,) + sh
    assert seed.grid_shape == sh and seed.seed_levels == 1

    # acoustic / telegrapher: two levels, newest first, one component
    a, b = rng.standard_normal(sh), rng.standard_normal(sh)
    legacy2 = np.stack([np.asarray(a), np.asarray(b)])[:, None].astype(np.float64)
    seed2 = BandSeed.capture([[a], [b]], ('p',), np.float64, 2)
    assert np.array_equal(seed2.array, legacy2) and seed2.array.shape == (2, 1) + sh
    assert seed2.grid_shape == sh and seed2.seed_levels == 2


def test_bandseed_roundtrips_through_the_npy_and_refuses_a_mislabelled_array(tmp_path):
    from GeoHawk.simulations.common.forward_utils import BandSeed
    rng = np.random.default_rng(11)
    sh = (5, 5, 5)
    seed = BandSeed.capture([[rng.standard_normal(sh)], [rng.standard_normal(sh)]],
                            ('p',), np.float64, 2)
    p = str(tmp_path / "s_seeds.npy")
    seed.save(p)
    back = BandSeed.load(p, 2, ('p',))
    assert np.array_equal(back.restore(), seed.array) and back.grid_shape == sh
    # a plain np.load must see exactly the same bytes: stores on disk predate this class
    assert np.array_equal(np.load(p), seed.array)

    # red: an array whose axes contradict the labels is a corrupt store, not a reshape puzzle
    with pytest.raises(ValueError, match="leading axis"):
        BandSeed(np.zeros((3, 1) + sh), 2, ('p',))
    with pytest.raises(ValueError, match="component axis"):
        BandSeed(np.zeros((2, 4) + sh), 2, ('p',))
    with pytest.raises(ValueError, match="too few"):
        BandSeed(np.zeros((2, 1)), 2, ('p',))
    with pytest.raises(ValueError, match="levels"):
        BandSeed.capture([[np.zeros(sh)]], ('p',), np.float64, 2)      # one level, claims two


def test_seed_trim_roundtrips_and_legacy_manifests_read_as_untrimmed(tmp_path):
    """The rim is not stored (all four engines measured 2026-08-18: filling it with
    full-amplitude noise leaves the reconstruction bit-identical on three and inside the GPU
    jitter floor on the fourth). What must hold here is the bookkeeping: the cut is recorded, it
    survives the manifest, and a store written before this existed still reads as untrimmed.

    That the TRIMMED seed still reconstructs is gated by every engine's existing round-off test
    -- they all now run with one."""
    from GeoHawk.simulations.common.forward_utils import BandSeed
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="tr", components=('p',),
                            seed_levels=2, band_width=4, seed_trim=7)
    bw.save(overwrite=True)
    assert BoundaryBandParams.load(bw.manifest_path()).seed_trim == 7

    # legacy manifest (key absent) -> 0, i.e. the full padded volume
    d = dict(np.load(bw.manifest_path(), allow_pickle=True))
    d.pop('seed_trim')
    np.savez(bw.manifest_path(), **d)
    assert BoundaryBandParams.load(bw.manifest_path()).seed_trim == 0

    rng = np.random.default_rng(5)
    full = [[rng.standard_normal((21, 21, 21))], [rng.standard_normal((21, 21, 21))]]
    keep = BandSeed.capture(full, ('p',), np.float64, 2, trim=0)
    cut = BandSeed.capture(full, ('p',), np.float64, 2, trim=5)
    assert cut.grid_shape == (11, 11, 11) and keep.grid_shape == (21, 21, 21)
    assert cut.nbytes == keep.nbytes * 11 ** 3 // 21 ** 3        # 6.96x smaller, exactly
    back = cut.restore()
    assert back.shape == keep.array.shape
    inner = (Ellipsis,) + (slice(5, -5),) * 3
    assert np.array_equal(back[inner], keep.array[inner])       # interior survives exactly
    rim = back.copy(); rim[inner] = 0.0
    assert not rim.any(), "restore() must return zeros outside the interior, nothing else"


@requires_engines(('acoustic_vd', 'acoustic'))  # runs this engine (these engines); skipped by name when absent (M0)
def test_a_legacy_store_without_engine_tag_is_still_refused_on_its_roster(tmp_path):
    """THE load-bearing O15 criterion (hub, 2026-09-02): a LEGACY manifest -- no engine field at
    all -- whose components/seed_levels do not match the consumer must be refused. Adding the
    engine field cannot satisfy this; only checking the roster against the CONSUMER can. Built
    from a real acoustic_vd store with the 'engine' and 'material_folding' keys physically
    removed from the npz (the input the `in d.files` fallback claims to handle)."""
    N, NT, DX, V, RHO1, RHO2 = 41, 120, 10.0, 2000.0, 1000.0, 1300.0
    DT = 0.3 * DX / (V * 1.15 * (7.0 / 6.0))
    rho = np.full((N, 1, N), RHO1)
    rho[:, :, N // 2:] = RHO2
    g = AV.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = AV.MaterialGrid(velocity=np.full((N, 1, N), V), density=rho, spacing=(DX,) * 3)
    pml = AV.PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=2.0)
    c = N // 2
    src = AV.AcquisitionPhysicalSpace(
        locations=[[c * DX, 0.0, 14 * DX]], waveforms={"p": _bh(NT, DT, V / (14 * DX))},
        dt=DT, nt=NT)
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="legacy", fd_order=4,
                            n_chunk=40, dtype=np.float64)
    AV.AcousticVDDevito(grid=g, materials=m, pde_type='cpml_type2', space_order=4, pml=pml,
                        dtype='float64').fwd(sparse_injections=[src], boundary_extractions=[bw])
    d = dict(np.load(bw.manifest_path(), allow_pickle=False))
    for k in ('engine', 'material_folding'):
        d.pop(k)
    np.savez(bw.manifest_path(), **d)
    legacy = BoundaryBandParams.load(bw.manifest_path())
    assert legacy.engine == '' and tuple(legacy.components) == ('vx', 'vz', 'p')
    ac = AC.AcousticDevito(grid=g, materials=AC.MaterialGrid(velocity=np.full((N, 1, N), V),
                                                             spacing=(DX,) * 3),
                           pde_type='cpml', space_order=4, pml=pml, dtype='float64')
    with pytest.raises(ValueError, match="expects band components"):
        ac.boundary_wavefield_reconstruction(
            boundary_injections=[legacy], sparse_injections=[src],
            wavefield_extractions=[AC.WavefieldParams(components=['p'],
                                                      time_snapshot_indexes=[NT // 2],
                                                      spatial_step_interval=(1, 1, 1),
                                                      storage='memory')])


@requires_engines(('telegrapher', 'acoustic'), module='wavefield_reconstruction')  # runs this engine (these engines); skipped by name when absent (M0)
def test_roster_only_mismatch_is_refused_without_any_other_guard(tmp_path):
    """O15.1 second gate (second read of O15, 2026-09-02): the components check must have
    INDEPENDENT power. The O15 legacy gate above goes red under mutation only because the
    seed_levels guard (1 != 2) refuses first and its message fails `match=` -- a reading of the
    message text, not of the roster check. Here every other guard is NEUTRALISED by construction
    so that the roster is the ONLY thing that differs between writer and consumer:
      engine tag       -> physically removed from the npz (legacy store; the engine guard is blind)
      seed_levels      -> 2 == 2 (telegrapher E and acoustic p are both second order in time)
      shell reach      -> band_width=4 explicit >= acoustic's reach so-1 = 3 at order 4
      fd_order / nt / padded shape / dtype / pml width -> identical by construction
      band-file shape  -> one component on both sides, so the consumer-count shape gate agrees
    Telegrapher writes ('E',); the scalar acoustic reverse states ('p',). No `match=`: ANY
    ValueError is the pass, so removing the components check (mutation a) or waving a legacy
    store through (mutation b) lets the reverse run to completion and turns this test red."""
    N, NT, DX = 41, 120, 0.05
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    DT = 0.4 * DX / (c0 * np.sqrt(3))
    g = TG.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = TG.MaterialGrid(epsilon=np.full((N, 1, N), 3.2 * EPS0), mu=np.full((N, 1, N), MU0),
                        sigma=np.zeros((N, 1, N)), spacing=(DX,) * 3)
    pml = TG.PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=3.0)
    c = N // 2
    wav = _bh(NT, DT, c0 / (14 * DX))
    src_tg = TG.AcquisitionPhysicalSpace(locations=[[c * DX, 0.0, 14 * DX]], waveforms={"E": wav},
                                         dt=DT, nt=NT)
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="roster", fd_order=4,
                            band_width=4, n_chunk=40, dtype=np.float64)
    TG.TelegrapherDevito(grid=g, materials=m, space_order=4, pml=pml, dtype='float64').fwd(
        sparse_injections=[src_tg], boundary_extractions=[bw])
    assert tuple(bw.components) == ('E',) and bw.seed_levels == 2 and bw.band_width == 4
    d = dict(np.load(bw.manifest_path(), allow_pickle=False))
    d.pop('engine')                                      # legacy: the engine guard is blind
    np.savez(bw.manifest_path(), **d)
    legacy = BoundaryBandParams.load(bw.manifest_path())
    assert legacy.engine == '' and legacy.seed_levels == 2 and legacy.band_width == 4
    # the consumer: same grid / nt / dt / pml / order, second-order scalar, roster ('p',)
    V = c0                                               # CFL = 0.4/sqrt(3) = 0.23 at order 4
    ac = AC.AcousticDevito(grid=AC.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT),
                           materials=AC.MaterialGrid(velocity=np.full((N, 1, N), V),
                                                     spacing=(DX,) * 3),
                           pde_type='cpml', space_order=4, pml=pml, dtype='float64')
    src_ac = AC.AcquisitionPhysicalSpace(locations=[[c * DX, 0.0, 14 * DX]], waveforms={"p": wav},
                                         dt=DT, nt=NT)
    with pytest.raises(ValueError):                      # deliberately NO match=: any refusal
        ac.boundary_wavefield_reconstruction(
            boundary_injections=[legacy], sparse_injections=[src_ac],
            wavefield_extractions=[AC.WavefieldParams(components=['p'],
                                                      time_snapshot_indexes=[NT // 2],
                                                      spatial_step_interval=(1, 1, 1),
                                                      storage='memory')])


@requires_engines('telegrapher', module='wavefield_reconstruction')  # runs this engine (these engines); skipped by name when absent (M0)
def test_a_store_written_by_another_solver_variant_is_refused(tmp_path):
    """O15.2: `variant` was listed among the manifest identity fields but never compared. Same
    telegrapher store, same consumer, ONLY the manifest's variant rewritten -> refused. No match=:
    variant is the only field that differs, so any refusal is the variant guard."""
    N, NT, DX = 41, 120, 0.05
    c0 = 1.0 / np.sqrt(3.2 * EPS0 * MU0)
    DT = 0.4 * DX / (c0 * np.sqrt(3))
    g = TG.Grid(shape=(N, 1, N), spacing=(DX,) * 3, nt=NT, dt=DT)
    m = TG.MaterialGrid(epsilon=np.full((N, 1, N), 3.2 * EPS0), mu=np.full((N, 1, N), MU0),
                        sigma=np.zeros((N, 1, N)), spacing=(DX,) * 3)
    pml = TG.PMLParams(width=8, faces=("x-", "x+", "z-", "z+"), R_0=1e-4, power=3.0)
    c = N // 2
    src = TG.AcquisitionPhysicalSpace(locations=[[c * DX, 0.0, 14 * DX]],
                                      waveforms={"E": _bh(NT, DT, c0 / (14 * DX))}, dt=DT, nt=NT)
    solver = lambda: TG.TelegrapherDevito(grid=g, materials=m, space_order=4, pml=pml,
                                          dtype='float64')
    bw = BoundaryBandParams(directory=str(tmp_path), base_filename="var", fd_order=4, n_chunk=40,
                            dtype=np.float64)
    solver().fwd(sparse_injections=[src], boundary_extractions=[bw])
    assert bw.variant == 'telegrapher_damp'
    d = dict(np.load(bw.manifest_path(), allow_pickle=False))
    d['variant'] = np.asarray('telegrapher_other')
    np.savez(bw.manifest_path(), **d)
    foreign = BoundaryBandParams.load(bw.manifest_path())
    with pytest.raises(ValueError):
        solver().boundary_wavefield_reconstruction(
            boundary_injections=[foreign], sparse_injections=[src],
            wavefield_extractions=[TG.WavefieldParams(components=['E'],
                                                      time_snapshot_indexes=[NT // 2],
                                                      spatial_step_interval=(1, 1, 1),
                                                      storage='memory')])
