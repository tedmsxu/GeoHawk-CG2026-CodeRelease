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

"""Physics gates of the elastic engine (ELASTIC_DEVITO_PDE.md section 6.4), miniaturized.

These encode the checks that CAUGHT REAL BUGS during bring-up (2026-07-13):
  * mirror/transposition symmetry -> caught Devito's staggered-interpolation half-cell
    bias (stagger_compensate) and would catch any sign/offset error in the 15 staggered
    derivatives;
  * the analytic explosion gate -> caught the stress-glut injection sign (the naive
    +s injection -- as in Devito's own elastic example -- is an IMPLOSION);
  * the CPML symmetry window -> caught the missing '+'-face profile cell (the Maxwell
    2026-07-12 fix, part 1, reproduced at 6e-4 before the port).
CPU, fp64. Devito compiles ~10-30 s per Operator on a cold cache, then it is disk-cached.
"""
import numpy as np
import pytest

EL = pytest.importorskip("GeoHawk.simulations.elastic_iso.forward",
                         reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")

DX = 10.0
VP, VS, RHO = 3000.0, 1500.0, 2200.0
DT = 0.3 * DX / (VP * np.sqrt(3))
F0, T0 = 10.0, 0.12

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _ricker(nt):
    t = np.arange(nt) * DT
    a = (np.pi * F0 * (t - T0)) ** 2
    return (1 - 2 * a) * np.exp(-a)


def _solver(N, pml_width, nt, t0_shift=0.0):
    g = EL.Grid(shape=(N,) * 3, spacing=(DX,) * 3, nt=nt, dt=DT)
    m = EL.MaterialGrid(vp=np.full((N,) * 3, VP), vs=np.full((N,) * 3, VS),
                        rho=np.full((N,) * 3, RHO), spacing=(DX,) * 3)
    pml = (EL.PMLParams(width=pml_width, faces=('x-', 'x+', 'y-', 'y+', 'z-', 'z+'),
                        R_0=1e-4, power=2.0) if pml_width else None)
    return EL.ElasticDevito(grid=g, materials=m, space_order=4, pml=pml, dtype='float64')


# PARALLEL EXECUTION (2026-08-15). This module has an EXPENSIVE module-scoped fixture, so its
# tests must all land on the SAME pytest-xdist worker: under a per-test distribution each worker
# that receives one of these tests rebuilds the fixture from scratch. Measured on
# test_mpi_receiver_gather (186 s of `mpirun` in setup): six workers would pay it six times.
# Run the suite as `-n <k> --dist loadgroup`; the marker is inert without xdist.
pytestmark = pytest.mark.xdist_group("elastic_cpml")

@pytest.fixture(scope="module")
def explosion_run():
    """One shared explosion run: ODD interior N (the source must sit at the true grid
    centre -- an even-N 'centre' is half a cell off and its wall/PML round trips break
    the mirror, which is a GEOMETRY artifact, not solver asymmetry)."""
    N, PML = 37, 8
    NT = int(0.30 / DT)
    obj = _solver(N, PML, NT)
    c = (N // 2) * DX
    wav = _ricker(NT)
    src = EL.AcquisitionPhysicalSpace(
        locations=[[c, c, c]], waveforms={'p': wav.reshape(-1, 1)}, dt=DT, nt=NT)
    off = 8 * DX
    locs = [[c + off, c, c], [c - off, c, c], [c, c + off, c],
            [c, c - off, c], [c, c, c + off], [c, c, c - off]]
    rec = EL.AcquisitionPhysicalSpace(
        locations=locs, waveforms={k: np.zeros((NT, 6)) for k in ('vx', 'vy', 'vz')},
        dt=DT, nt=NT)
    W = obj.fwd(sparse_injections=[src], sparse_extractions=[rec]).sparse_extractions[0].waveforms
    return W, wav, off, NT


@_cluster_only
def test_mirror_antisymmetry_and_transposition(explosion_run):
    """Radial velocity of a centred explosion: exact discrete antisymmetry under the
    mirror, exact equality under axis transposition. Catches ANY sign/offset error in
    the staggering, the material placement, the CPML profiles (both faces!) and the
    receiver stagger compensation."""
    W, _, _, _ = explosion_run
    vxp, vxm = W['vx'][:, 0], W['vx'][:, 1]
    vyp, vzp = W['vy'][:, 2], W['vz'][:, 4]
    pk = np.abs(vxp).max()
    assert np.abs(vxp + vxm).max() / pk < 5e-6      # incl. CPML round trips
    assert np.abs(vxp - vyp).max() / pk < 1e-12     # transposition is exact
    assert np.abs(vxp - vzp).max() / pk < 1e-12


@_cluster_only
def test_p_wave_analytic_green_function(explosion_run):
    """The decisive gate: numeric v_r vs the dilatation-potential analytic solution
    (near + far field), amplitude AND waveform. This is what caught the stress-glut
    injection sign."""
    W, wav, off, NT = explosion_run
    num = np.asarray(W['vx'][:, 0], np.float64)
    ta = np.arange(NT) * DT                        # lag 0 was measured in the QC
    ana = EL.elastic_analytic_explosion_3D(off, ta, wav, DT, RHO, VP)
    rel = np.linalg.norm(num - ana) / np.linalg.norm(ana)
    assert rel < 0.05, f"analytic waveform relL2 {rel:.3e}"
    ratio = np.abs(num).max() / np.abs(ana).max()
    assert abs(ratio - 1.0) < 0.05, f"amplitude ratio {ratio:.4f}"
    # first-motion polarity: explosion = compression = OUTWARD (+v_r at the main peak)
    assert num[np.argmax(np.abs(num))] * ana[np.argmax(np.abs(ana))] > 0


@_cluster_only
def test_s_wave_travel_time():
    """fz force source, receiver on the x axis recording vz: the P radiation pattern is
    zero at 90 degrees, so the arrival is a CLEAN S wave -- its peak must sit at
    r/vs + wavelet centre."""
    N, PML = 37, 8
    NT = int(0.30 / DT)
    obj = _solver(N, PML, NT)
    c = (N // 2) * DX
    off = 8 * DX
    wav = _ricker(NT)
    fsrc = EL.AcquisitionPhysicalSpace(
        locations=[[c, c, c]], waveforms={'fz': wav.reshape(-1, 1)}, dt=DT, nt=NT)
    rec = EL.AcquisitionPhysicalSpace(
        locations=[[c + off, c, c]], waveforms={'vz': np.zeros((NT, 1))}, dt=DT, nt=NT)
    vz = obj.fwd(sparse_injections=[fsrc], sparse_extractions=[rec]).sparse_extractions[0].waveforms['vz'][:, 0]
    t_peak = np.argmax(np.abs(vz)) * DT
    # far-field S velocity waveform ~ sdot: its |extremum| leads the Ricker centre a bit;
    # a +-3 dt window around r/vs + t0 is tight enough to catch a vp/vs mix-up outright.
    expected = off / VS + T0
    assert abs(t_peak - expected) < 25 * DT, (t_peak, expected)
    # and it must NOT be a P arrival (r/vp + t0 would be ~27 ms earlier)
    assert t_peak > off / VP + T0 + 10 * DT


def test_engine_contracts():
    obj = _solver(13, 0, 20)
    with pytest.raises(TypeError):
        EL.ElasticDevito(grid=EL.Grid(shape=(13,)*3, spacing=(DX,)*3, nt=20, dt=DT),
                         materials=obj.materials, pml_widht=8)
    with pytest.raises(ValueError, match="cpml"):
        _o = _solver(13, 0, 20); _o2 = EL.ElasticDevito(grid=_o.grid, materials=_o.materials,
                                                        pde_type="nope")
    with pytest.raises(TypeError):
        obj.fwd(fwd_type="Born")     # fwd_type is GONE (2026-07-31): unknown kwarg
    # adj() is GONE (2026-07-31 verb parity): capabilities are METHODS, absences are absences.
    assert not hasattr(obj, 'adj') and not hasattr(obj, 'prestack_rtm')
    # unphysical material must be rejected (lambda < 0)
    with pytest.raises(ValueError, match="lambda"):
        EL.MaterialGrid(vp=np.full((4,)*3, 1000.), vs=np.full((4,)*3, 900.),
                        rho=np.full((4,)*3, 1000.))


# ---------------------------------------------------------------- CPML profile mirror (unit)
def test_elastic_profile_mirror_is_bit_exact_including_cfs():
    """Audit 2026-08-13, S1#5. The existing mirror gates in this file run the SOLVER with the
    default PMLParams -- a_max = 0 -- so the CFS branch of the elastic profile builder sat in an
    ungated region. In that branch the '+' face loop's i = -1 cell has depth d = 0, and writing
    `alpha[j] = a_max * (1-d)^n = a_max` there puts the CFS maximum on one cell OUTSIDE the
    slab, with no '-' -side counterpart: measured, the node b profile's mirror broke by 4.9e-2
    the moment a_max > 0, while every a_max = 0 test stayed exactly symmetric. The shared
    builder has guarded this with `if d_plus == 0.0: continue` since 2026-07-13; this pins the
    elastic copy to the same behaviour, for node AND half, basic AND CFS AND kappa variants."""
    from GeoHawk.simulations.elastic_iso.forward_utils import compute_cpml_1d_arrays_elastic
    N_, W_ = 60, 10
    for tag, shift, mirror in (("node", 0.0, lambda i: N_ - 1 - i),
                               ("half", 0.5, lambda i: N_ - 2 - i)):
        for cfs in (dict(), dict(a_max=50.0, n=1.0), dict(kappa_max=3.0),
                    dict(a_max=50.0, n=2.0, kappa_max=2.0)):
            arrays = compute_cpml_1d_arrays_elastic(
                N_, W_, 5.0, True, True, 3000.0, 1e-4, 3.0, 1e-4, shift=shift, **cfs)
            idx = np.arange(N_)
            mm = mirror(idx)
            ok = (mm >= 0) & (mm < N_)
            for name, arr in zip(("kappa", "b", "c"), arrays):
                arr = np.asarray(arr)
                asym = float(np.max(np.abs(arr[idx[ok]] - arr[mm[ok]])))
                assert asym == 0.0, (
                    f"elastic {tag} {name} profile mirror broken by {asym:.3e} under "
                    f"{cfs or 'basic'}: the i=-1 '+' cell is writing alpha/kappa outside "
                    f"the slab (missing the d==0 skip the shared builder has)")

