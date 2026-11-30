# SPDX-License-Identifier: AGPL-3.0-or-later
# This file is part of GeoHawk (AGPL-3.0-or-later; see the LICENSE file at the repository root).
"""Gates for the slab-psi type2 generation (2026-08-19): 'tm_cpml_type2' (2D TM) and
'cpml_type2' (3D), the psi stored on the PMLSubDomains' own SubDimensions instead of
full-grid arrays. NAMING RULING: the aliases 'cpml'/'tm' FLOAT to one member of their
family -- today the single-slot type3 members (half the field memory) ('cpml_type3', 'tm_cpml_type3'), see test_tm_cpml_type3.py -- and
test_aliases_resolve_to_the_type2_members pins the alias contract.

Prototype + trap ledger: workspace test_devito_TM_cpml_type2 (five devito traps T1-T5;
the O(1)-wrong failure modes are all SILENT, so these gates are the only tripwire).
Contract: cpml_type2 == 'tm_cpml_type1' physics at machine precision (NOT bit-identical -- the
per-axis Inc split changes the PML-corner summation order), psi allocation shrinks to
the slabs, and all three reconstruction routes work on it.

The checks that call a reverse-time wavefield reconstruction (boundary band, checkpoint or hybrid)
were moved unchanged to test_maxwell_cpml_type2_reconstruction.py on 2026-10-16, so that a release
without the reconstruction tools can still ship this file. The shared helpers stay here.
"""
import numpy as np
import pytest
import GeoHawk.simulations.maxwell.forward as MD

from GeoHawk.testing.maxwell_cpml_type2_fixtures import (  # noqa: F401  (moved by toolbox P1-d; used by this file and its importers)
    DX,
    EPS0,
    MU0,
    N,
    N3,
    NT,
    NT3,
    P,
    W3,
    _W,
    _bh,
    _case,
    _case3d,
    _truth)


# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def test_cpml_type2_workspace_psi_are_slabs():
    """Structural gate: the type2 workspace's psi really are SubDimension slab arrays
    (a fraction of the full-grid allocation), and the 'tm' workspace is untouched."""
    from GeoHawk.simulations.maxwell.forward_propagators import build_tm_cpml_workspace
    sizes = {}
    for pde in ('tm_cpml_type1', 'tm_cpml_type2'):
        sol, _, _ = _case(pde)
        eng = sol()
        ws = build_tm_cpml_workspace(dict(eng._dFD), eng.grid, eng.materials, np.float64)
        psi = ws['state_fields'][3:]
        sizes[pde] = sum(int(f.data_with_halo.nbytes) for f in psi)
        is_slab = [any(getattr(d, 'is_Sub', False) for d in f.dimensions) for f in psi]
        assert all(is_slab) == (pde == 'tm_cpml_type2')
    assert sizes['tm_cpml_type2'] < sizes['tm_cpml_type1'] / 2, sizes


def test_cpml_type2_forward_matches_tm():
    """Physics gate: receiver traces equal 'tm' at machine precision (not bitwise --
    the per-axis Inc split reorders the PML-corner sums)."""
    traces = {}
    for pde in ('tm_cpml_type1', 'tm_cpml_type2'):
        sol, src, dt = _case(pde)
        rx = MD.AcquisitionPhysicalSpace(
            locations=[[40 * DX, 0.0, 35 * DX]], waveforms={"Ey": np.zeros((NT, 1))},
            dt=dt, nt=NT)
        res = sol().fwd(sparse_injections=[src], sparse_extractions=[rx])
        traces[pde] = np.asarray(res.sparse_extractions[0].waveforms['Ey'], dtype=np.float64)
    a, c = traces['tm_cpml_type1'], traces['tm_cpml_type2']
    rel = np.abs(a - c).max() / np.abs(a).max()
    assert np.abs(a).max() > 0
    assert rel < 1e-12, f"cpml_type2 forward deviates from tm: rel {rel:.3e}"


# --------------------------------------------------------------------------------------
# Channels orthogonal to the psi layout ("in theory zero risk" -- which is exactly what
# T4/T5 were, so they get gates): poststack, on-the-fly DFT, plane-wave injection.
# --------------------------------------------------------------------------------------

def test_cpml_type2_poststack_matches_tm():
    """poststack_rtm routes through build_tm_cpml_workspace by PDE_type, so cpml_type2
    must migrate a zero-offset section to the same image as 'tm' (machine precision)."""
    x_tr = np.arange(6, 56, 7) * DX
    t = np.arange(NT)
    sec = np.zeros((NT, len(x_tr)))
    for kk in range(len(x_tr)):                       # arbitrary but deterministic section
        d0 = 40 + 9 * kk
        a = ((t - d0) / 12.0) ** 2
        sec[:, kk] = (1 - 2 * a) * np.exp(-a)
    images = {}
    for pde in ('tm_cpml_type1', 'tm_cpml_type2'):
        sol, _, dt = _case(pde)
        data = MD.AcquisitionPhysicalSpace(
            locations=np.stack([x_tr, np.zeros(len(x_tr)), np.zeros(len(x_tr))], axis=1),
            waveforms={"Ey": sec}, dt=dt, nt=NT)
        res = sol().poststack_rtm(
            sparse_injections=[data],
            wavefield_extractions=[_W('Ey', [NT])])
        images[pde] = np.squeeze(np.asarray(res.wavefield_extractions[0]['Ey'][0],
                                            dtype=np.float64))
    a, c = images['tm_cpml_type1'], images['tm_cpml_type2']
    rel = np.abs(a - c).max() / np.abs(a).max()
    assert np.abs(a).max() > 0
    assert rel < 1e-12, f"cpml_type2 poststack image deviates from tm: rel {rel:.3e}"


def test_cpml_type2_frequency_extraction_matches_tm():
    """The on-the-fly DFT accumulators live on the E/H field_map, not on psi -- but the
    operator they ride is the type2 one, so the transform must still match 'tm'."""
    from GeoHawk.containers import WavefieldFrequencyParams as FP
    spectra = {}
    for pde in ('tm_cpml_type1', 'tm_cpml_type2'):
        sol, src, dt = _case(pde)
        freqs = [3.0 / (NT * dt), 5.0 / (NT * dt)]    # on the DFT grid: no leakage warning
        res = sol().fwd(sparse_injections=[src],
                        frequency_wavefield_extractions=[FP(components=['Ey'],
                                                            frequencies=freqs)])
        spectra[pde] = np.asarray(res.frequency_wavefield_extractions[0]['Ey'])
    a, c = spectra['tm_cpml_type1'], spectra['tm_cpml_type2']
    rel = np.abs(a - c).max() / np.abs(a).max()
    assert np.abs(a).max() > 0
    assert rel < 1e-12, f"cpml_type2 DFT deviates from tm: rel {rel:.3e}"


def test_cpml_type2_plane_wave_injection_matches_tm():
    """fwd(wavefield_injections=[PlaneWaveInjection...]) on the TM plane. With no PML the
    slab workspace holds ZERO psi arrays and the equations degenerate to the identical
    whole-grid leapfrog, so this is also the degenerate-geometry gate: bitwise equality."""
    n, dx = 32, 0.05
    c0 = 1.0 / np.sqrt(EPS0 * MU0)
    dt = 0.4 * dx / (c0 * np.sqrt(3))
    kx = 2.0 * np.pi / (8.0 * dx)
    frames = {}
    for pde in ('tm_cpml_type1', 'tm_cpml_type2'):
        g = MD.Grid(shape=(n, 1, n), spacing=(dx,) * 3, nt=12, dt=dt)
        m = MD.MaterialGrid(epsilon=np.full((n, 1, n), EPS0), mu=np.full((n, 1, n), MU0),
                            sigma=np.zeros((n, 1, n)), spacing=(dx,) * 3)
        sol = MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                               pml=MD.PMLParams(width=0, faces=()), dtype='float64')
        pw = MD.PlaneWaveInjection(component='Ey', k=(kx, 0.0, 0.0), amplitude=1.5)
        res = sol.fwd(wavefield_injections=[pw], wavefield_extractions=[_W('Ey', [10])])
        frames[pde] = np.asarray(res.wavefield_extractions[0]['Ey'][0], dtype=np.float64)
    assert np.abs(frames['tm_cpml_type1']).max() > 0
    assert np.array_equal(frames['tm_cpml_type1'], frames['tm_cpml_type2']), \
        "with zero PML the two layouts must be the SAME operator, bit for bit"


# --------------------------------------------------------------------------------------
# MPI: the slab-psi march itself distributes correctly (measured); the raw checkpoint
# kind must REFUSE >1 rank (its layout bakes in the global slab shape).
# --------------------------------------------------------------------------------------
import os as _os
import shutil as _shutil
import subprocess as _subprocess
import sys as _sys
from pathlib import Path as _Path

_DRIVERS = _Path(__file__).resolve().parent / "mpi_drivers"

mpi_required = pytest.mark.skipif(
    _shutil.which('mpirun') is None or
    __import__('importlib').util.find_spec('mpi4py') is None,
    reason="needs mpirun and mpi4py (the project's own `hpc` extra)")


def _mpirun_type2(nranks, out, timeout=900):
    """Clean-environment mpirun, same recipe (and the same reasons) as
    test_mpi_receiver_gather._mpirun: strip every DEVITO_*/CUDA_* var, pin the CPU
    backend, and forward the pinned set explicitly (OpenMPI does not inherit)."""
    env = {k: v for k, v in _os.environ.items()
           if not k.startswith(('DEVITO_', 'CUDA_'))}
    pinned = {'DEVITO_MPI': '1', 'DEVITO_LANGUAGE': 'openmp', 'DEVITO_PLATFORM': 'cpu64',
              'DEVITO_LOGGING': 'ERROR', 'OMP_NUM_THREADS': '2'}
    env.update(pinned)
    # '--bind-to none': do not tie the ranks to fixed cores (Open MPI 4 puts every 1- or 2-rank run on cores 0 and 1),
    # so concurrent mpiruns do not crowd onto two cores; see test_mpi_receiver_gather._mpirun.
    cmd = ['mpirun', '--oversubscribe', '--bind-to', 'none', '-n', str(nranks), '--quiet']
    for k, v in pinned.items():
        cmd += ['-x', f'{k}={v}']
    cmd += [_sys.executable, str(_DRIVERS / 'driver_cpml_type2.py'), str(out)]
    r = _subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    assert r.returncode == 0, (
        f"driver_cpml_type2 at {nranks} rank(s) exited {r.returncode}\n"
        f"--- stdout ---\n{r.stdout[-3000:]}\n--- stderr ---\n{r.stderr[-3000:]}")
    assert out.exists(), f"driver produced no output\n{r.stdout[-2000:]}"
    return np.load(out)


@mpi_required
# nranks=3 RESTORED 2026-08-31: it was removed 2026-08-24 because the topology guard
# refused a 3-split on a PML axis (the middle-form Inc collapse, MPI_3RANK_COLLAPSE.md).
# The anchored-Inc fix retired that guard (see test_slab_psi_topology_accepts_any_split),
# so the 3-rank march is legal again -- and it is exactly the decomposition that puts a
# rank in the middle of the PML axis, i.e. the case the fix must keep numerically exact
# (campaign reading 2026-08-31: rel_l2 = rel_mx = 0.0 vs type1 at 2 and 3 ranks).
@pytest.mark.parametrize("nranks", [1, 2, 3])
def test_cpml_type2_mpi_march_matches_tm_and_raw_kind_refuses(tmp_path, nranks):
    """Two MPI contracts in one launch (mpirun is the expensive part):

    (1) the slab-psi march distributes correctly -- global checksums equal 'tm' under
        the same decomposition (measured 2026-08-19: identical to 14 digits at 1/2/3
        ranks; at realistic rank counts a PML slab sits inside one rank's block).
    (2) PackedCheckpointStore ACCEPTS ('raw', shape) kinds at >1 rank (debt (1) of
        changelog (v), cleared): kinds carry each rank's LOCAL slab view, so per-rank
        pack/restore is faithful; the end-to-end capture+replay referee is
        test_mpi_receiver_gather[maxwell_checkpoint].

    (3) a SINGLE-receiver fwd gathers a sane trace at every rank count -- the
        npoint=1 edge crashed every engine until 2026-08-19 (an empty rank's sparse
        ownership arrives as slice(0, -1)); the encoding itself is pinned by
        test_mpi_receiver_gather.test_empty_rank_ownership_encoding_is_normalised."""
    d = _mpirun_type2(nranks, tmp_path / f'c2mpi{nranks}.npz')
    l2_tm, l2_t2 = float(d['l2_tm']), float(d['l2_t2'])
    mx_tm, mx_t2 = float(d['mx_tm']), float(d['mx_t2'])
    assert l2_tm > 0 and mx_tm > 0
    assert abs(l2_tm - l2_t2) / l2_tm < 1e-12, (l2_tm, l2_t2)
    assert abs(mx_tm - mx_t2) / mx_tm < 1e-12, (mx_tm, mx_t2)
    assert float(d['mx_1rx']) > 0 and np.isfinite(float(d['l2_1rx'])), \
        "single-receiver gather returned an empty/degenerate trace"
    # TM_CPML_TYPE3 G1': the single-slot generation marches the same decomposition bitwise (per rank)
    assert int(d['slots3']) == 1 and int(d['slots2']) == 2, (int(d['slots2']), int(d['slots3']))
    assert int(d['t3_live']) == 1, "the type2 MPI arm is identically zero: no resolution"
    assert int(d['t3_equal']) == 1, f"tm_cpml_type3 MPI march differs from tm_cpml_type2 at {nranks} rank(s)"
    if nranks > 1:
        assert int(d['raw_ok']) == 1, \
            "PackedCheckpointStore refused a raw kind at >1 rank -- debt (1) regressed"


@_cluster_only
def test_cpml_type2_3d_forward_matches_type1():
    """3D physics gate, symmetric AND asymmetric geometry: an Ey frame near the end of
    the run equals explicit cpml_type1 at machine precision."""
    for faces, layered in ((('x-', 'x+', 'y-', 'y+', 'z-', 'z+'), False),
                           (('x-', 'y+', 'z-'), True)):
        frames = {}
        for pde in ('cpml_type1', 'cpml_type2'):
            sol, src, _ = _case3d(pde, faces=faces, layered=layered)
            res = sol().fwd(sparse_injections=[src], wavefield_extractions=[_W('Ey', [NT3])])
            frames[pde] = np.asarray(res.wavefield_extractions[0]['Ey'][0], dtype=np.float64)
        a, c = frames['cpml_type1'], frames['cpml_type2']
        rel = np.abs(a - c).max() / np.abs(a).max()
        assert np.abs(a).max() > 0
        assert rel < 1e-12, f"3D cpml_type2 deviates from cpml_type1 ({faces}): rel {rel:.3e}"


@_cluster_only
def test_cpml_type2_3d_source_hilbert_matches_type1():
    """The alias flip's hard prerequisite: cpml_type2 must HONOUR source_hilbert. Mixed
    layout (primary slab psi + full-grid psi on the Hilbert companion): the up/down
    decomposed traces equal explicit cpml_type1 at machine precision."""
    traces = {}
    for pde in ('cpml_type1', 'cpml_type2'):
        sol, src, dt = _case3d(pde)
        rx = MD.AcquisitionPhysicalSpace(
            locations=[[28 * DX, 20 * DX, 26 * DX]], waveforms={"Ey": np.zeros((NT3, 1))},
            dt=dt, nt=NT3)
        res = sol().fwd(sparse_injections=[src], sparse_extractions=[rx], source_hilbert=True)
        traces[pde] = {c: np.asarray(v, dtype=np.float64)
                       for c, v in res.sparse_extractions[0].waveforms.items()}
    keys = set(traces['cpml_type1']) & set(traces['cpml_type2'])
    assert any('down' in k or 'up' in k for k in keys), \
        f"source_hilbert produced no decomposed traces (keys: {sorted(keys)})"
    sc = np.abs(traces['cpml_type1']['Ey']).max()
    assert sc > 0
    for k in sorted(keys):
        dd = np.abs(traces['cpml_type1'][k] - traces['cpml_type2'][k]).max()
        assert dd / sc < 1e-12, f"source_hilbert trace {k!r} deviates: rel {dd/sc:.3e}"


def test_aliases_resolve_to_the_type2_members():
    """'cpml' and 'tm' float to one member of their family (naming ruling 2026-08-19).

    The name is historical: since item 18 'cpml' and since TM_CPML_TYPE3 (2026-10-18, user ruling)
    'tm' resolve to the single-slot type3 members, not to type2. Kept under its old name so the
    test id does not change; the assertions are the current ones."""
    sol3, _, _ = _case3d('cpml')
    assert sol3().pde_type == 'cpml_type3'      # item 18: the alias floats to single-slot
    sol2, _, _ = _case('tm')
    assert sol2().pde_type == 'tm_cpml_type3'   # TM_CPML_TYPE3: the 2-D alias follows the same rule
    assert sol2()._dFD.get('time_buffer') == 1 and sol2()._dFD.get('psi_layout') == 'slab'
    # the 3D family refuses singleton-axis grids with a pointer to the TM names
    with pytest.raises(ValueError, match='tm_cpml_type2'):
        _case('cpml_type2')[0]()


@_cluster_only
def test_cpml_type2_footprint_source_matches_type1_3d():
    from GeoHawk.containers import Footprint
    """The dielectric-box absorption regression, pinned forever (2026-08-20).

    A DENSE Gaussian-footprint source (O107: Footprint(method='dense'); gaussian_sigma now
    means the projection footprint) builds a full-grid src_space
    Function; when that array carried no halo, devito silently SHRANK the whole
    operator's iteration maximum, and cpml_type2's middle-form psi-Inc regions --
    whose upper bound is written as a distance from the iteration maximum -- lost
    their innermost space_order+1 PML cells. Result: a reflection floor that made
    the dielectric box 25x worse than type1 while every point-source/initial-field
    gate stayed at machine precision (no halo-less array -> no shrink). This gate
    runs the ONE configuration that class of defect is visible in: footprint source,
    full 3D PML shell, dielectric fill, type1 vs type2 traces. Before the fix this
    differed at 4.6e-3 of peak; after, 3e-15."""
    n, w, nt = 41, 8, 500
    eps_r = 9.0
    c0 = 1.0 / np.sqrt(eps_r * EPS0 * MU0)
    dt = 0.4 * DX / (c0 * np.sqrt(3))
    traces = {}
    for pde in ("cpml_type1", "cpml_type2"):
        g = MD.Grid(shape=(n, n, n), spacing=(DX,) * 3, nt=nt, dt=dt)
        m = MD.MaterialGrid(epsilon=np.full((n, n, n), eps_r * EPS0),
                            mu=np.full((n, n, n), MU0),
                            sigma=np.zeros((n, n, n)), spacing=(DX,) * 3)
        pml = MD.PMLParams(width=w, faces=("x-", "x+", "y-", "y+", "z-", "z+"),
                           R_0=1e-4, power=2.5)
        # off-centre source, footprint on (the defect's one visible mode)
        src = MD.AcquisitionPhysicalSpace(
            locations=[[18 * DX, 22 * DX, 16 * DX]],
            waveforms={"Ez": _bh(nt, dt, c0 / (16 * DX))}, dt=dt, nt=nt,
            footprint=Footprint('gaussian', 2 * DX, method='dense'))   # O107: this canary guards the DENSE grid Function
        rec = MD.AcquisitionPhysicalSpace(
            locations=[[26 * DX, 20 * DX, 24 * DX]],
            waveforms={"Ez": np.zeros((nt, 1))}, dt=dt, nt=nt)
        sol = MD.MaxwellDevito(grid=g, materials=m, pde_type=pde, space_order=4,
                               pml=pml, dtype='float64')
        res = sol.fwd(sparse_injections=[src], sparse_extractions=[rec])
        traces[pde] = np.asarray(res.sparse_extractions[0].waveforms["Ez"],
                                 np.float64)[:, 0]
    scale = np.abs(traces["cpml_type1"]).max()
    rel = np.abs(traces["cpml_type2"] - traces["cpml_type1"]).max() / scale
    assert rel < 1e-12, (
        f"footprint-source type2 vs type1 rel diff {rel:.3e} -- the middle-form "
        f"Inc regions are losing PML cells again (iteration-max shrink?)")


def test_slab_psi_topology_accepts_any_split():
    """The NEW contract (2026-08-31): every topology is accepted for slab-psi type2.

    From 2026-08-23 to 2026-08-31 this test pinned the opposite -- a REFUSAL of any
    >2-split on a PML axis, because the middle-form Inc regions collapsed 12-200x under
    MPI+OpenACC (MPI_3RANK_COLLAPSE.md). The anchored-Inc fix (AnchoredPMLIncRegion)
    removed the middle form and the measured pathology with it (verdict matrix in the
    same ledger: 60.5 s -> 3.9 s at 3 ranks, 2-rank tier and numerics untouched), so the
    formerly-refused topologies below are now positive assertions. Red->green archived in
    GPR_FWI_WORKSPACE/mpi_pml_anchor/evidence/: this exact test FAILS on the pre-
    retirement tree (both pytest.raises arms) and passes after. If a refusal ever comes
    back here, that is a NEW contract -- it needs its own ledger entry, not a revert.
    Tested against a stub distributor, so no mpirun is needed to keep the contract pinned."""
    from GeoHawk.simulations.devito_utils import check_slab_psi_mpi_topology

    class _Dist:
        def __init__(self, topology):
            self.topology = topology
            self.nprocs = 1
            for t in topology:
                self.nprocs *= t

    class _Grid:
        def __init__(self, topology):
            self.distributor = _Dist(topology)

    faces = ('x-', 'x+', 'z-', 'z+')
    # the contract is total: serial, <=2 splits, and >2 splits on any axis all pass;
    # the two closing cases are exactly the ones the retired guard refused.
    for topo in ((1, 1, 1), (2, 2, 1), (2, 2, 2), (1, 3, 1),
                 (3, 1, 1), (2, 1, 3)):
        check_slab_psi_mpi_topology(_Grid(topo), faces, ('x', 'y', 'z'))
