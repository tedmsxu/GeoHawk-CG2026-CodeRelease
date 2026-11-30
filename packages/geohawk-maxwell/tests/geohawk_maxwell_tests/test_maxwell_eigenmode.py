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

"""The discrete-eigenmode identity for the Maxwell engine.

WHY THIS EXISTS. `fwd(wavefield_injections=[PlaneWaveInjection(kind='plane_wave', ...)])` seeds
two components at two different half-steps: the field at level 0 and its leapfrog partner at level
-1/2, the latter carrying a phase `+omega*dt/2`. The only gate on that path
(`test_plane_wave_injection_seeds_the_cosine`) asserts that the t=0 frame equals the analytic
cosine and that the last frame differs from the first. Neither statement can tell whether what was
seeded is an EIGENMODE of the scheme -- so the half-step, its sign, and whether `omega` is the
continuum or the discrete frequency were all unfalsifiable.

The elastic engine's equivalent gate (G4.1) found two real errors on exactly this path: a velocity
seeded a full step off (residual 0.1182 against a predicted omega*dt of 0.1183 -- the number named
its own cause), and a mode built from the continuum wavenumber instead of the platform's
9-digit-rounded one, which caps the identity at 1e-9 instead of 1e-15.

WHAT AN EIGENMODE GATE ASSERTS, AND WHY IT IS DIFFERENT IN KIND. The discretised scheme has its own
exact plane-wave solutions: replace each spatial derivative by its Fourier symbol (the modified
wavenumber `ktilde` of the staggered stencil at that order) and the leapfrog gives

    (2/dt) sin(omega*dt/2) = c * |ktilde|.

Seeded with THAT frequency, the scheme propagates the mode with no dispersion error and no
truncation error at all: the only residual is floating-point round-off. So the gate asserts an
IDENTITY at ~1e-15, not a convergence at ~1e-3. There is nowhere for an error to hide in a
tolerance twelve orders of magnitude tighter than the physics.

N = 1 AND N LARGE, both. A wrong seed fails at N = 1 and tells you immediately it is the seeding;
a wrong stencil grows with N. A test that fits a frequency to a long record conflates the two.
"""
import numpy as np
import pytest

MD = pytest.importorskip("GeoHawk.simulations.maxwell.forward",
                         reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")
import GeoHawk.simulations.maxwell.forward as MX                      # noqa: E402
from GeoHawk.containers import PlaneWaveInjection                    # noqa: E402

from GeoHawk.testing.vti_reference import dispersion as DISP                           # noqa: E402

EPS0, MU0 = 8.8541878128e-12, 1.25663706212e-6
C0 = 1.0 / np.sqrt(EPS0 * MU0)

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _dependence_reach(order, steps):
    """How many cells from the domain edge the zero pad can have influenced after ``steps`` steps.

    Why not the physical light cone (c*dt/dx cells per step, the rule used before EIGENMODE-TRIM,
    2026-10-21)? A finite-difference scheme does not know the speed of light; it only knows which
    neighbours each update reads. In one leapfrog step the electric field reads the magnetic
    field within order/2 cells, then the magnetic field reads that new electric field within
    another order/2 cells -- so the set of cells that can feel the edge grows by ``order`` cells
    per full step, in every direction. Measured in STAGGER-COORDS-FIX (probe_trim_clone.log):
    the light-cone trim let the edge leak into the window at 6.1e-6 (order 2, 8 steps), and even
    an order/2-per-step trim left 2.4e-11 at order 8. ``steps*order`` is the exact discrete
    dependence domain, so the window below is clean by construction, not because the leaked
    tail happens to be small; the +2 is a safety margin for the half-cell staggering.

    The zero pad sits on all six faces, so the same reach applies to y and z, not only to the
    propagation direction x."""
    return int(steps) * int(order) + 2


def _cube_cells(reach):
    """Cells per axis: the trimmed band on both sides plus 8 interior cells left to compare."""
    return 2 * int(reach) + 8


def _eigenmode_residual(order, ppw, steps, nt_pad=2, dx=0.05):
    """Seed the EXACT discrete plane wave, march ``steps``, and return the residual against the
    analytic discrete mode, measured only where no boundary can have been felt.

    The medium is uniform and there is no absorbing layer (`pde_type='no_bc'`), so the only thing
    that can disturb the mode is the domain edge, where the stencil reads the zero pad. That
    influence spreads by the stencil's reach, ``order`` cells per step (see `_dependence_reach`),
    so the comparison window is trimmed by that dependence domain on every axis -- computed, not
    guessed -- and the grid is sized so that 8 cells per axis remain after the trim."""
    dt = 0.4 * dx / (C0 * np.sqrt(3.0))
    kx = 2.0 * np.pi / (ppw * dx)
    # The DISCRETE frequency: the stencil's own Fourier symbol, at the platform's 9-digit weights
    # (D-19), then the leapfrog relation. Using the continuum omega = c*kx here is precisely the
    # error this gate exists to catch, and it is invisible in a t=0 check.
    ktil = DISP.platform_modified_wavenumber(kx, dx, order)
    omega = DISP.frequency_from_modified(C0 * ktil, dt)
    eta = np.sqrt(MU0 / EPS0)
    amp = 2.5

    reach = _dependence_reach(order, steps)
    n = ny = nz = _cube_cells(reach)
    shape, sp = (n, ny, nz), (dx,) * 3
    nt = int(steps) + nt_pad
    grid = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=nt, dt=dt)
    mats = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0),
                           sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    # `no_bc`: the bare Yee update, with no CPML memory variables in the equations at all. This
    # became usable on 2026-08-12, when the propagator was taught to read dFD['initial_field'];
    # before that it silently returned zeros, which is how that defect was found.
    sol = MX.MaxwellDevito(grid=grid, materials=mats, pde_type='no_bc', space_order=order,
                           pml=None, dtype='float64')
    pw = PlaneWaveInjection(component='Ey', partner='Hz', k=(kx, 0.0, 0.0), kind='plane_wave',
                            amplitude=amp, omega=float(omega), eta=float(eta))
    W = MX.WavefieldParams(components=['Ey'], time_snapshot_indexes=[int(steps)],
                                           spatial_step_interval=(1, 1, 1), storage='memory')
    got = sol.fwd(wavefield_injections=[pw], wavefield_extractions=[W]).wavefield_extractions[0]
    frame = np.asarray(got['Ey'][0], dtype=np.float64)

    # Ey sits at (i, j+1/2, k) in the Yee cell, so its x coordinate is an INTEGER node.
    x = (np.arange(n) * dx)[:, None, None]
    want = amp * np.cos(kx * x - omega * steps * dt) * np.ones((1, ny, nz))

    sl = tuple(slice(reach, -reach) for _ in range(3))
    assert frame[sl].size > 0, "the causal trim consumed the whole domain; use fewer steps"
    return float(np.max(np.abs(frame[sl] - want[sl]))) / amp


@pytest.mark.parametrize("order", [2, 4, 8])
@pytest.mark.parametrize("ppw", [8.0, 16.0])
@_cluster_only
def test_maxwell_discrete_eigenmode_identity(order, ppw):
    """Class A. The seeded mode must be an EXACT solution of the discrete scheme."""
    r1 = _eigenmode_residual(order, ppw, steps=1)
    rN = _eigenmode_residual(order, ppw, steps=12)
    print(f"\nMaxwell eigenmode order {order} ppw {ppw:g}: N=1 {r1:.2e}, N=12 {rN:.2e}")
    assert r1 < 1e-12, (
        f"the SEED is not an eigenmode of the scheme: residual {r1:.2e} after a SINGLE step. At "
        f"N=1 the stencil has barely acted, so this is the seeding -- the half-step phase on the "
        f"partner, its sign, or omega taken from the continuum instead of the discrete relation.")
    assert rN < 1e-11, (
        f"the mode is an exact seed but does not PROPAGATE exactly: {r1:.2e} at N=1 grows to "
        f"{rN:.2e} at N=12, so the error is in the update, not the seed.")


@_cluster_only
def test_the_continuum_frequency_is_not_an_eigenmode():
    """The inverted assertion. Seeding with the CONTINUUM omega = c*k instead of the discrete one
    must fail the gate above -- otherwise the gate is not testing what it claims.

    This is the fault that a t=0 cosine check cannot see at all: the seeded frame is identical
    either way, and only the propagation reveals it. The residual should be of the order of the
    scheme's own dispersion error, i.e. some 1e11 times the identity."""
    order, ppw, steps, dx = 4, 8.0, 12, 0.05
    dt = 0.4 * dx / (C0 * np.sqrt(3.0))
    kx = 2.0 * np.pi / (ppw * dx)
    eta, amp = np.sqrt(MU0 / EPS0), 2.5
    omega_wrong = C0 * kx                       # the continuum relation

    # Same window rule as the discrete mode (`_dependence_reach`), so 'bad' and 'good' are read
    # on identical, edge-free cells and differ only in the seeded frequency.
    reach = _dependence_reach(order, steps)
    n = ny = nz = _cube_cells(reach)
    shape, sp = (n, ny, nz), (dx,) * 3
    grid = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=steps + 2, dt=dt)
    mats = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0),
                           sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
    sol = MX.MaxwellDevito(grid=grid, materials=mats, pde_type='cpml', space_order=order,
                           pml=MX.PMLParams(width=0, faces=()), dtype='float64')
    pw = PlaneWaveInjection(component='Ey', partner='Hz', k=(kx, 0.0, 0.0), kind='plane_wave',
                            amplitude=amp, omega=float(omega_wrong), eta=float(eta))
    W = MX.WavefieldParams(components=['Ey'], time_snapshot_indexes=[steps],
                                           spatial_step_interval=(1, 1, 1), storage='memory')
    got = sol.fwd(wavefield_injections=[pw], wavefield_extractions=[W]).wavefield_extractions[0]
    frame = np.asarray(got['Ey'][0], dtype=np.float64)
    x = (np.arange(n) * dx)[:, None, None]
    want = amp * np.cos(kx * x - omega_wrong * steps * dt) * np.ones((1, ny, nz))
    sl = tuple(slice(reach, -reach) for _ in range(3))
    bad = float(np.max(np.abs(frame[sl] - want[sl]))) / amp
    good = _eigenmode_residual(order, ppw, steps=steps)
    print(f"\nMaxwell continuum-omega fault: residual {bad:.2e} against the discrete mode's "
          f"{good:.2e} ({bad / max(good, 1e-300):.1e}x)")
    assert bad > 1e4 * good, (
        f"seeding the continuum frequency gave {bad:.2e} against the discrete mode's {good:.2e}; "
        f"the gate cannot tell an eigenmode from a merely plausible plane wave")


def test_every_pde_type_honours_wavefield_injections_or_refuses_them():
    """The contract, gated. FIXED 2026-08-12; this test replaces the one that characterised the bug.

    `initial_field` used to be called by only two of the five Maxwell propagators -- `CPML_type1`
    (the production `cpml`) and `CPML_TM_mode`. `without_BC`, `lossy` and `CPML_type0` never read
    `dFD['initial_field']`, so `fwd(wavefield_injections=[...])` on those three was accepted by the
    facade, recorded in dFD, and then silently dropped: the field came back EXACTLY zero, with no
    error and no warning.

    Section 5.4 of the architecture doc names this failure mode for EXTRACTION channels -- computed
    but never wired, so the caller gets a `None` and a `TypeError` on the next line. In the
    INJECTION direction it is worse, because what comes back is a perfectly well-formed array of
    zeros: nothing downstream can tell. It surfaced only because the eigenmode gate was first
    written against `no_bc` and measured a residual of exactly 1.0 -- which is what comparing a
    cosine against zeros gives.

    THE CONTRACT IS 'HONOUR OR REFUSE', not 'honour'. `cpml_type0` is deprecated and deliberately
    does NOT gain the seeder; it raises instead. A deprecated path that silently ignores a channel
    is indistinguishable from a working one."""
    n, dx = 32, 0.05
    dt = 0.4 * dx / (C0 * np.sqrt(3.0))
    shape, sp = (n, 16, 16), (dx,) * 3
    kx = 2.0 * np.pi / (8.0 * dx)
    amp = 2.5
    x = (np.arange(n) * dx)[:, None, None]

    def seed(pde):
        grid = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=3, dt=dt)
        mats = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0),
                               sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
        sol = MX.MaxwellDevito(grid=grid, materials=mats, pde_type=pde, space_order=4,
                               pml=MX.PMLParams(width=0, faces=()), dtype='float64')
        pw = PlaneWaveInjection(component='Ey', k=(kx, 0.0, 0.0), amplitude=amp)
        W = MX.WavefieldParams(components=['Ey'], time_snapshot_indexes=[0],
                                               spatial_step_interval=(1, 1, 1), storage='memory')
        got = sol.fwd(wavefield_injections=[pw], wavefield_extractions=[W])
        return np.asarray(got.wavefield_extractions[0]['Ey'][0], dtype=np.float64)

    want = amp * np.cos(kx * x) * np.ones((1, 16, 16))
    sl = (slice(3, -3),) * 3
    for pde in ('cpml', 'no_bc', 'lossy'):
        frame = seed(pde)
        err = float(np.max(np.abs(frame[sl] - want[sl]))) / amp
        print(f"\n{pde:8s} seeds the plane wave: {err:.2e}")
        assert err < 1e-13, (
            f"pde_type={pde!r} did not seed the field it was handed ({err:.2e}). A peak of exactly "
            f"zero means the propagator never read dFD['initial_field'] -- the original bug.")

    with pytest.raises(ValueError, match="does not implement wavefield_injections"):
        seed('cpml_type0')


def test_every_pde_type_honours_or_refuses_every_channel(tmp_path):
    """Audit 2026-08-13, S2#7/#8. The `wavefield_injections` silent drop (fixed 2026-08-12) was
    not one bug but a PATTERN: `run_forward`'s dispatch passes each propagator only the channels
    its signature takes, and Python swallows the rest without a sound. Measured before the fix:
    `no_bc` + boundary_extractions returned normally with ZERO band files while
    `res.boundary_extractions` handed the user's params object back as if it had been filled;
    `lossy` with and without source_hilbert=True produced BITWISE identical output.

    The contract is HONOUR OR REFUSE, per channel, per pde_type:
      boundary_extractions        -> cpml, tm honour; no_bc, lossy refuse (type0 honours)
      frequency_wavefield_...     -> cpml, tm honour; no_bc, lossy, cpml_type0 refuse
      source_hilbert              -> cpml honours; everyone else refuses
    Refusal must be a raise naming the channel -- not a normal return with missing results."""
    n, dx = 24, 0.05
    dt = 0.4 * dx / (C0 * np.sqrt(3.0))
    shape, sp = (n, 16, 16), (dx,) * 3
    nt = 8
    wav = np.zeros((nt, 1)); wav[2, 0] = 1.0

    def sol(pde):
        grid = MX.Grid(shape=shape, spacing=sp, origin=(0.0,) * 3, nt=nt, dt=dt)
        mats = MX.MaterialGrid(epsilon=np.full(shape, EPS0), mu=np.full(shape, MU0),
                               sigma=np.zeros(shape), spacing=sp, origin=(0.0,) * 3)
        return MX.MaxwellDevito(grid=grid, materials=mats, pde_type=pde, space_order=4,
                                pml=MX.PMLParams(width=4, faces=('x-', 'x+')), dtype='float64')
    Acq = MX.AcquisitionPhysicalSpace
    src = lambda: Acq(locations=[[12 * dx, 8 * dx, 8 * dx]], waveforms={'Ey': wav},
                      dt=dt, nt=nt)

    from GeoHawk.containers import (BoundaryBandParams,
                                       WavefieldFrequencyParams as FQP)

    def bw(): return BoundaryBandParams(directory=str(tmp_path / 'b'), base_filename='bb')

    def fq(): return FQP(components=['Ey'], frequencies=[1.0 / (nt * dt)])

    cases = [
        ('no_bc', 'boundary_extractions', dict(boundary_extractions=[bw()])),
        ('lossy', 'boundary_extractions', dict(boundary_extractions=[bw()])),
        ('no_bc', 'frequency_wavefield_extractions',
         dict(frequency_wavefield_extractions=[fq()])),
        ('lossy', 'frequency_wavefield_extractions',
         dict(frequency_wavefield_extractions=[fq()])),
        ('cpml_type0', 'frequency_wavefield_extractions',
         dict(frequency_wavefield_extractions=[fq()])),
        ('no_bc', 'source_hilbert', dict(source_hilbert=True)),
        ('lossy', 'source_hilbert', dict(source_hilbert=True)),
        ('cpml_type0', 'source_hilbert', dict(source_hilbert=True)),
    ]
    silent = []
    for pde, channel, kw in cases:
        try:
            sol(pde).fwd(sparse_injections=[src()], **kw)
        except (ValueError, NotImplementedError):
            continue                       # refused loudly: the contract is met
        silent.append(f"{pde} + {channel}")
    assert not silent, (
        "these pde_type/channel combinations were ACCEPTED and silently did nothing "
        "(no propagator reads them):\n  " + "\n  ".join(silent) +
        "\n  A channel the facade accepts must be honoured or refused; silence is the one "
        "behaviour the caller cannot detect.")

