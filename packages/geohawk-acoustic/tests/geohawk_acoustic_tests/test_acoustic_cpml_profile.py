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

"""The acoustic CPML profile gates -- the mirror invariant the other engines already had.

WHY THIS EXISTS (audit 2026-08-13, finding S1#1). The acoustic engine carried its own copy of
the CPML 1-D profile builder, and that copy predated two fixes that the shared builder
(`devito_utils.compute_cpml_1d_arrays`) received on 2026-07-12/13:

1. the '+' face loop must start at i = -1: a STAGGERED (shift=0.5) sample at j = N-width-1 sits
   half a cell INSIDE the sigma support, and leaving it at sigma = 0 makes sigma JUMP at every
   '+' interface while the '-' interface stays smooth. Measured on Maxwell at the time: the '+'
   faces reflected 1.77x more than the '-' faces. Measured here on the acoustic copy before the
   fix: the '+' slab's innermost staggered b sample was EXACTLY 1.0 (sigma = 0, no absorption)
   while its '-' mirror read 0.999986;
2. the profiles must be built in float64: float32 arrays silently cap the boundary of an fp64
   run at fp32 precision (the shared builder's comment says exactly this).

The fix converged the acoustic builder onto the shared one (a thin wrapper passing
c_max = v_max, eps_bg = EPSILON_0, under which the two formulations are algebraically
identical term by term). These gates pin all of it.

Why the mirror is the right invariant: with both faces enabled, the physical problem is exactly
symmetric under x -> L - x, so the '-' and '+' profiles must be EXACT mirrors -- node samples
about the domain centre, staggered samples with the one-cell index shift that staggering
implies. Any asymmetry is a registration error of the kind that produced the 1.77x reflection
imbalance, and the mirror catches it without running a single wave.
"""
import numpy as np
import pytest

MD = pytest.importorskip("GeoHawk.simulations.acoustic.forward",
                         reason="needs devito; run in GH_venv_M with the tree's PYTHONPATH")
from GeoHawk.simulations.acoustic.forward_utils import compute_cpml_1d_arrays_acoustic
from GeoHawk.simulations.devito_utils import compute_cpml_1d_arrays  # noqa: E402

N, W, DX, V, DT, P, R0 = 60, 10, 5.0, 3000.0, 1.0e-4, 3.0, 1.0e-4
EPS0 = 8.8541878128e-12


def _profiles(shift, **kw):
    return compute_cpml_1d_arrays_acoustic(N, W, DX, True, True, V, DT, P, R0,
                                           shift=shift, **kw)


@pytest.mark.parametrize("tag,shift", [("node", 0.0), ("half", 0.5)])
@pytest.mark.parametrize("cfs", [dict(), dict(a_max=50.0, n=1.0), dict(kappa_max=3.0)],
                         ids=["basic", "alpha", "kappa"])
def test_acoustic_profile_mirror_is_bit_exact(tag, shift, cfs):
    """Class A. The '-' and '+' profiles must be exact mirrors, for every array and for the
    basic, CFS-alpha and kappa-stretched variants alike.

    A NODE sample i mirrors to N-1-i; a HALF sample (at i+1/2) mirrors to N-2-i. That one-cell
    difference is not bookkeeping pedantry -- it is the same half-cell the '+' face fix is
    about, and using the wrong mapping here would make this gate pass on broken profiles."""
    arrays = _profiles(shift, **cfs)
    mirror = (lambda i: N - 1 - i) if tag == "node" else (lambda i: N - 2 - i)
    idx = np.arange(N)
    m = mirror(idx)
    ok = (m >= 0) & (m < N)
    for name, a in zip(("kappa", "b", "c"), arrays):
        a = np.asarray(a)
        asym = float(np.max(np.abs(a[idx[ok]] - a[m[ok]])))
        assert asym == 0.0, (
            f"{tag} {name} profile is not an exact '-'/'+' mirror (max asym {asym:.3e}, "
            f"variant {cfs or 'basic'}). The classic cause is the '+' face loop not starting "
            f"at i = -1, which leaves the innermost staggered sample unabsorbing.")


def test_acoustic_profiles_are_float64():
    """The boundary of an fp64 acoustic run must not be silently capped at fp32 precision.
    (Devito casts down to sim_dtype on assignment, so fp32 runs are unaffected either way.)"""
    for shift in (0.0, 0.5):
        for a in _profiles(shift):
            assert np.asarray(a).dtype == np.float64, (
                f"profile dtype {np.asarray(a).dtype}; the shared builder's comment explains "
                f"why float32 here silently caps an fp64 run's boundary accuracy")


def test_acoustic_builder_equals_the_shared_builder():
    """The convergence itself, pinned: the acoustic builder must be the shared builder under
    c_max = v_max, eps_bg = EPSILON_0 -- bitwise, so any future drift between the two copies
    (the state this suite found them in) fails loudly rather than accumulating silently."""
    for shift in (0.0, 0.5):
        for cfs in (dict(a_max=0.0, n=1.0), dict(a_max=50.0, n=2.0),
                    dict(a_max=0.0, n=1.0, kappa_max=2.0)):
            ours = _profiles(shift, **{k: v for k, v in cfs.items() if k != 'n'} |
                             ({'n': cfs['n']} if 'n' in cfs else {}))
            shared = compute_cpml_1d_arrays(
                N, W, DX, True, True, V, EPS0, DT, P, R0,
                cfs.get('a_max', 0.0), cfs.get('n', 1.0), shift=shift,
                kappa_max=cfs.get('kappa_max', 1.0))
            for name, a, b in zip(("kappa", "b", "c"), ours, shared):
                assert np.array_equal(np.asarray(a), np.asarray(b)), (
                    f"acoustic {name} (shift={shift}, {cfs}) differs from the shared builder: "
                    f"the two copies have drifted again")


def test_the_plus_face_innermost_staggered_sample_absorbs():
    """The specific cell the bug lived in, asserted directly: at shift=0.5 the sample at
    j = N-W-1 sits half a cell inside the '+' sigma support, so its b must be < 1 (absorbing).
    Before the fix it was exactly 1.0 -- a one-cell hole in the absorber at every '+' face."""
    _, b, _ = _profiles(0.5)
    j = N - W - 1
    assert np.asarray(b)[j] < 1.0, (
        f"b[{j}] == 1.0: the innermost staggered '+' sample does not absorb -- the "
        f"range(width) loop bug is back")


def test_acoustic_boundary_reflection_is_face_symmetric():
    """Class B, and the PHYSICAL gate for the '+' face machinery. A uniform 1D medium with PML on
    both x faces is exactly symmetric under x -> L - x, so the boundary reflection recorded at
    two receivers placed symmetrically about the source must be the same on both sides.

    THE PROFILE FIX ALONE DOES NOT PASS THIS. Measured before the subdomain fix: '-' face
    -96.2 dB, '+' face -77.7 dB -- an 18.5 dB asymmetry -- and IDENTICAL numbers with the old
    and the fixed profile builder, because the one profile cell the builder fix restores carries
    sigma ~ (0.05)^3 * sigma_max, which is unmeasurable. The actual mechanism is the same one
    Maxwell fixed on 2026-07-12: the '+' PML SUBDOMAIN was one cell short for STAGGERED fields,
    so the A/phi sample at N-width-1+1/2 -- half a cell inside the sigma support -- never ran
    its memory update. The fix is `plus_extra`, exactly as in maxwell/elastic; on the widened
    cell the NODE coefficients are b=1, c=0, so the node update there is a no-op and only the
    staggered fields gain the missing absorption."""
    import GeoHawk.simulations.acoustic.forward as ACx
    N, DXe, V, We = 401, 5.0, 3000.0, 10
    DTe, NTe = 4.0e-4, 1900
    Ce, OFF = N // 2, 40
    t = np.arange(NTe) * DTe
    f0 = 25.0
    t0 = 1.5 / f0
    aa = (np.pi * f0 * (t - t0)) ** 2
    wav = ((1 - 2 * aa) * np.exp(-aa)).astype(np.float64)[:, None]
    shape = (N, 1, 1)
    m = ACx.MaterialGrid(velocity=np.ones(shape) * V, density=2000.0,
                         spacing=(DXe,) * 3, origin=(0.0,) * 3)
    g = ACx.Grid(shape=shape, spacing=(DXe,) * 3, origin=(0.0,) * 3, nt=NTe, dt=DTe)
    obj = ACx.AcousticDevito(grid=g, materials=m, space_order=4, dtype='float64',
                             pml=ACx.PMLParams(width=We, faces=('x-', 'x+'),
                                               R_0=1e-4, power=3.0))
    Acq = ACx.AcquisitionPhysicalSpace
    src = Acq(locations=[[Ce * DXe, 0.0, 0.0]], waveforms={'p': wav}, dt=DTe, nt=NTe)
    rec = Acq(locations=[[(Ce - OFF) * DXe, 0.0, 0.0], [(Ce + OFF) * DXe, 0.0, 0.0]],
              waveforms={'p': np.zeros((NTe, 2))}, dt=DTe, nt=NTe)
    tr = np.asarray(obj.fwd(sparse_injections=[src],
                            sparse_extractions=[rec]).sparse_extractions[0].waveforms['p'],
                    dtype=np.float64)
    t_dir = OFF * DXe / V + t0
    t_ref = (2 * (Ce - We) - OFF) * DXe / V + t0
    direct = np.max(np.abs(tr[: int((t_dir + 0.06) / DTe)]), axis=0)
    late = np.max(np.abs(tr[int((t_ref - 0.02) / DTe):]), axis=0)
    db = 20 * np.log10(late / direct)
    asym = float(db[1] - db[0])
    print(f"\nacoustic boundary reflection: x- {db[0]:.1f} dB, x+ {db[1]:.1f} dB, "
          f"asymmetry {asym:+.1f} dB")
    assert abs(asym) < 2.0, (
        f"the '+' face reflects {asym:+.1f} dB differently from the '-' face in an exactly "
        f"symmetric problem. Before the plus_extra fix this read +18.5 dB: the staggered A/phi "
        f"sample half a cell inside the '+' sigma support was outside the PML subdomain and "
        f"never ran its memory update.")
    assert db.max() < -85.0, (
        f"boundary reflection {db.max():.1f} dB is out of budget (was -96/-78 dB pre-fix; both "
        f"faces should sit near -96 dB after)")
