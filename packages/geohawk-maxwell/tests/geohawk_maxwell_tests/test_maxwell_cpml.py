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

"""CPML machinery, from the 1-D coefficient arrays up to the reverse-time tools.

This file is the safety net for refactor (3) of CODE_REVIEW_maxwell_devito.md: the CPML setup is
copy-pasted FIVE times (TM / type0 / type1 / two workspace builders) and is about to be folded
into one shared builder that must reproduce today's numbers bit for bit. Every duplicated line is
therefore pinned here at the level where it can break:

  unit level      compute_cpml_1d_arrays invariants (inertness, exact mirrors, kappa profile) and
                  the build_pml_field_regions partition (disjoint + exact cover) -- pure numpy,
                  no devito Operator, milliseconds;
  solver level    type0 vs type1 agreement WITH the PML engaged (never compared before -- all the
                  consistency tests ran pml_width=0), the production kappa_max=7 + a_max path
                  (never run in pytest before), partial faces, and the cpml_plus_extra=0 escape
                  hatch (asserted to REPRODUCE the old '+'-face asymmetry, proving the switch
                  actually switches);
  reverse tools   a miniature of the effective-boundary reconstruction QC (band save + reverse to
                  rest at t=0) and post-stack RTM through BOTH workspace builders.

Tolerances follow the house rule: measured healthy baseline x ~1e3, and ~1e3 below the bug each
one guards against. Baselines measured 2026-07-13 on the RTX 3090 (openacc, fp64).

The checks that call a reverse-time wavefield reconstruction (boundary band, checkpoint or hybrid)
were moved unchanged to test_maxwell_cpml_reconstruction.py on 2026-10-16, so that a release
without the reconstruction tools can still ship this file. The shared helpers stay here.
"""
import numpy as np
import pytest

from GeoHawk.testing.tinycase import MD, EPS0, MU0, ricker, tiny  # noqa: F401  (register the fixture only for these Maxwell tests)

from GeoHawk.testing.maxwell_cpml_fixtures import (  # noqa: F401  (moved by toolbox P1-d; used by this file and its importers)
    FACES6,
    _write_case)

# --- solver-level tolerances (healthy baselines in the comments) ---
VARIANTS_AGREE = 1e-12     # type0 vs type1, PML engaged: measured 1.3e-15 (kappa=1 and 7)
PML_FACE = 1e-8            # transverse +/- face equality: same budget as test_maxwell_symmetry
OLD_BUG_FLOOR = 1e-4       # plus_extra=0 must reproduce the old bug: measured 1.5e-3 here

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


# =====================================================================================
# 1-D coefficient arrays (pure numpy)
# =====================================================================================
def _arrays(N=40, width=8, *, minus=True, plus=True, shift=0.0, kappa_max=1.0, a_max=1.0,
            kappa_power=None):
    """One axis with GPR-like numbers; dt from the tiny-case CFL."""
    dx, eps_r = 0.03, 3.2
    c0 = 1.0 / np.sqrt(EPS0 * MU0)
    dt = 0.4 * dx / (c0 * np.sqrt(3))
    return MD.compute_cpml_1d_arrays(N, width, dx, minus, plus, c0 / np.sqrt(eps_r),
                                     eps_r * EPS0, dt, 3.0, 1e-5, a_max, 1.0, shift=shift,
                                     kappa_max=kappa_max, kappa_power=kappa_power)


def test_1d_inert_outside_the_pml():
    """Between the two slabs kappa=1, b=1, c=0 EXACTLY (psi never changes there), for both
    stagger shifts and with every knob turned on. This is what makes the interior update exact."""
    N, w = 40, 8
    for shift in (0.0, 0.5):
        k, b, c = _arrays(N, w, shift=shift, kappa_max=7.0, a_max=1.0)
        inner = np.s_[w:N - w - 1]     # the HALF '+' profile correctly starts one cell early
        assert np.all(k[inner] == 1.0) and np.all(b[inner] == 1.0) and np.all(c[inner] == 0.0)


def test_1d_width_zero_and_no_faces_are_fully_inert():
    for kwargs in (dict(width=0), dict(minus=False, plus=False)):
        k, b, c = _arrays(40, 8, shift=0.5, kappa_max=7.0, **kwargs) \
            if "width" not in kwargs else _arrays(40, kwargs["width"], shift=0.5, kappa_max=7.0)
        assert np.all(k == 1.0) and np.all(b == 1.0) and np.all(c == 0.0)


def test_1d_single_face_leaves_the_other_side_inert():
    N, w = 40, 8
    for shift in (0.0, 0.5):
        k, b, c = _arrays(N, w, minus=True, plus=False, shift=shift, kappa_max=7.0)
        assert np.all(k[w:] == 1.0) and np.all(b[w:] == 1.0) and np.all(c[w:] == 0.0)
        k, b, c = _arrays(N, w, minus=False, plus=True, shift=shift, kappa_max=7.0)
        cut = N - w - (1 if shift else 0)      # HALF support starts one cell inside the slab
        assert np.all(k[:cut] == 1.0) and np.all(b[:cut] == 1.0) and np.all(c[:cut] == 0.0)


def test_1d_node_profile_mirror_is_bit_exact():
    """A NODE sample at i and its mirror at N-1-i sit at the same depth -> identical values."""
    N, w = 40, 8
    for arr in _arrays(N, w, shift=0.0, kappa_max=7.0, a_max=1.0):
        assert np.array_equal(arr, arr[::-1])


def test_1d_half_profile_mirror_is_bit_exact():
    """The '+'-face fix at array level (2026-07-12). A HALF sample at index i sits at i+1/2, so
    its mirror is index N-2-i (not N-1-i): the profiles must satisfy arr[i] == arr[N-2-i], and the
    cell ONE INSIDE the '+' slab (N-w-1, depth shift/w) must be in the sigma support -- exactly
    the cell the old loop left at zero, making every '+' face reflect 1.8x more than '-'."""
    N, w = 40, 8
    k, b, c = _arrays(N, w, shift=0.5, kappa_max=7.0, a_max=1.0)
    for arr in (k, b, c):
        assert np.array_equal(arr[:N - 1], arr[N - 2::-1])
    assert c[N - w - 1] != 0.0 and b[N - w - 1] != 1.0     # the once-missing cell


def test_1d_kappa_profile():
    N, w = 40, 8
    k1, _, _ = _arrays(N, w, shift=0.0, kappa_max=1.0)
    assert np.all(k1 == 1.0)                                # bit-exactly disabled
    k7, b7, c7 = _arrays(N, w, shift=0.0, kappa_max=7.0, kappa_power=2.5)
    assert k7.min() == 1.0 and k7.max() == 7.0
    assert k7[0] == 7.0 and k7[N - 1] == 7.0                # maximum at the outer walls
    assert np.all(np.diff(k7[:w]) <= 0)                     # monotone into the domain
    assert np.all((b7 > 0) & (b7 <= 1.0)) and np.all(c7 <= 0.0)


# =====================================================================================
# PML staircase partition (pure python)
# =====================================================================================
def _rasterize(region, shape):
    m = np.zeros(shape, dtype=bool)
    idx = []
    for j, n in enumerate(shape):
        s = region._spec.get(j, ("full",))
        if s[0] == "full":
            idx.append(np.arange(n))
        elif s[0] == "left":
            idx.append(np.arange(s[1]))
        elif s[0] == "right":
            idx.append(np.arange(n - s[1], n))
        else:                                   # ('middle', lo, hi)
            idx.append(np.arange(s[1], n - s[2]))
    m[np.ix_(*idx)] = True
    return m


def _shell_mask(shape, width, faces, labels, plus_extra):
    m = np.zeros(shape, dtype=bool)
    grids = np.indices(shape)
    for j, lab in enumerate(labels):
        if f"{lab}-" in faces:
            m |= grids[j] < width
        if f"{lab}+" in faces:
            m |= grids[j] >= shape[j] - (width + plus_extra)
    return m


@pytest.mark.parametrize("faces,labels,shape", [
    (FACES6, ("x", "y", "z"), (20, 21, 22)),
    (("z-", "z+"), ("x", "y", "z"), (20, 21, 22)),          # GPR-style partial faces
    (("x-", "y+"), ("x", "y", "z"), (20, 21, 22)),          # asymmetric corner case
    (("x-", "x+", "z-", "z+"), ("x", "z"), (25, 26)),       # the 2D TM layout
])
@pytest.mark.parametrize("plus_extra", [0, 1])
def test_staircase_partition_is_disjoint_and_covers_the_shell(faces, labels, shape, plus_extra):
    """The psi Inc runs once per PML cell iff the face regions tile the shell exactly --
    an overlap double-counts psi (wrong physics), a gap skips the correction (reflects)."""
    regions = MD.build_pml_field_regions(6, faces, axis_names=labels, plus_extra=plus_extra)
    masks = [_rasterize(r, shape) for r in regions]
    union = np.zeros(shape, dtype=bool)
    for m in masks:
        assert not np.any(union & m), "staircase regions overlap"
        union |= m
    assert np.array_equal(union, _shell_mask(shape, 6, faces, labels, plus_extra))


def test_staircase_empty_cases():
    assert MD.build_pml_field_regions(0, FACES6) == []
    assert MD.build_pml_field_regions(6, ()) == []


# =====================================================================================
# Solver level (devito Operators; parameters chosen to share the compile cache with
# test_maxwell_symmetry where possible)
# =====================================================================================
def _pair(tr, i, j):
    return float(np.abs(tr[:, i] - tr[:, j]).max() / np.abs(tr).max())


SIX = lambda c, off: [(c + off, c, c), (c - off, c, c),
                      (c, c + off, c), (c, c - off, c),
                      (c, c, c + off), (c, c, c - off)]


def _run6(tiny, pde, nt=300, extra=None, faces=FACES6):
    N = 21
    c = N // 2
    tr, _ = tiny.run(pde, (N, N, N), (c, c, c), SIX(c, 6), comp="Ey",
                     pml_width=6, pml_faces=faces, nt=nt, wavelet_cycles=6.0,
                     extra_dfd=extra)
    return tr


@_cluster_only
def test_type0_and_type1_agree_with_the_pml_engaged(tiny):
    """The consistency suite only ever compared the variants at pml_width=0; this pins them
    against each other THROUGH the absorber (same discrete physics, different psi buffering)."""
    a = _run6(tiny, "maxwell_equations_CPML_type0")
    b = _run6(tiny, "maxwell_equations_CPML_type1")
    rel = np.linalg.norm(a - b) / np.linalg.norm(a)
    assert rel < VARIANTS_AGREE, f"type0 vs type1 with PML engaged: rel {rel:.3e}"


@_cluster_only
def test_production_kappa_and_alpha_path(tiny):
    """kappa_max=7 (+ the a_max term) is the PRODUCTION configuration and had never executed in
    pytest. Both variants must stay finite, agree with each other, and keep the transverse
    '-'/'+' faces absorbing equally."""
    extra = dict(pml_kappa_max=7.0, pml_kappa_power=2.5, pml_a_max=1.0, pml_n=1.0)
    a = _run6(tiny, "maxwell_equations_CPML_type0", extra=extra)
    b = _run6(tiny, "maxwell_equations_CPML_type1", extra=extra)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    rel = np.linalg.norm(a - b) / np.linalg.norm(a)
    assert rel < VARIANTS_AGREE, f"kappa=7: type0 vs type1 rel {rel:.3e}"
    for tr in (a, b):
        assert _pair(tr, 0, 1) < PML_FACE       # +/-x
        assert _pair(tr, 4, 5) < PML_FACE       # +/-z
    # kappa must actually be ON in this run: it changes the late-time field (else the dFD
    # key silently stopped reaching the solver).
    ref = _run6(tiny, "maxwell_equations_CPML_type1")
    assert np.linalg.norm(b - ref) / np.linalg.norm(ref) > 1e-6


@_cluster_only
def test_partial_faces_z_only(tiny):
    """PML on z-/z+ only, hard walls elsewhere (a GPR-like configuration; never tested).
    One run, two windows. With z-only faces the grid is NOT padded in x/y, so the hard x walls
    sit at 10 cells and their dispersion PRECURSORS (which outrun the main front) pollute the
    probes long before the ~78-step geometric contact: the +/-x window is therefore a budgeted
    bound, not an exact one (measured healthy: 1.3e-8 at 60 steps, growing to 4.8e-5 by 90).
    Over the full record the two z faces -- the only absorbers -- must absorb equally
    (measured healthy: 1.4e-11)."""
    tr = _run6(tiny, "maxwell_equations_CPML_type1", faces=("z-", "z+"))
    assert _pair(tr[:60], 0, 1) < 1e-6          # +/-x before the hard-wall precursors matter
    assert _pair(tr, 4, 5) < PML_FACE           # +/-z through the PML, full record
    assert np.all(np.isfinite(tr))


@_cluster_only
def test_partial_faces_z_only_in_air(tiny):
    """As test_partial_faces_z_only, with eps_r = 1 (O140 air arm: before O140 the eps_r = 3.2
    fixture's layer was damped 3.2x too hard, which hid the '+'-face defect fixed by O137; in
    air the pre-O137 code read 1.2e-6 on the full six-face shell). Only the z pair is asserted: in air the
    hard x walls' precursors arrive sqrt(3.2) times sooner, so the +/-x window above does not
    carry over."""
    N = 21
    c = N // 2
    tr, _ = tiny.run("maxwell_equations_CPML_type1", (N, N, N), (c, c, c), SIX(c, 6), comp="Ey",
                     pml_width=6, pml_faces=("z-", "z+"), nt=300, wavelet_cycles=6.0, eps_r=1.0)
    assert _pair(tr, 4, 5) < PML_FACE           # +/-z through the PML, full record
    assert np.all(np.isfinite(tr))


@_cluster_only
def test_plus_extra_zero_reproduces_the_old_asymmetry(tiny):
    """cpml_plus_extra=0 is the documented escape hatch back to the pre-2026-07-12 boundary.
    It must RUN, and it must actually reproduce the old '+'-face bug (transverse +/- asymmetry
    ~2e-3) -- if this ever goes quiet, the switch has stopped reaching the psi regions."""
    tr = _run6(tiny, "maxwell_equations_CPML_type1", extra=dict(cpml_plus_extra=0))
    assert np.all(np.isfinite(tr))
    assert _pair(tr, 0, 1) > OLD_BUG_FLOOR, "plus_extra=0 no longer changes the boundary"


def test_tm_mode_with_production_kappa(tiny):
    """2D TM + kappa_max=7: the four probes stay symmetric through the PML."""
    N = 21
    c = N // 2
    probes = [(c + 6, 0, c), (c - 6, 0, c), (c, 0, c + 6), (c, 0, c - 6)]
    tr, _ = tiny.run("maxwell_equations_CPML_TM_mode", (N, 1, N), (c, 0, c), probes,
                     comp="Ey", pml_width=4, pml_faces=("x-", "x+", "z-", "z+"), nt=300,
                     wavelet_cycles=6.0,
                     extra_dfd=dict(pml_kappa_max=7.0, pml_kappa_power=2.5))
    assert np.all(np.isfinite(tr))
    for i, j in ((0, 1), (2, 3), (0, 2)):
        assert _pair(tr, i, j) < PML_FACE


def test_tm_mode_with_production_kappa_in_air(tiny):
    """As test_tm_mode_with_production_kappa, with eps_r = 1 (O140 air arm; pre-O137 code read
    6.3e-6 here)."""
    N = 21
    c = N // 2
    probes = [(c + 6, 0, c), (c - 6, 0, c), (c, 0, c + 6), (c, 0, c - 6)]
    tr, _ = tiny.run("maxwell_equations_CPML_TM_mode", (N, 1, N), (c, 0, c), probes,
                     comp="Ey", pml_width=4, pml_faces=("x-", "x+", "z-", "z+"), nt=300,
                     wavelet_cycles=6.0, eps_r=1.0,
                     extra_dfd=dict(pml_kappa_max=7.0, pml_kappa_power=2.5))
    assert np.all(np.isfinite(tr))
    for i, j in ((0, 1), (2, 3), (0, 2)):
        assert _pair(tr, i, j) < PML_FACE


# =====================================================================================
# Setup guardrails (no operator)
# =====================================================================================
def _dispersion_case(cycles, nt=300, dx=0.03, eps_r=9.0):
    c0 = 1.0 / np.sqrt(EPS0 * MU0)
    dt = 0.4 * dx / (c0 * np.sqrt(3))
    g = MD.Grid(shape=(24, 24, 24), spacing=(dx, dx, dx), nt=nt, dt=dt)
    m = MD.MaterialGrid(np.full((24, 24, 24), eps_r * EPS0), np.full((24, 24, 24), MU0),
                        np.zeros((24, 24, 24)), spacing=(dx, dx, dx))
    src = MD.AcquisitionPhysicalSpace(
        locations=[[12 * dx] * 3], waveforms={"Ez": ricker(nt, dt, cycles=cycles)}, dt=dt, nt=nt)
    return g, m, src


def test_dispersion_guardrail_warns_on_coarse_grid():
    """An under-resolved run must SAY so: dispersion artifacts look like geology, so this
    warning is the only place the mistake is catchable (review item 5, 2026-07-13)."""
    with pytest.warns(UserWarning, match="dispersion"):
        g, m, s = _dispersion_case(cycles=4.0)
        ppw = MD.check_grid_dispersion(g, m.velocity, s, FD_space_order=4)
    assert ppw < 5.0


def test_dispersion_guardrail_silent_on_resolved_grid():
    import warnings as _w
    with _w.catch_warnings():
        _w.simplefilter("error")
        g, m, s = _dispersion_case(cycles=60.0)
        ppw = MD.check_grid_dispersion(g, m.velocity, s, FD_space_order=4)
    assert ppw > 5.0


@pytest.mark.parametrize("pde", ["maxwell_equations_CPML_type0",
                                 "maxwell_equations_CPML_type1"])
@_cluster_only
def test_poststack_rtm_smoke_and_symmetry(tiny, tmp_path, pde):
    """Post-stack RTM drives _build_maxwell_cpml_workspace (the ONLY pytest coverage of the two
    workspace builders -- refactor targets 4 and 5). A single zero-offset trace at the centre of
    the surface must migrate to an image that is x<->mirror symmetric about the trace."""
    N, NT = 21, 90     # N odd: the trace column IS the grid's mirror axis
    dx = 0.03
    c0v = 1.0 / np.sqrt(EPS0 * MU0)
    dt = 0.4 * dx / (c0v * np.sqrt(3))
    c0 = _write_case(tmp_path, N, NT, dt, dx, comp="Ey")
    from GeoHawk.testing.tinycase import PDE_MAP
    solver = MD.MaxwellDevito(grid=MD.Grid.load(str(tmp_path / "g.npz")),
                              materials=MD.MaterialGrid.load(str(tmp_path / "m.npz")),
                              pde_type=PDE_MAP[pde], space_order=4,
                              pml=MD.PMLParams(width=6, faces=tuple(FACES6), R_0=1e-5, power=3.0),
                              dtype="float64")

    Acq = MD.AcquisitionPhysicalSpace
    data = Acq(locations=[[c0 * dx, c0 * dx, 2 * dx]],
               waveforms={"Ey": ricker(NT, dt, cycles=24.0)}, dt=dt, nt=NT)
    W = MD.WavefieldParams(
        components=["Ey"], time_snapshot_indexes=[NT], spatial_step_interval=(1, 1, 1),
        storage="memory")
    image = solver.poststack_rtm(sparse_injections=[data],
                                 wavefield_extractions=[W]).wavefield_extractions[0]["Ey"][0]

    assert np.all(np.isfinite(image)) and np.abs(image).max() > 0
    mirr = image[::-1, :, :]
    asym = np.abs(image - mirr).max() / np.abs(image).max()
    assert asym < 1e-9, f"{pde}: post-stack image lost x-mirror symmetry: {asym:.3e}"
