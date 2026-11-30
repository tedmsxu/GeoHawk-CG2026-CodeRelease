# SPDX-License-Identifier: AGPL-3.0-or-later
# This file is part of GeoHawk (AGPL-3.0-or-later; see the LICENSE file at the repository root).
"""Gates for homogeneous (scalar) material declarations in the Maxwell ``MaterialGrid``.

Contract (2026-08-25, step 1 -- container and storage only, no equation change):

* each of ``epsilon``/``mu``/``sigma`` may be a SCALAR (homogeneous) or a 3-D TENSOR
  (heterogeneous), and which one you pass is a DECLARATION;
* the library NEVER inspects a tensor's contents to decide -- a uniformly-valued tensor
  stays heterogeneous, because the caller asked for one. That negative is gated here
  explicitly: it is the whole reason the API is a declaration rather than a heuristic;
* declaring a field homogeneous lets the engine FOLD the affected update coefficients to
  scalars, which is not bit-identical and cannot be -- see below.

WHY THE HOMOGENEOUS GATES ARE BOUNDED AND NOT BIT-IDENTICAL (2026-08-25)
-----------------------------------------------------------------------
Step 1 (container only) WAS bit-identical, and stayed that way. Step 2 folds a coefficient
whose inputs are all homogeneous into a scalar, and that changes the expression tree: with
a Function, Devito inserts the staggered interpolation ``(C[i] + C[i+1])`` and then factors
the resulting 0.5 outward, so the two trees -- algebraically identical -- evaluate in a
different floating-point order.

THE FIRST VERSION OF THIS GATE WAS A LOTTERY, AND SAYING SO IS THE POINT
------------------------------------------------------------------------
It bounded the max drift over FOUR hand-picked receiver traces at 4 ULP of the trace peak.
That number was fitted to one draw of four samples. Moving those four receivers a few cells,
same run, same physics:

    [9,12,15,18] 0.90    [5,8,11,14] 0.61    [10,11,12,13] 2.17    [18,19,20,21] 17.20

0.61 to 17.2 -- the spread of the metric was larger than the quantity it claimed to bound.
It went red in August 2026 when an unrelated change upstream (waveforms no longer truncated
to float32 on their way into an Acquisition) re-rolled the dice to 4.13, and the change had
no causal connection to folding at all. A metric that returns a different number every time,
and carries no information about its own variance, is worse than one with no resolution: it
LOOKS like a measurement.

The fix is not a bigger budget. It is a statistic that does not depend on where you look:
the max over the whole INTERIOR VOLUME, normalised by that volume's peak. Measured across
both engines, both pairings, and three different strip widths:

    tm  musig  6.4 / 6.4 / 6.4        3d  musig  98.5 / 50.9 / 41.9
    tm  ALL    6.3 / 6.3 / 5.5        3d  ALL   390.1 / 390.6 / 390.9

Three of the four are flat to the last digit; ``3d musig`` still carries a boundary tail at
these strip widths (see the wall gate below for why). Worst case 391 ULP = 8.7e-14 relative.

THE BUDGET IS SET BY WHAT IT MUST CATCH, NOT BY WHAT IT HAPPENED TO MEASURE. Rounding noise
lives at ~4e2 ULP; a structural break lives at ~1e8 ULP (the wall effect below, before it is
excluded). Anywhere between those is a valid threshold, so it goes at 1e4: 25x above the
noise so it cannot false-fire, four orders below a structural break so it cannot miss one.

CORRECTION. This file previously claimed the drift was "<= 4 ULP ... seven orders of
magnitude below the ~2e-9 floor Devito imposes by rounding FD weights". Both halves were
wrong: in the interior it is 4-5 orders below that floor, not seven, and at the outer wall
it is 3.1e-8, which is ABOVE the floor rather than below it.

What stays bit-identical, and is gated OUTSIDE pytest by
``BACKUP_pre_kernel_uniform_fold_20260825/BITWISE_CHECK/``: every all-tensor path, i.e.
every existing script and test. Folding fires only where the caller declared uniformity.

The checks that call a reverse-time wavefield reconstruction (boundary band, checkpoint or hybrid)
were moved unchanged to test_uniform_materials_reconstruction.py on 2026-10-16, so that a release
without the reconstruction tools can still ship this file. The shared helpers stay here.
"""
import numpy as np
import pytest

import GeoHawk.simulations.maxwell.forward as MD
from GeoHawk.simulations.maxwell.forward_utils import MaterialGrid

from GeoHawk.testing.uniform_materials_fixtures import (  # noqa: F401  (moved by toolbox P1-d; used by this file and its importers)
    DX,
    EPS0,
    MU0,
    N2,
    NT,
    P,
    _pair,
    _ricker)
SHAPE = (12, 9, 7)
SP = (0.1, 0.1, 0.1)

# O66 second layer (user order 2026-09-04; architect ruling, spec DFT_JACOBIAN_TAYLOR_GATES v2.00): the checks
# in this file marked @_cluster_only (or given the mark per parameter case) advance a three-dimensional
# wavefield. Each was refused by the run-time guard in O66 run 3 (o66/run3_41d00f5_1707, 3d_needs_marker.txt:
# 147 checks in 34 files), so they are measured on the cluster; the mark and the guard share one predicate
# (GeoHawk/testing/three_d_guard.py). Checks here that stay two-dimensional are not marked and keep running locally.
from GeoHawk.testing.three_d_guard import cluster_only_marker  # noqa: E402

_cluster_only = cluster_only_marker()


def _hetero_eps(shape=SHAPE):
    """A genuinely heterogeneous epsilon (a two-layer model)."""
    eps = np.full(shape, 3.2 * EPS0)
    eps[:, :, shape[2] // 2:] = 6.0 * EPS0
    return eps


# --------------------------------------------------------------------------- container

def test_scalar_is_stored_0d_and_reported_uniform():
    m = MaterialGrid(epsilon=_hetero_eps(), mu=MU0, sigma=0.0, spacing=SP)
    assert m.shape == SHAPE
    assert m.mu.shape == () and m.sigma.shape == ()
    assert m.is_uniform('mu') and m.is_uniform('sigma')
    assert not m.is_uniform('epsilon')
    assert m.uniform_fields == ('mu', 'sigma')


def test_a_uniform_VALUED_tensor_stays_heterogeneous():
    """The negative that defines the API: no content inspection, no auto-collapsing."""
    m = MaterialGrid(epsilon=_hetero_eps(), mu=np.full(SHAPE, MU0),
                     sigma=np.zeros(SHAPE), spacing=SP)
    assert not m.is_uniform('mu') and not m.is_uniform('sigma')
    assert m.uniform_fields == ()
    assert m.mu.shape == SHAPE


def test_all_scalar_requires_an_explicit_shape():
    with pytest.raises(ValueError, match="all scalars"):
        MaterialGrid(epsilon=3.2 * EPS0, mu=MU0, sigma=0.0, spacing=SP)
    m = MaterialGrid(epsilon=3.2 * EPS0, mu=MU0, sigma=0.0, spacing=SP, shape=SHAPE)
    assert m.shape == SHAPE and m.uniform_fields == ('epsilon', 'mu', 'sigma')


def test_contradictory_or_mismatched_shapes_are_refused():
    with pytest.raises(ValueError, match="share one shape"):
        MaterialGrid(epsilon=_hetero_eps(), mu=np.full((3, 3, 3), MU0),
                     sigma=0.0, spacing=SP)
    with pytest.raises(ValueError, match="contradicts"):
        MaterialGrid(epsilon=_hetero_eps(), mu=MU0, sigma=0.0, spacing=SP, shape=(3, 3, 3))
    with pytest.raises(ValueError, match="scalar .* or a 3-D tensor"):
        MaterialGrid(epsilon=np.zeros((5, 5)), mu=MU0, sigma=0.0, spacing=SP)


def test_as_array_is_a_free_readonly_view_and_velocity_keeps_its_shape():
    m = MaterialGrid(epsilon=3.2 * EPS0, mu=MU0, sigma=0.0, spacing=SP, shape=SHAPE)
    a = m.as_array('mu')
    assert a.shape == SHAPE
    assert a.base is not None and not a.flags.writeable    # broadcast view, nothing allocated
    assert m.velocity.shape == SHAPE
    np.testing.assert_allclose(m.velocity, 1.0 / np.sqrt(MU0 * 3.2 * EPS0))


def test_materialize_expands_in_place_and_drops_uniformity():
    m = MaterialGrid(epsilon=_hetero_eps(), mu=MU0, sigma=0.0, spacing=SP)
    m.materialize('sigma')
    assert m.sigma.shape == SHAPE and not m.is_uniform('sigma')
    m.sigma[0, 0, 0] = 1.0                                  # writable, unlike as_array
    assert m.is_uniform('mu')                               # untouched fields stay uniform


def test_pad_unpad_leaves_uniform_fields_alone_and_tracks_shape():
    pml = MD.PMLParams(width=3, faces=('x-', 'x+', 'z-', 'z+'))
    eps = _hetero_eps()
    m = MaterialGrid(epsilon=eps.copy(), mu=MU0, sigma=0.0, spacing=SP)
    m.pad_pml(pml)
    assert m.shape == (SHAPE[0] + 6, SHAPE[1], SHAPE[2] + 6) == m.epsilon.shape
    assert m.mu.shape == () and m.sigma.shape == ()         # still free
    m.unpad_pml(pml)
    assert m.shape == SHAPE
    np.testing.assert_array_equal(m.epsilon, eps)           # tensor survives the round trip
    assert m.mu.shape == () and m.sigma.shape == ()


def test_resample_leaves_uniform_fields_alone():
    m = MaterialGrid(epsilon=_hetero_eps(), mu=MU0, sigma=0.0, spacing=SP)
    m.resample((6, 9, 7), method='nearest')
    assert m.shape == (6, 9, 7) == m.epsilon.shape
    assert m.mu.shape == () and m.sigma.shape == ()


@pytest.mark.parametrize("target", [(5, 9, 7), (23, 9, 7), (12, 9, 7)])
def test_resample_does_not_change_the_physical_size_of_the_model(target):
    """Resampling changes the sampling, never the object being sampled.

    The span that must survive is the NODE span (n-1)*d -- the convention
    ``SpatialGrid.extent`` states and the one the Devito grid is built with. Until
    2026-08-25 the spacing was rescaled cell-wise (d*old/new) while the interpolation
    underneath was node-aligned, so a 9 -> 5 resample quietly shrank the model by 10%.
    """
    m = MaterialGrid(epsilon=_hetero_eps(), mu=MU0, sigma=0.0, spacing=SP)
    before = tuple((n - 1) * d for n, d in zip(m.shape, m.spacing))
    m.resample(target, method='trilinear')
    after = tuple((n - 1) * d for n, d in zip(m.shape, m.spacing))
    assert m.shape == target
    np.testing.assert_allclose(after, before, rtol=1e-12,
                               err_msg=f"resample to {target} moved the model's extent")


def test_resample_keeps_the_end_nodes_where_they_were():
    """The other half of the claim above: the interpolation really is node-aligned, so
    'preserve (n-1)*d' is the statement that matches the data and not just a formula."""
    nx = 9
    ramp = np.arange(1.0, nx + 1).reshape(nx, 1, 1) * np.ones((nx, 3, 2))
    m = MaterialGrid(epsilon=ramp * EPS0, mu=MU0, sigma=0.0, spacing=(0.5, 0.5, 0.5))
    m.resample((5, 3, 2), method='trilinear')
    got = np.asarray(m.epsilon)[:, 0, 0] / EPS0
    np.testing.assert_allclose(got[[0, -1]], [1.0, float(nx)], rtol=1e-12)
    assert m.spacing[0] == pytest.approx(0.5 * (nx - 1) / (5 - 1))   # 1.0, not 0.9


def test_resample_leaves_a_singleton_axis_spacing_alone():
    """A 2-D TM model has an axis of length 1: it has no node span, so there is nothing
    to preserve and nothing to divide by."""
    m = MaterialGrid(epsilon=np.ones((8, 1, 8)) * EPS0, mu=MU0, sigma=0.0, spacing=SP)
    m.resample((4, 1, 4), method='trilinear')
    assert m.spacing[1] == SP[1]
    assert m.spacing[0] == pytest.approx(SP[0] * 7 / 3)


@pytest.mark.parametrize("all_uniform", [False, True])
def test_save_load_round_trip_preserves_the_declaration(tmp_path, all_uniform):
    kw = dict(epsilon=3.2 * EPS0, shape=SHAPE) if all_uniform else dict(epsilon=_hetero_eps())
    m = MaterialGrid(mu=MU0, sigma=0.0, spacing=SP, origin=(1.0, 2.0, 3.0), **kw)
    f = str(tmp_path / "materials.npz")
    m.save(f)
    back = MaterialGrid.load(f)
    assert back.shape == m.shape and back.uniform_fields == m.uniform_fields
    assert back.spacing == m.spacing and back.origin == m.origin
    np.testing.assert_array_equal(back.as_array('epsilon'), m.as_array('epsilon'))
    np.testing.assert_array_equal(back.as_array('mu'), m.as_array('mu'))


def test_legacy_all_tensor_archives_still_load_as_heterogeneous(tmp_path):
    """An archive written before this change has no 'shape' key and full tensors."""
    f = str(tmp_path / "legacy.npz")
    np.savez(f, epsilon=_hetero_eps(), mu=np.full(SHAPE, MU0), sigma=np.zeros(SHAPE),
             origin=np.zeros(3), spacing=np.asarray(SP))
    back = MaterialGrid.load(f)
    assert back.shape == SHAPE and back.uniform_fields == ()


def test_uniform_declaration_shrinks_the_archive(tmp_path):
    big = MaterialGrid(epsilon=_hetero_eps(), mu=np.full(SHAPE, MU0),
                       sigma=np.zeros(SHAPE), spacing=SP)
    small = MaterialGrid(epsilon=_hetero_eps(), mu=MU0, sigma=0.0, spacing=SP)
    fb, fs = str(tmp_path / "b.npz"), str(tmp_path / "s.npz")
    big.save(fb); small.save(fs)
    import os
    assert os.path.getsize(fs) < os.path.getsize(fb)


# ------------------------------------------------------------------- bit-identical run


def _rx(shape, dt, n):
    zs = shape[2] // 3
    locs = [[i * 3 * DX, (shape[1] // 2) * DX, zs * DX] for i in range(3, 3 + n)]
    return MD.AcquisitionPhysicalSpace(locations=locs, waveforms={'Ey': np.zeros((NT, n))},
                                       dt=dt, nt=NT)


MAX_ULPS = 10_000       # see the module docstring: set by what it must catch, not by one draw
STRIP = P + 4           # cells removed from every padded face before comparing


def _interior(a):
    """The comparison region: the padded volume minus the PML and a 4-cell margin.

    The wall is excluded ON PURPOSE and gated separately below, because what lives there is
    not the same phenomenon -- it is a structural difference, not rounding.
    """
    a = np.squeeze(np.asarray(a, dtype=np.float64))
    return a[tuple(slice(STRIP, -STRIP) if n > 2 * STRIP else slice(None) for n in a.shape)]


def _drift_ulps(reference, folded):
    """max|Δ| over the interior, in ULPs of the interior peak.

    Peak-relative, not per-sample: a sample near a zero crossing is tiny and one ULP OF IT
    says nothing -- the error that matters is set by the largest amplitude the arithmetic
    ever carried. Volume-wide, not a few traces: the max over four hand-picked receivers
    varied 28x with where those receivers sat (module docstring), which is what made the
    first version of this gate a lottery.
    """
    r, f = _interior(reference), _interior(folded)
    peak = np.abs(r).max()
    assert peak > 0, "the comparison region is empty -- the gate would pass vacuously"
    return np.abs(f - r).max() / (np.finfo(np.float64).eps * peak)


def _assert_within_ulps(reference, folded, what, max_ulps=MAX_ULPS):
    u = _drift_ulps(reference, folded)
    assert u <= max_ulps, (f"{what}: folding drifted {u:.1f} ULPs of the interior peak, "
                           f"budget is {max_ulps}")


@pytest.mark.parametrize("pde,shape,faces", [
    ('tm_cpml_type2', (N2, 1, N2), ('x-', 'x+', 'z-', 'z+')),
    # O66: the three-dimensional cube is marched on the cluster (refused by the guard in O66 run 3); the TM slab stays local.
    pytest.param('cpml_type2', (25, 25, 25), ('x-', 'x+', 'y-', 'y+', 'z-', 'z+'), marks=_cluster_only),
])
def test_forward_matches_the_tensor_path_to_within_a_few_ulps(pde, shape, faces):
    hetero, uniform, g, pml, dt, c0 = _pair(shape, faces)
    src = MD.AcquisitionPhysicalSpace(
        locations=[[(shape[0] // 3) * DX, (shape[1] // 2) * DX, (shape[2] // 3) * DX]],
        waveforms={'Ey': _ricker(NT, dt, c0 / (16 * DX))}, dt=dt, nt=NT)
    out = []
    for mats in (hetero, uniform):
        eng = MD.MaxwellDevito(grid=g, materials=mats, pde_type=pde, space_order=4,
                               pml=pml, dtype='float64')
        # The WHOLE field, not a few receivers. Receivers are what made the first version of
        # this gate a lottery: four of them sample a rounding-noise field at four arbitrary
        # points, and the max over four points has no stable value.
        res = eng.fwd(sparse_injections=[src], wavefield_extractions=[MD.WavefieldParams(
            components=['Ey'], time_snapshot_indexes=[NT],
            spatial_step_interval=(1, 1, 1), storage='memory')])
        out.append(np.asarray(res.wavefield_extractions[0]['Ey'], dtype=np.float64).copy())
    assert np.abs(_interior(out[0])).max() > 0, "the comparison region carries no field"
    _assert_within_ulps(out[1], out[0], f"forward {pde}")


@pytest.mark.parametrize("pde,shape,faces", [
    ('tm_cpml_type2', (N2, 1, N2), ('x-', 'x+', 'z-', 'z+')),
    pytest.param('cpml_type2', (25, 25, 25), ('x-', 'x+', 'y-', 'y+', 'z-', 'z+'), marks=_cluster_only),
])
def test_forward_matches_the_tensor_path_to_within_a_few_ulps_in_air(pde, shape, faces):
    """As the test above, with the top layer in air (eps_r 1 over 1.875, the same contrast).

    WHY AN AIR ARM (O140, architect ruling 2026-10-07): until O140 the absorbing layer was sized
    with min(eps), so the eps_r = 3.2 fixture's layer damped 3.2x harder than asked for and
    hardly any wave reached the outer '+' cells. The '+'-face defect fixed by O137 then stayed
    inside the ULP budget. With air on top the layer is sized exactly as asked whatever the
    sizing rule, so an over-damped layer can no longer hide that family (measured on the
    pre-O137 code: 1.33e6 ULPs on the cube in air)."""
    hetero, uniform, g, pml, dt, c0 = _pair(shape, faces, eps_r_top=1.0, eps_r_bottom=1.875)
    src = MD.AcquisitionPhysicalSpace(
        locations=[[(shape[0] // 3) * DX, (shape[1] // 2) * DX, (shape[2] // 3) * DX]],
        waveforms={'Ey': _ricker(NT, dt, c0 / (16 * DX))}, dt=dt, nt=NT)
    out = []
    for mats in (hetero, uniform):
        eng = MD.MaxwellDevito(grid=g, materials=mats, pde_type=pde, space_order=4,
                               pml=pml, dtype='float64')
        res = eng.fwd(sparse_injections=[src], wavefield_extractions=[MD.WavefieldParams(
            components=['Ey'], time_snapshot_indexes=[NT],
            spatial_step_interval=(1, 1, 1), storage='memory')])
        out.append(np.asarray(res.wavefield_extractions[0]['Ey'], dtype=np.float64).copy())
    assert np.abs(_interior(out[0])).max() > 0, "the comparison region carries no field"
    _assert_within_ulps(out[1], out[0], f"forward {pde} (air)")


def test_poststack_rtm_matches_the_tensor_path_to_within_a_few_ulps():
    """The reverse direction: folding must not move the migrated image either."""
    shape, faces = (N2, 1, N2), ('x-', 'x+', 'z-', 'z+')
    hetero, uniform, g, pml, dt, c0 = _pair(shape, faces)
    n = 6
    data = MD.AcquisitionPhysicalSpace(
        locations=[[(6 + 3 * i) * DX, 0.0, (shape[2] // 3) * DX] for i in range(n)],
        waveforms={'Ey': np.tile(_ricker(NT, dt, c0 / (16 * DX)), (1, n))}, dt=dt, nt=NT)
    imgs = []
    for mats in (hetero, uniform):
        eng = MD.MaxwellDevito(grid=g, materials=mats, pde_type='tm_cpml_type2',
                               space_order=4, pml=pml, dtype='float64')
        # The image is BY DEFINITION the frame at propagation step nt, so it has to be
        # requested as an extraction entry rather than read off a dedicated attribute.
        res = eng.poststack_rtm(
            sparse_injections=[data],
            wavefield_extractions=[MD.WavefieldParams(
                components=['Ey'], time_snapshot_indexes=[NT],
                spatial_step_interval=(1, 1, 1), storage='memory')])
        imgs.append(np.asarray(res.wavefield_extractions[0]['Ey'],
                               dtype=np.float64).copy())
    assert np.abs(imgs[0]).max() > 0
    _assert_within_ulps(imgs[1], imgs[0], "poststack rtm")


@_cluster_only
@pytest.mark.parametrize("pin", ["shipped", "strike_pin_removed"])
def test_the_wall_difference_is_a_plus_face_ring_and_not_a_slab(pin, monkeypatch):
    """The structural difference folding USED TO make, stated as a profile -- and, since O137,
    the proof that it is gone.

    SINCE O137 (2026-10-07). The cell this gate describes -- the last staggered (H) sample on a
    '+' face, at N-1/2, the one that averaged its coefficient against the never-written halo --
    is the unpaired '+' sample that O137 freezes (devito_utils.pin_unpaired_plus_sample:
    1/kappa_half = 0, c_half = 0, so the sample stays exactly 0 whatever coefficient it reads).
    With nothing reading the half-strength coefficient any more, the folded scalar path and the
    tensor Function path agree BITWISE on every probed plane, '+' and '-' alike, at every
    depth. Measured: 0.000e+00 at all 6 depths on both sides (pre-O137 base: 3.082e-08 at the
    '+' wall, 1.5e-18 at the '-' wall). That is what the ``shipped`` arm asserts.

    WHY BOTH RUNS ARE COMPILED IEEE-STRICT (O137 v6, 2026-10-08). The two paths write the same
    CPML update in two algebraically identical forms. The tensor path multiplies by mu's
    coefficient averaged over four neighbouring cells,
    0.25*Ch_b[a] + 0.25*Ch_b[b] + 0.25*Ch_b[c] + 0.25*Ch_b[d], and the folded path multiplies by
    the single number Ch_b. With mu uniform the four quarters add back to Ch_b exactly. So
    "bitwise equal" is true only if the compiler evaluates each form exactly as written, i.e.
    under IEEE-strict arithmetic.
    - Device builds do not do that by default: devito compiles them with nvc ``-fast`` (relaxed
      math). The compiler may then reorder sums and products, and it reorders a single constant
      differently from a per-cell array read.
    - The two paths then pick up different last-bit roundings at every time step, throughout the
      volume and not only at the wall.
    - Measured on the RTX A4500 and RTX 3090 without strict math, probed planes '+' / '-':
      6.6e-16 / 2.4e-15, with the profile growing INWARD (so not a ring). With strict math both
      cards read 0.0, as the CPU does. See evidence_O137_cpml_plus_face/WIN4_RED_DIAG.md.
    - Both runs below are therefore compiled with devito's ``safe_math`` on, on every platform,
      so that the 0.0 measures the pin and not the compiler.
    - Under the production relaxed-math (``-fast``) build, only the INTERIOR of this pair is
      covered, by the ULP budget of
      ``test_forward_matches_the_tensor_path_to_within_a_few_ulps[cpml_type2-shape1-faces1]``
      (same ``_pair`` fixture and source, default compile, at most MAX_ULPS of the interior
      peak). That gate compares ``_interior()`` only, which strips STRIP = P + 4 = 12 cells from
      every padded face. The wall band probed here is gated under ``-fast`` by
      ``test_the_wall_band_matches_the_tensor_path_to_within_a_few_ulps`` (WALLBAND,
      2026-10-08): same pair, default compile, the same MAX_ULPS of the same interior peak.

    The ``strike_pin_removed`` arm switches the pin off (the helper returns its inputs) and
    must bring the ring back (> 1e-10 at the '+' wall; size and shape are calibration-dependent,
    so nothing else is asserted) -- so the
    zero above is a reading with resolution, not a dead comparison: the same harness, same
    fixture, sees the ~3e-8 ring the moment the pin goes.

    What follows is the original description of the ring (now the strike arm's content).

    The interior gate above deliberately strips the wall. This is what it strips, and why
    it is a separate statement rather than a bigger budget: it is not rounding.

    A coefficient ``Function`` is read by the generated C as ``(C[i] + C[i+1])*0.5`` -- a
    forward-looking two-point average. At the LAST cell of an axis there is no ``i+1`` in
    the domain, so it averages against the halo, and the halo of a coefficient Function is
    never written (``F.data[:] = c`` fills the domain only). Measured directly, without
    running anything: the halo is exactly 0, and the average at the last domain node comes
    out c/2. So on '+' faces the Function path silently runs at HALF the coefficient, and
    the folded scalar path does not. The folded side is the correct one.

    It is one-sided precisely because the average looks forward: the FIRST cell has its
    ``i+1`` neighbour inside the domain and is untouched. gamma = 2.0000 on '+', 1.0000 on '-'.

    WHAT THE PROFILE IS AND IS NOT FOR. A single max would call this "3e-8 of peak" and
    leave you unable to tell a ring at the wall from a slab through the volume. The profile
    tells those apart. It does NOT establish the mechanism -- an earlier version of this
    docstring said its decay length did, and that was wrong: this profile is a PROPAGATED
    field difference (a one-cell cause, smeared inward by the stencil), so its length is a
    property of the stencil, not of the cause. Causality here comes from the direct
    measurement of the halo (F.data_with_halo is exactly 0, the last-node average is c/2),
    which needs no simulation at all. The profile buys two other things: the EXTENT of the
    affected region, and a quantitative check that the extent is what it should be.

    CROSS-AXIS CLEARANCE IS REPORTED, NOT ASSUMED. The plane at depth L from one face runs
    into the other four faces' own wall rings, so it is trimmed by ``OTHER`` cells along the
    other two axes. The first run of this gate reported 2.7e-8 at depth 5 because it was not
    trimmed -- it was reading the z+ wall while claiming to read depth 5 from x-. The gate
    now prints the clearance next to the depth so a reader can see it did not happen again.
    """
    if pin == "strike_pin_removed":
        import GeoHawk.simulations.maxwell.forward_utils as _MU
        monkeypatch.setattr(_MU, 'pin_unpaired_plus_sample', lambda k, b, c: (k, b, c))
    shape, faces = (25, 25, 25), ('x-', 'x+', 'y-', 'y+', 'z-', 'z+')
    hetero, uniform, g, pml, dt, c0 = _pair(shape, faces)
    src = MD.AcquisitionPhysicalSpace(
        locations=[[(shape[0] // 3) * DX, (shape[1] // 2) * DX, (shape[2] // 3) * DX]],
        waveforms={'Ey': _ricker(NT, dt, c0 / (16 * DX))}, dt=dt, nt=NT)
    import devito
    out = []
    for mats in (hetero, uniform):
        # IEEE-strict compile on every platform (docstring): a relaxed-math device build
        # rounds the two algebraically identical updates differently.
        with devito.switchconfig(safe_math=True):
            res = MD.MaxwellDevito(grid=g, materials=mats, pde_type='cpml_type2',
                                   space_order=4, pml=pml, dtype='float64').fwd(
                sparse_injections=[src], wavefield_extractions=[MD.WavefieldParams(
                    components=['Ey'], time_snapshot_indexes=[NT],
                    spatial_step_interval=(1, 1, 1), storage='memory')])
        out.append(np.squeeze(np.asarray(res.wavefield_extractions[0]['Ey'], np.float64)))
    h, u = out
    d = np.abs(u - h) / np.abs(h).max()

    # The plane at depth L from one face still RUNS INTO the other four faces' own wall
    # rings, so it has to be trimmed along the other two axes -- otherwise "depth 5 from x-"
    # reports the z+ wall and the profile stops being a profile. (Caught by this gate's own
    # assertion 3 the first time it ran, which is the argument for asserting a profile.)
    OTHER = 6

    def face_slab(axis, side, depth):
        sl = [slice(OTHER, -OTHER)] * 3
        sl[axis] = (depth if side == '-' else d.shape[axis] - 1 - depth)
        return d[tuple(sl)].max()

    DEPTHS = 6
    plus = [max(face_slab(a, '+', L) for a in range(3)) for L in range(DEPTHS)]
    minus = [max(face_slab(a, '-', L) for a in range(3)) for L in range(DEPTHS)]
    print(f"\n  cross-axis clearance {OTHER} cells vs max probed depth {DEPTHS - 1} "
          f"-- the probe never reaches another face's ring")
    assert OTHER > DEPTHS - 1, (
        f"clearance {OTHER} does not exceed the deepest probe {DEPTHS - 1}: the profile "
        f"would be reading another face's wall, which is exactly how this gate failed first")
    print("  depth      '+' faces      '-' faces")
    for L, (pv, mv) in enumerate(zip(plus, minus)):
        print(f"    {L:2d}      {pv:.3e}     {mv:.3e}")

    assert np.abs(h).max() > 0, "the field never developed: the comparison has no resolution"
    if pin == "shipped":
        # O137: no '+' ring at all -- folded and tensor paths bitwise equal on every probed
        # plane, both sides, every depth (the '-' side was rounding-level before O137 too).
        assert max(plus) == 0.0 and max(minus) == 0.0, (
            f"'+' {max(plus):.3e} / '-' {max(minus):.3e}: the folded and tensor paths differ "
            f"again -- is the unpaired '+' sample live again (O137 pin)?")
        return
    # STRIKE (pin removed): the ring must REAPPEAR -- and that is ALL this arm asserts. Its size
    # AND its shape depend on the absorber calibration: pre-O140 3.082e-08 at the wall decaying
    # 152x in one layer; under O140's eps0 calibration the same unpinned ring reads 4.589e-05
    # decaying 10.7x, with the '-' side at 3.6e-10. So no upper bound and no shape criterion;
    # the profile is printed above for the reader. The resolution of the gate is the pair:
    # shipped arm exactly 0.0, this arm > 1e-10 (5 orders above any rounding seen here).
    assert plus[0] > 1e-10, (
        f"'+' wall layer 0 = {plus[0]:.3e} with the pin removed: the strike did not bring the "
        f"ring back, so the shipped arm's 0.0 has no demonstrated resolution")


def _wall_band(a):
    """The cells ``_interior()`` leaves out: every cell within STRIP of some padded face.

    The padded model is the physical model wrapped in the absorbing layer (P = 8 cells per
    face). ``_interior`` keeps the inner block that starts STRIP = P + 4 = 12 cells in from
    every face; this returns the complementary shell -- the whole absorbing layer plus a
    4-cell margin of physical model next to it -- as a flat array. Together the two regions
    cover every cell exactly once. An axis too short to strip (the length-1 y axis of the 2-D
    TM slab) is kept whole, exactly as ``_interior`` keeps it.
    """
    a = np.squeeze(np.asarray(a, dtype=np.float64))
    inner = np.zeros(a.shape, dtype=bool)
    inner[tuple(slice(STRIP, -STRIP) if n > 2 * STRIP else slice(None) for n in a.shape)] = True
    return a[~inner]


@pytest.mark.parametrize("pin", ["shipped", "strike_pin_removed"])
@pytest.mark.parametrize("pde,shape,faces", [
    ('tm_cpml_type2', (N2, 1, N2), ('x-', 'x+', 'z-', 'z+')),
    pytest.param('cpml_type2', (25, 25, 25), ('x-', 'x+', 'y-', 'y+', 'z-', 'z+'), marks=_cluster_only),
])
def test_the_wall_band_matches_the_tensor_path_to_within_a_few_ulps(pde, shape, faces, pin,
                                                                   monkeypatch):
    """The wall band, under the build users actually run, held to the interior's ULP budget.

    WHAT IS COMPARED. The same model declared two ways (mu and sigma as full 3-D arrays, or as
    single numbers that the engine folds into constant update coefficients) is run forward
    with the DEFAULT compiler settings -- the production build. On a GPU that build uses
    relaxed floating-point rules (nvc ``-fast``): the compiler may regroup sums and products,
    so the two algebraically identical updates round differently in the last bit. The
    interior test above compares only ``_interior()``; this test compares the rest, the band
    of STRIP = P + 4 = 12 cells next to every outer face (``_wall_band``): the absorbing
    layer (CPML) plus 4 cells of model.

    WHY THE SAME BUDGET, MAX_ULPS, AND NOT A NEW ONE. The statistic is the one of the interior
    test, max|E_folded - E_tensor| / (eps * interior peak), with eps = 2.2e-16 the float64
    unit roundoff and the SAME denominator (the interior peak of the tensor run). So "x ULPs"
    means the same thing in both gates, and the two together say: nowhere in the padded
    volume does folding move Ey by more than MAX_ULPS of the peak. The budget was chosen by
    what it must catch (module docstring): rounding lives at ~4e2 ULP, a structural defect at
    ~1e8 ULP. Nothing in the band changes that argument:
    - Rounding in the band is measured to be of the size seen in the interior. The field the
      band carries is as large as the interior's (measured at the snapshot: band peak /
      interior peak = 0.985 on the TM slab, 1.001 on the cube), so a ULP of the interior peak
      is a meaningful unit there too. Measured with THIS gate's band statistic: CPU (gcc)
      5.9 ULP (TM slab) and 0.0 (cube); a GTX TITAN X (nvc ``-fast``, octopus cluster) 6.0
      and 20.7 ULP. Readings of this gate on the workstation cards (RTX A4500, RTX 3090) come
      from the landing window (evidence_WALLBAND/HUB_GPU_COMMANDS.md). For orientation only,
      a DIFFERENT statistic -- the wall gate's probed planes, normalised by the global peak
      and trimmed by OTHER = 6 -- read 6.6e-16 ('+') and 2.4e-15 ('-') under ``-fast`` on both
      workstation cards at 2731f51 (same library source as 1330eeb), and the volume maximum
      was 5.6e-14 of the peak at the source (evidence_O137_cpml_plus_face/WIN4_RED_DIAG.md).
    - The defect the band must catch is the O137 one: the last half-cell sample on a '+' face
      running at half its coefficient. With that sample unpinned this gate reads 7.3e8 ULP
      (TM slab) and 2.1e11 ULP (cube) on the CPU and the TITAN X -- five to seven orders
      above the budget.
    So 1e4 sits between the two with the same margins as in the interior; no band-specific
    bound is needed, and none is invented.

    WHY IT CAN GO RED. The ``strike_pin_removed`` arm switches off the O137 pin exactly as the
    wall gate above does (the helper returns its inputs) and asserts that the SAME statistic
    now exceeds MAX_ULPS. Shipped arm within budget plus strike arm beyond it is the
    resolution of this gate, on every platform, because the strike is a change of physics
    (a coefficient halved), not of rounding.
    """
    if pin == "strike_pin_removed":
        import GeoHawk.simulations.maxwell.forward_utils as _MU
        monkeypatch.setattr(_MU, 'pin_unpaired_plus_sample', lambda k, b, c: (k, b, c))
    hetero, uniform, g, pml, dt, c0 = _pair(shape, faces)
    src = MD.AcquisitionPhysicalSpace(
        locations=[[(shape[0] // 3) * DX, (shape[1] // 2) * DX, (shape[2] // 3) * DX]],
        waveforms={'Ey': _ricker(NT, dt, c0 / (16 * DX))}, dt=dt, nt=NT)
    out = []
    for mats in (hetero, uniform):
        # Default compile on purpose (no switchconfig): this is the build users run.
        eng = MD.MaxwellDevito(grid=g, materials=mats, pde_type=pde, space_order=4,
                               pml=pml, dtype='float64')
        res = eng.fwd(sparse_injections=[src], wavefield_extractions=[MD.WavefieldParams(
            components=['Ey'], time_snapshot_indexes=[NT],
            spatial_step_interval=(1, 1, 1), storage='memory')])
        out.append(np.asarray(res.wavefield_extractions[0]['Ey'], dtype=np.float64).copy())
    tensor, folded = out
    peak = np.abs(_interior(tensor)).max()
    band_t, band_f = _wall_band(tensor), _wall_band(folded)
    assert peak > 0, "the interior carries no field: the ULP unit is undefined"
    assert band_t.size > 0 and np.abs(band_t).max() > 0, (
        "the wall band carries no field: the comparison would pass vacuously")
    u = np.abs(band_f - band_t).max() / (np.finfo(np.float64).eps * peak)
    print(f"\n  {pde} {pin}: band {band_t.size} cells, band field peak / interior peak "
          f"{np.abs(band_t).max() / peak:.3e}, folding drift {u:.4e} ULPs (budget {MAX_ULPS})")
    if pin == "shipped":
        assert u <= MAX_ULPS, (f"{pde} wall band: folding drifted {u:.1f} ULPs of the interior "
                               f"peak, budget is {MAX_ULPS} -- is the unpaired '+' sample live "
                               f"again (O137 pin)?")
        return
    assert u > MAX_ULPS, (
        f"{pde} wall band with the pin removed: {u:.1f} ULPs <= budget {MAX_ULPS}; the strike "
        f"did not show, so the shipped arm's pass has no demonstrated resolution")


# ------------------------------------------------------- the fold actually fires

def test_the_folding_policy_follows_the_declaration_not_the_values():
    """A ULP-bounded gate passes just as happily if folding silently stopped working, so
    the mechanism needs its own tripwire."""
    from GeoHawk.simulations.maxwell.forward_utils import uniform_coeff_folding, make_update_coeff

    eps = _hetero_eps()
    # eps tensor, mu/sigma uniform with sigma == 0: Ce_a folds (sigma zero kills it
    # whatever eps does), Ch_b folds (mu uniform), Ce_b cannot (eps is heterogeneous).
    m = MaterialGrid(epsilon=eps, mu=MU0, sigma=0.0, spacing=SP)
    f = uniform_coeff_folding(m, m.sigma)
    assert f == {'Ce_a': True, 'Ce_a_inv': True, 'Ce_b': False, 'Ch_b': True}

    # uniform sigma but NON-zero, eps heterogeneous: nothing about E folds.
    m = MaterialGrid(epsilon=eps, mu=MU0, sigma=1e-3, spacing=SP)
    assert uniform_coeff_folding(m, m.sigma) == {
        'Ce_a': False, 'Ce_a_inv': False, 'Ce_b': False, 'Ch_b': True}

    # everything uniform: everything folds.
    m = MaterialGrid(epsilon=3.2 * EPS0, mu=MU0, sigma=1e-3, spacing=SP, shape=SHAPE)
    assert all(uniform_coeff_folding(m, m.sigma).values())

    # and the same values declared as tensors fold NOTHING -- the declaration decides.
    m = MaterialGrid(epsilon=np.full(SHAPE, 3.2 * EPS0), mu=np.full(SHAPE, MU0),
                     sigma=np.zeros(SHAPE), spacing=SP)
    assert not any(uniform_coeff_folding(m, m.sigma).values())

    # a folded coefficient is a scalar, not a grid array; sigma == 0 gives exactly 1
    assert make_update_coeff('c', 1.0, True, devito_grid=None, space_order=4,
                             sim_dtype=np.float64) == 1
