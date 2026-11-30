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

"""O123 (architect ruling): the sub-point integrators take a length-adaptive Gauss-Legendre order,
n = max(32, ceil(8 L)) points on a piece of L cells (floor 16 in v1; 32 since v2, see the random arm). Gate: the normalised weights move by <= 1e-12
(absolute) when every order is doubled (n vs 2n, gl_mult=2 -- a test-only evaluation).

Old rule (fixed 32 points), measured on 49c5fcf before the change (evidence_O123_adaptive_gl,
premeasure_old_rule*.log): a Kaiser r=6 segment of 90 cells moved by 9.4e-11 at 45 deg and 2.1e-10 at
315 deg when doubled (ACM, M1s4 element 18: 2.11e-10); a tilted 3-D disc of 16 cells by 1.6e-10, a box of
24 x 8 by 3.3e-11; an in-plane disc of radius 11 by 2.6e-11. Small elements and r=4 were already
converged. The strike (fixed GL16) must fail the same check."""
import numpy as np
import pytest

from GeoHawk.simulations import footprint_subpoint as FS

GATE = 1e-12


def _tab(n, w):
    return {tuple(int(v) for v in k): float(x) for k, x in zip(np.asarray(n).tolist(), w)}


def _maxdiff(a, b):
    return max(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def _segment(deg, width, r, kind='box', **kw):
    _, t = FS.frame_2d(deg, (0, 1))
    n, w, _ = FS.segment_weights_2d((300.37, 200.61), t[0][[0, 1]], kind, 0.5 * width if kind == 'box' else width,
                                    'kaiser', r, **kw)
    return _tab(n, w)


def _tilted(kind, angles, size, r, **kw):
    n, t = FS.frame_3d(*angles)
    nd, w, _ = FS.tilted_weights_3d((20.3, 21.6, 19.2), n[0], kind, size, tangent=t[0] if kind == 'box' else None,
                                    interpolation='kaiser', r=r, **kw)
    return _tab(nd, w)


def _disc(radius, interp, r, **kw):
    n, w = FS.disc_weights_plane((40.37, 39.81), radius, interp, r, **kw)
    return _tab(n, w / w.sum())


def test_rule_points_per_piece():
    assert FS._gl_orders(np.array([0.0, 1.0, 4.0, 4.01, 16.97]), None).tolist() == [32, 32, 32, 33, 136]
    assert FS._gl_orders(np.array([0.5, 9.0]), None, 2).tolist() == [64, 144]
    assert FS._gl_orders(np.array([0.5, 9.0]), 16).tolist() == [16, 16]


# ---------------------------------------------------------------- G1: 2-D oblique segment
@pytest.mark.parametrize("deg", [0.0, 15.0, 17.3, 30.0, 45.0, 315.0])
@pytest.mark.parametrize("r", [4, 6])
@pytest.mark.parametrize("width", [45.0, 90.0])
def test_g1_segment_n_vs_2n(deg, r, width):
    dm = _maxdiff(_segment(deg, width, r), _segment(deg, width, r, gl_mult=2))
    print(f"\nsegment {width} cells r={r} {deg} deg: n vs 2n {dm:.2e}")
    assert dm <= GATE


def test_g1_gaussian_segment_n_vs_2n():
    dm = _maxdiff(_segment(45.0, 7.0, 6, 'gaussian'), _segment(45.0, 7.0, 6, 'gaussian', gl_mult=2))
    print(f"\ngaussian sigma 7 r=6 45 deg: n vs 2n {dm:.2e}")
    assert dm <= GATE


@pytest.mark.parametrize("deg", [45.0, 315.0])
def test_g5_segment_matches_a_fixed_high_order(deg):
    dm = _maxdiff(_segment(deg, 90.0, 6), _segment(deg, 90.0, 6, gl=128))
    print(f"\nsegment 90 cells r=6 {deg} deg: adaptive vs GL128 {dm:.2e}")
    assert dm <= 1e-13


def test_g4_strike_a_fixed_16_points_fails_the_gate():
    dm = _maxdiff(_segment(45.0, 90.0, 6, gl=16), _segment(45.0, 90.0, 6, gl=16, gl_mult=2))
    print(f"\nstrike: segment 90 cells r=6 45 deg, GL16 vs GL32 {dm:.2e}")
    assert dm > GATE


# ---------------------------------------------------------------- G2: B2 tilted 3-D elements
SMALL = {'box': (6.0, 4.0), 'disc': 6.0}
LONG = {'box': (24.0, 8.0), 'disc': 16.0}
ANGLES = {'theta45': (45.0, 0.0, 0.0), 'arbitrary': (37.0, 112.0, -48.0),
          'lock_theta0': (0.0, 50.0, 10.0), 'lock_theta180': (180.0, 50.0, 10.0)}


@pytest.mark.parametrize("r", [4, 6])
@pytest.mark.parametrize("ang", list(ANGLES))
@pytest.mark.parametrize("kind", ['box', 'disc'])
def test_g2_tilted_small_n_vs_2n(kind, ang, r):
    dm = _maxdiff(_tilted(kind, ANGLES[ang], SMALL[kind], r), _tilted(kind, ANGLES[ang], SMALL[kind], r, gl_mult=2))
    print(f"\ntilted {kind} {SMALL[kind]} {ang} r={r}: n vs 2n {dm:.2e}")
    assert dm <= GATE


@pytest.mark.parametrize("ang", ['theta45', 'arbitrary'])
@pytest.mark.parametrize("kind", ['box', 'disc'])
def test_g2_tilted_long_n_vs_2n(kind, ang):
    dm = _maxdiff(_tilted(kind, ANGLES[ang], LONG[kind], 6), _tilted(kind, ANGLES[ang], LONG[kind], 6, gl_mult=2))
    print(f"\ntilted {kind} {LONG[kind]} {ang} r=6: n vs 2n {dm:.2e}")
    assert dm <= GATE


# ---------------------------------------------------------------- G3: B1 in-plane disc
@pytest.mark.parametrize("interp,r", [('kaiser', 4), ('kaiser', 6), ('hat', 6)])
@pytest.mark.parametrize("radius", [3.5, 11.0, 22.5])
def test_g3_disc_plane_n_vs_2n(radius, interp, r):
    dm = _maxdiff(_disc(radius, interp, r), _disc(radius, interp, r, gl_mult=2))
    print(f"\nin-plane disc radius {radius} {interp} r={r}: n vs 2n {dm:.2e}")
    assert dm <= GATE


def test_g4_strike_disc_plane_fixed_16_points_fails_the_gate():
    dm = _maxdiff(_disc(11.0, 'kaiser', 6, gl=16), _disc(11.0, 'kaiser', 6, gl=16, gl_mult=2))
    print(f"\nstrike: in-plane disc radius 11 r=6, GL16 vs GL32 {dm:.2e}")
    assert dm > GATE


# ---------------------------------------------------------------- v2 (architect, after review round 1)
# Random orientations with a FIXED seed: the reviewer found landed B2 (fixed GL32) off by 1.7e-7 at a
# tilted 24 x 8 box (tilt 31, azimuth 17.3, roll 23; 2.7e-5 relative), an orientation the hand-picked
# arms above had missed. The draw is reproducible; a failure prints its angles.
SEED = 20261006
N_RANDOM = 24


def _random_orientations():
    rng = np.random.default_rng(SEED)
    return [(round(float(rng.uniform(0.0, 180.0)), 4), round(float(rng.uniform(0.0, 360.0)), 4),
             round(float(rng.uniform(0.0, 360.0)), 4)) for _ in range(N_RANDOM)]


def _random_angles_2d():
    rng = np.random.default_rng(SEED + 1)
    return [45.0] + [round(float(v), 4) for v in rng.uniform(0.0, 360.0, N_RANDOM)]


RANDOM_3D = _random_orientations()
RANDOM_2D = _random_angles_2d()
WORST_KNOWN = (31.0, 17.3, 23.0)       # reviewer, O123 round 1: GL32 vs GL64 1.74e-7 (this centre), O123 4.0e-16


@pytest.mark.parametrize("r", [4, 6])
@pytest.mark.parametrize("deg", RANDOM_2D)
def test_v2_segment_random_angle_n_vs_2n(deg, r):
    dm = _maxdiff(_segment(deg, 90.0, r), _segment(deg, 90.0, r, gl_mult=2))
    print(f"\nrandom segment 90 cells r={r} {deg} deg: n vs 2n {dm:.2e}")
    assert dm <= GATE, f"segment 90 cells, r={r}, angle {deg} deg (seed {SEED + 1}): n vs 2n {dm:.3e}"


def test_v2_segment_strike_fixed_32_points_fails_at_315():
    dm = _maxdiff(_segment(315.0, 90.0, 6, gl=32), _segment(315.0, 90.0, 6, gl=32, gl_mult=2))
    print(f"\nstrike: segment 90 cells r=6 315 deg (ACM element 18), GL32 vs GL64 {dm:.2e}")
    assert dm > GATE


def test_v2_worst_known_tilted_box_n_vs_2n():
    dm = _maxdiff(_tilted('box', WORST_KNOWN, LONG['box'], 6), _tilted('box', WORST_KNOWN, LONG['box'], 6, gl_mult=2))
    print(f"\nworst known: tilted box 24 x 8 {WORST_KNOWN} r=6: n vs 2n {dm:.2e}")
    assert dm <= GATE


def test_v2_worst_known_strike_fixed_32_points_fails():
    dm = _maxdiff(_tilted('box', WORST_KNOWN, LONG['box'], 6, gl=32),
                  _tilted('box', WORST_KNOWN, LONG['box'], 6, gl=32, gl_mult=2))
    print(f"\nstrike: worst known tilted box 24 x 8 {WORST_KNOWN} r=6, GL32 vs GL64 {dm:.2e}")
    assert dm > 1e-8                    # landed B2's own default fails by orders of magnitude, not marginally


# slow: 96 cases of a long-aperture tilted element at two orders each, 30-90 s per case on one core
# (B2's per-node integrator); the unmarked worst-known pin above keeps this code path covered.
@pytest.mark.slow
@pytest.mark.parametrize("r", [4, 6])
@pytest.mark.parametrize("kind", ['box', 'disc'])
@pytest.mark.parametrize("ang", RANDOM_3D, ids=[f"o{i}" for i in range(N_RANDOM)])
def test_v2_tilted_random_orientation_n_vs_2n(ang, kind, r):
    dm = _maxdiff(_tilted(kind, ang, LONG[kind], r), _tilted(kind, ang, LONG[kind], r, gl_mult=2))
    print(f"\nrandom tilted {kind} {LONG[kind]} (tilt, az, roll) {ang} r={r}: n vs 2n {dm:.2e}")
    assert dm <= GATE, (f"tilted {kind} {LONG[kind]}, r={r}, (tilt, azimuth, roll) = {ang} (seed {SEED}): "
                        f"n vs 2n {dm:.3e}")
