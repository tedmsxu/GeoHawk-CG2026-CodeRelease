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

"""Footprint weights that do NOT factor axis by axis (O107 stage B1): a transducer element lying
at an angle to the grid (2-D oblique segment) and a circular element (3-D disc in a grid plane).

Same definition as every other footprint (devito_utils.footprint_coefficients, architect review
sections 9-13): the weight of grid node x_j is

    w_j = integral over the element aperture of  K(s) * Phi(x_j - x0 - s) ds,   normalised to sum 1,

with K the aperture kernel (uniform 'box' = a piston face, or 'gaussian' along the element) and
Phi the product over the grid axes of the 1-D interpolation kernel phi ('kaiser' default, or
'hat'). The element has zero thickness along its normal: across it the weights are phi itself.

What changes from the axis-aligned case is only the integration. For an oblique segment the
integrand varies along the element through BOTH axis factors, so its kinks (where an axis
argument reaches a kink of phi: +-r for the Kaiser window, -1, 0, 1 for the hat) fall at
different points along the element; the integral is split at every one of them and at the
kernel's own breakpoints, and each smooth piece takes Gauss-Legendre quadrature. For a disc the
inner integral runs across the disc between the circle's two edges and the outer one along it,
in the angle variable u = R sin(theta) that removes the square-root behaviour at the rim.

Two symmetries are exact BY CONSTRUCTION, not up to round-off, because a radiation pattern that
is not symmetric when it should be shows up as a spurious azimuthal lobe:
  * phi is evaluated at |argument| and the two axis factors are multiplied together before the
    aperture kernel: rotating a 2-D element by 90 degrees gives the transposed table bitwise;
  * a disc's weight is computed for the node offset folded into one octant (|da| >= |db| >= 0):
    the weight map of a disc is 8-fold symmetric bitwise wherever its centre lies.
Numpy only (no devito): the arithmetic is testable on its own."""
import numpy as np

_GL_CACHE = {}


def _gl(n):
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_CACHE[n]


#: O123 (architect ruling): Gauss-Legendre points per piece grow with the piece, at least
#: _GL_PER_CELL per cell and never fewer than _GL_MIN. A fixed 32 left a 45-degree Kaiser r=6 piston of
#: 45 / 90 cells moving by 1.4e-10 / 9.4e-11 when doubled (pieces up to 2r/sin(45) = 17 cells long).
#: The floor is 32, not 16 (O123 v2): in a tilted 3-D element a short outer slab can still need it -- its
#: inner limits move fast with u, so the slab's length in u undercounts the oscillations crossed (a 24 x 8
#: box at random orientations moved by up to 9e-11 when doubled with floor 16, 4e-16 with floor 32).
_GL_PER_CELL = 8
_GL_MIN = 32


def _gl_orders(length, gl=None, gl_mult=1):
    """Points for pieces of ``length`` cells (array): max(32, ceil(8 L)) -- or the fixed ``gl`` when an
    integer is given (tests, the GL16 strike) -- times ``gl_mult`` (tests only: the n vs 2n check)."""
    L = np.asarray(length, dtype=np.float64)
    if gl is None:
        n = np.maximum(_GL_MIN, np.ceil(_GL_PER_CELL * L)).astype(np.int64)
    else:
        n = np.full(L.shape, int(gl), dtype=np.int64)
    return n * int(gl_mult)


def _kinks(interpolation, r):
    """The arguments at which phi is not smooth: the Kaiser window's edge (+-r; the sinc itself is
    smooth), or the hat's three corners."""
    return np.array([-1.0, 0.0, 1.0]) if interpolation == 'hat' else np.array([-float(r), float(r)])


def _phi_abs(u, interpolation, r):
    from GeoHawk.simulations.devito_utils import _phi
    return _phi(np.abs(u), interpolation, r)


def _support(interpolation, r):
    return 1 if interpolation == 'hat' else int(r)


#: node rows processed together (bounds the quadrature buffer; O107-A host-memory rule)
_NODE_BLOCK = 256
#: quadrature points evaluated together in segment_weights_2d (bounds its buffers the same way)
_PIECE_POINTS = 256 * 8 * 32


def segment_weights_2d(center, tangent, kind, half, interpolation='kaiser', r=6, gl=None, trunc=None, gl_mult=1):
    """Weights of a zero-thickness element of a 2-D model lying along the unit vector ``tangent``.

    center   (2,) station position in node units (active axes, e.g. x and z)
    kind     'box' (uniform over |u| <= half: a piston of width 2*half) or 'gaussian' (sigma = half,
             truncated at |u| <= trunc, default ceil(3 sigma), the stage-A rule)
    gl       Gauss-Legendre points per piece: None = the O123 rule (_gl_orders), an integer = fixed
    Returns (nodes (n, 2) int64, w (n,) normalised, raw_sum)."""
    c = np.asarray(center, dtype=np.float64)
    t = np.asarray(tangent, dtype=np.float64)
    rphi = _support(interpolation, r)
    L = float(half) if kind == 'box' else float(trunc if trunc is not None else max(2, int(np.ceil(3.0 * half))))
    reach = L * np.abs(t) + rphi
    lo = np.floor(c - reach).astype(np.int64) - 1
    hi = np.ceil(c + reach).astype(np.int64) + 1
    gx, gz = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing='ij')
    nodes = np.stack([gx.ravel(), gz.ravel()], axis=1)
    d = nodes - c                                                        # (n, 2)
    kk = _kinks(interpolation, r)
    fixed = [-L, L] + ([k * float(half) for k in range(-8, 9)] if kind == 'gaussian' else [])
    # breakpoints of every node row (small: rows x (fixed + 2 x kinks)), then each Gauss-Legendre order
    # evaluated once over all the pieces that take it, in chunks of at most _PIECE_POINTS points (O107-A
    # host-memory rule; O123: one pass per order, not per order and node block)
    bps = []
    for b0 in range(0, nodes.shape[0], _NODE_BLOCK):
        db = d[b0:b0 + _NODE_BLOCK]
        bp = [np.broadcast_to(np.array(fixed), (db.shape[0], len(fixed)))]
        for k in (0, 1):
            if t[k] != 0.0:
                bp.append((db[:, k:k + 1] - kk[None, :]) / t[k])
        bps.append(np.sort(np.clip(np.concatenate(bp, axis=1), -L, L), axis=1))
    bp = np.concatenate(bps, axis=0)
    a, b = bp[:, :-1], bp[:, 1:]
    npt = _gl_orders(b - a, gl, gl_mult)                                 # (nodes, pieces): O123 rule
    # a piece lies wholly inside or wholly outside each factor's support (its ends include every kink):
    # outside one of them the integrand is exactly 0 there -- skipped, so a long empty stretch of the
    # segment does not take 8 points per cell
    mid = 0.5 * (a + b)
    live = (np.abs(d[:, 0:1] - mid * t[0]) < rphi) & (np.abs(d[:, 1:2] - mid * t[1]) < rphi)
    q = np.zeros(a.shape)
    for n_ in np.unique(npt[live]):                                      # pieces of one order together
        rows, cols = np.nonzero(live & (npt == n_))
        gx_, gw_ = _gl(int(n_))
        step = max(1, _PIECE_POINTS // int(n_))
        for c0 in range(0, rows.size, step):
            row, col = rows[c0:c0 + step], cols[c0:c0 + step]
            aa, bb = a[row, col], b[row, col]
            u = 0.5 * (aa + bb)[:, None] + 0.5 * (bb - aa)[:, None] * gx_  # (m, n_)
            pp = (_phi_abs(d[row, 0, None] - u * t[0], interpolation, r)
                  * _phi_abs(d[row, 1, None] - u * t[1], interpolation, r))
            if kind == 'box':
                K = np.full(u.shape, 1.0 / (2.0 * L))
            else:
                K = np.exp(-0.5 * (u / float(half)) ** 2) / (float(half) * np.sqrt(2.0 * np.pi))
            # ordered sums, element-wise: numpy's vectorised .sum() may round differently with the
            # memory alignment of a row, which broke the bitwise 90-degree rotation (measured 5.6e-17)
            f = K * pp
            s_ = f[:, 0] * gw_[0]
            for g in range(1, gx_.size):
                s_ = s_ + f[:, g] * gw_[g]
            q[row, col] = 0.5 * (bb - aa) * s_
    w = q[:, 0]
    for k in range(1, q.shape[1]):
        w = w + q[:, k]
    keep = w != 0.0
    nodes, w = nodes[keep], w[keep]
    raw = float(np.sum(np.sort(w)))            # order-independent: sorted before summing
    return nodes, w / raw, raw


def _disc_plane(da, db, R, interpolation, r, gl, gl_mult=1):
    """(1 / (pi R^2)) * double integral over the disc |s| <= R of phi(da - s_a) phi(db - s_b), for
    offsets ALREADY folded into the octant da >= db >= 0. Outer variable theta (s_a = R sin theta),
    inner s_b across the chord [-R cos theta, R cos theta]; both split at every kink. Points (O123): an
    outer piece by its arc length R d(theta); its inner pieces by the longest of them."""
    kk = _kinks(interpolation, r)
    out = np.empty(da.shape[0])
    for i in range(da.shape[0]):
        a0, b0 = da[i], db[i]
        # outer breakpoints: kinks of phi(a0 - s_a) and the s_a at which a kink line of the inner
        # factor (s_b = b0 - k) meets the circle
        sa = list(a0 - kk) + [s for k in kk for s in
                              ((np.sqrt(R * R - (b0 - k) ** 2), -np.sqrt(R * R - (b0 - k) ** 2))
                               if abs(b0 - k) < R else ())]
        th = np.unique(np.arcsin(np.clip(np.array(sa + [-R, R]) / R, -1.0, 1.0)))
        A, B = th[:-1], th[1:]
        no = _gl_orders(R * (B - A), gl, gl_mult)
        s_phi = _support(interpolation, r)
        tot = 0.0
        for p in range(A.size):
            if abs(a0 - R * np.sin(0.5 * (A[p] + B[p]))) >= s_phi:      # phi(a0 - s_a) is 0 on the whole piece
                continue
            gx_, gw_ = _gl(int(no[p]))
            T = 0.5 * (A[p] + B[p]) + 0.5 * (B[p] - A[p]) * gx_             # (n_outer,)
            s_a, half_chord = R * np.sin(T), R * np.cos(T)
            fa = _phi_abs(a0 - s_a, interpolation, r)
            # inner integral over s_b in [-hc, hc], split at s_b = b0 - k
            hc = half_chord[:, None]
            ib = np.sort(np.clip(np.concatenate([np.broadcast_to(np.array([-1.0, 1.0]), (hc.shape[0], 2)) * hc,
                                                 np.broadcast_to(b0 - kk, (hc.shape[0], kk.size))], axis=-1),
                                 -hc, hc), axis=-1)
            a2, b2 = ib[:, :-1], ib[:, 1:]
            live = np.abs(b0 - 0.5 * (a2 + b2)) < s_phi                  # inner pieces phi does not vanish on
            hx_, hw_ = _gl(int(_gl_orders(np.where(live, b2 - a2, 0.0).max(), gl, gl_mult)))
            sb = 0.5 * (a2 + b2)[..., None] + 0.5 * (b2 - a2)[..., None] * hx_
            inner = (0.5 * (b2 - a2) * (_phi_abs(b0 - sb, interpolation, r) * hw_).sum(axis=-1)).sum(axis=-1)
            tot = tot + 0.5 * (B[p] - A[p]) * (fa * inner * R * np.cos(T) * gw_).sum()
        out[i] = tot / (np.pi * R * R)
    return out


def disc_weights_plane(center_ab, radius, interpolation='kaiser', r=6, gl=None, gl_mult=1):
    """In-plane weights of a disc of radius ``radius`` (node units) centred at ``center_ab`` (2,):
    (nodes (n, 2) int64, w (n,) UNnormalised in-plane factor). The factor along the disc's normal
    is applied by the caller (it is phi itself, the stage-A point table)."""
    c = np.asarray(center_ab, dtype=np.float64)
    R = float(radius)
    rphi = _support(interpolation, r)
    lo = np.floor(c - R - rphi).astype(np.int64) - 1
    hi = np.ceil(c + R + rphi).astype(np.int64) + 1
    ga, gb = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing='ij')
    nodes = np.stack([ga.ravel(), gb.ravel()], axis=1)
    d = np.abs(nodes - c)
    fa, fb = np.maximum(d[:, 0], d[:, 1]), np.minimum(d[:, 0], d[:, 1])   # fold into one octant
    near = np.hypot(np.maximum(fa - R, 0.0), 0.0) < rphi                   # can reach the disc at all
    near &= np.hypot(np.maximum(fa - rphi, 0.0), np.maximum(fb - rphi, 0.0)) < R
    key = np.stack([fa[near], fb[near]], axis=1)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    vals = _disc_plane(uk[:, 0], uk[:, 1], R, interpolation, r, gl, gl_mult)
    w = np.zeros(nodes.shape[0])
    w[np.nonzero(near)[0]] = vals[np.asarray(inv).reshape(-1)]
    keep = w != 0.0
    return nodes[keep], w[keep]


# ---------------------------------------------------------------------------------------------
# Element orientation from angles (architect review section 14; user ruling 2026-10-05)
# ---------------------------------------------------------------------------------------------
def cosd(a):
    """cos of an angle in degrees, EXACT (0, +1, -1) at every multiple of 90: np.cos(pi/2) is 6e-17,
    which would tilt an axis-aligned element by 1e-17 and push it off the separable path."""
    a = np.mod(np.asarray(a, dtype=np.float64), 360.0)
    out = np.cos(np.deg2rad(a))
    out = np.where(a == 0.0, 1.0, out)
    out = np.where(a == 90.0, 0.0, out)
    out = np.where(a == 180.0, -1.0, out)
    return np.where(a == 270.0, 0.0, out)


def sind(a):
    """sin of an angle in degrees, exact (0, +1, -1) at every multiple of 90 (see cosd)."""
    a = np.mod(np.asarray(a, dtype=np.float64), 360.0)
    out = np.sin(np.deg2rad(a))
    out = np.where(a == 0.0, 0.0, out)
    out = np.where(a == 90.0, 1.0, out)
    out = np.where(a == 180.0, 0.0, out)
    return np.where(a == 270.0, -1.0, out)


def frame_2d(alpha_deg, axes):
    """A 2-D element at angle alpha on the model's two active axes (a, b) = ``axes`` (increasing index):
    t = cos(alpha) e_a + sin(alpha) e_b (the element), n = -sin(alpha) e_a + cos(alpha) e_b (its normal; a
    positive force pushes along n). Returns (n, t) as (k, 3) arrays."""
    al = np.atleast_1d(np.asarray(alpha_deg, dtype=np.float64))
    c, s = cosd(al), sind(al)
    a, b = axes
    n = np.zeros((al.size, 3))
    t = np.zeros((al.size, 3))
    n[:, a], n[:, b] = -s, c
    t[:, a], t[:, b] = c, s
    return n, t


def frame_3d(tilt_deg, azimuth_deg=0.0, roll_deg=0.0):
    """R = R_z(phi) R_y(theta) R_z(psi) (Z-Y-Z: phi = azimuth, theta = tilt, psi = roll) applied to the
    reference element (normal e_z, first edge e_x): n = R e_z = (sin t cos p, sin t sin p, cos t),
    t = R e_x. Every input maps to one rotation; at theta = 0 or 180 only phi +- psi matters, and the
    inputs are NOT rewritten (architect 14.3). Returns (n, t) as (k, 3) arrays."""
    th, ph, ps = np.broadcast_arrays(*[np.atleast_1d(np.asarray(v, dtype=np.float64))
                                       for v in (tilt_deg, azimuth_deg, roll_deg)])
    ct, st, cp, sp, cs, ss = cosd(th), sind(th), cosd(ph), sind(ph), cosd(ps), sind(ps)
    n = np.stack([st * cp, st * sp, ct], axis=1)
    t = np.stack([cp * ct * cs - sp * ss, sp * ct * cs + cp * ss, -st * cs], axis=1)
    return n, t


# ---------------------------------------------------------------------------------------------
# Tilted 3-D elements (O107 stage B2): a box or a disc whose normal is not along a grid axis
# ---------------------------------------------------------------------------------------------
# In the element's own plane (coordinates u along t1, v along t2) every grid axis k contributes a
# factor phi(d_k - g_k . (u, v)), g_k = (t1_k, t2_k), whose kinks are straight lines OBLIQUE to the
# integration axes. Per node the weight is integrated over F = aperture  intersected with  the three
# strips |d_k - g_k . (u, v)| <= s (phi vanishes outside them; s = r for the Kaiser sinc, 1 for the
# hat), and for the hat F is cut again by the three mid-lines g_k . (u, v) = d_k. The outer variable
# u is split at the u of EVERY vertex of that arrangement inside F (line-line and line-circle
# intersections, the circle's extreme points), so inside each slab the boundary curves keep their
# vertical order and the inner limits are smooth functions of u; both levels then take Gauss-Legendre
# quadrature, spectrally convergent on the Kaiser pieces and exact on the hat's cubic pieces. A disc
# takes u = R sin(theta) as its outer variable (no square-root behaviour at the rim), as in B1.
#
# Symmetry is exact BY CONSTRUCTION: the element is first mapped by a signed axis permutation (the
# 48-element cube group, which leaves Phi unchanged) to the representative with the smallest key, and
# each node offset to the smallest one in the orbit of that representative's stabiliser; one weight is
# computed per orbit. So a disc centred on a node is symmetric bitwise under every grid symmetry that
# maps it to itself, and an element turned by a multiple of 90 degrees gets the mapped table bitwise.

def _cube_group():
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for sgn in itertools.product((1, -1), repeat=3):
            S = np.zeros((3, 3), dtype=np.int64)
            for i in range(3):
                S[i, perm[i]] = sgn[i]
            out.append(S)
    return out


_CUBE = _cube_group()


def _dir_key(v):
    """A direction up to sign, as a tuple: the first non-zero component made positive."""
    v = np.asarray(v, dtype=np.float64)
    nz = np.nonzero(v)[0]
    if nz.size and v[nz[0]] < 0:
        v = -v
    return tuple(float(x) + 0.0 for x in v)            # + 0.0 folds -0.0 into 0.0


def _signed_perm(S, v):
    """S @ v for a signed permutation, done as exact component moves (no products, no sums)."""
    out = np.empty(3)
    for i in range(3):
        j = int(np.nonzero(S[i])[0][0])
        out[i] = v[j] if S[i, j] > 0 else -v[j]
    return out


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _element_key(kind, n, t1, t2, half_a, half_b, R):
    if kind == 'disc':
        return ('disc', float(R), _dir_key(n))
    return ('box',) + tuple(sorted([(float(half_a), _dir_key(t1)), (float(half_b), _dir_key(t2))]))


def _disc_frame(n):
    """A deterministic in-plane frame for a disc (its weights do not depend on it): t1 from the grid
    axis least aligned with n (lowest index on ties), t2 = n x t1."""
    k = int(np.argmin(np.abs(n)))
    e = np.zeros(3)
    e[k] = 1.0
    t1 = e - n[k] * n
    t1 = t1 / np.sqrt(t1 @ t1)
    return t1, _cross(n, t1)


def _canonical_element(kind, n, t1, half_a, half_b, R):
    """(canonical (t1, t2, half_a, half_b, R), S mapping the input element onto it, stabiliser of the
    canonical element)."""
    t2 = _cross(n, t1) if kind == 'box' else None
    best, bestS = None, None
    for S in _CUBE:
        nn = _signed_perm(S, n)
        k = _element_key(kind, nn, None if t2 is None else _signed_perm(S, t1),
                         None if t2 is None else _signed_perm(S, t2), half_a, half_b, R)
        if best is None or k < best:
            best, bestS = k, S
    if kind == 'disc':
        nc = np.array(best[2])
        c1, c2 = _disc_frame(nc)
        frame = (c1, c2, 0.0, 0.0, float(R))
        stab = [S for S in _CUBE if _element_key('disc', _signed_perm(S, nc), None, None, 0, 0, R) == best]
    else:
        (ha, d1), (hb, d2) = best[1], best[2]
        c1, c2 = np.array(d1), np.array(d2)
        frame = (c1, c2, ha, hb, 0.0)
        stab = [S for S in _CUBE
                if _element_key('box', None, _signed_perm(S, c1), _signed_perm(S, c2), ha, hb, 0) == best]
    return frame, bestS, stab


def _tilted_one(d, t1, t2, kind, A, B, R, interpolation, r, gl, gl_mult=1):
    """Unnormalised weight of ONE node offset d (3,) for the canonical element (see the block comment)."""
    s = 1.0 if interpolation == 'hat' else float(r)
    g = np.stack([t1, t2], axis=1)                                      # (3, 2): g_k = (t1_k, t2_k)
    lines = []                                                          # alpha u + beta v = gamma
    for k in range(3):
        lines += [(g[k, 0], g[k, 1], d[k] - s), (g[k, 0], g[k, 1], d[k] + s)]
        if interpolation == 'hat':
            lines.append((g[k, 0], g[k, 1], d[k]))
    if kind == 'box':
        lines += [(1.0, 0.0, -A), (1.0, 0.0, A), (0.0, 1.0, -B), (0.0, 1.0, B)]
    L = np.array(lines)
    tol = 1e-9

    def feasible(P):
        ok = np.ones(P.shape[0], dtype=bool)
        if kind == 'box':
            ok &= (np.abs(P[:, 0]) <= A + tol) & (np.abs(P[:, 1]) <= B + tol)
        else:
            ok &= P[:, 0] ** 2 + P[:, 1] ** 2 <= R * R * (1.0 + tol) + tol
        for k in range(3):
            ok &= np.abs(d[k] - P @ g[k]) <= s + tol
        return ok

    # candidate vertices: line-line, line-circle, circle extremes
    i, j = np.triu_indices(L.shape[0], 1)
    det = L[i, 0] * L[j, 1] - L[i, 1] * L[j, 0]
    m = det != 0.0
    i, j, det = i[m], j[m], det[m]
    pu = (L[i, 2] * L[j, 1] - L[i, 1] * L[j, 2]) / det
    pv = (L[i, 0] * L[j, 2] - L[i, 2] * L[j, 0]) / det
    pts = [np.stack([pu, pv], axis=1)]
    if kind == 'disc':
        pts.append(np.array([[-R, 0.0], [R, 0.0]]))
        al, be, ga = L[:, 0], L[:, 1], L[:, 2]
        nn = al * al + be * be
        disc_ = R * R * nn - ga * ga
        ok = disc_ >= 0
        sq = np.sqrt(np.maximum(disc_, 0.0))
        for sgn in (1.0, -1.0):
            u_ = (al * ga + sgn * be * sq) / nn
            v_ = (be * ga - sgn * al * sq) / nn
            pts.append(np.stack([u_[ok], v_[ok]], axis=1))
    P = np.concatenate(pts, axis=0)
    P = P[feasible(P)]
    if P.shape[0] == 0:
        return 0.0
    lo_u, hi_u = (max(P[:, 0].min(), -A), min(P[:, 0].max(), A)) if kind == 'box' else \
        (max(P[:, 0].min(), -R), min(P[:, 0].max(), R))
    ub = np.unique(np.clip(P[:, 0], lo_u, hi_u))
    if ub.size < 2:
        return 0.0
    # points (O123): an outer slab by its length in u (disc: arc length R d(theta)); its inner pieces in
    # v by the longest of them, so every piece has at least 8 points per cell
    if kind == 'disc':
        th = np.unique(np.arcsin(np.clip(ub / R, -1.0, 1.0)))
        a0, b0 = th[:-1], th[1:]
        nu = _gl_orders(R * (b0 - a0), gl, gl_mult)
        K = 1.0 / (np.pi * R * R)
    else:
        a0, b0 = ub[:-1], ub[1:]
        nu = _gl_orders(b0 - a0, gl, gl_mult)
        K = 1.0 / (4.0 * A * B)
    if a0.size == 0:
        return 0.0
    tot = None
    for sl in range(a0.size):
        x_, w_ = _gl(int(nu[sl]))
        if kind == 'disc':
            T = 0.5 * (a0[sl] + b0[sl]) + 0.5 * (b0[sl] - a0[sl]) * x_       # (n_u,)
            U = R * np.sin(T)
            jac = 0.5 * (b0[sl] - a0[sl]) * R * np.cos(T)
            lo_v, hi_v = -R * np.cos(T), R * np.cos(T)
        else:
            U = 0.5 * (a0[sl] + b0[sl]) + 0.5 * (b0[sl] - a0[sl]) * x_
            jac = np.full(U.shape, 0.5 * (b0[sl] - a0[sl]))
            lo_v, hi_v = np.full(U.shape, -B), np.full(U.shape, B)
        mids = []
        for k in range(3):
            if g[k, 1] != 0.0:
                e1 = (d[k] - s - g[k, 0] * U) / g[k, 1]
                e2 = (d[k] + s - g[k, 0] * U) / g[k, 1]
                lo_v = np.maximum(lo_v, np.minimum(e1, e2))
                hi_v = np.minimum(hi_v, np.maximum(e1, e2))
                if interpolation == 'hat':
                    mids.append((d[k] - g[k, 0] * U) / g[k, 1])
        hi_v = np.maximum(hi_v, lo_v)                                   # empty where F has no width
        cuts = [lo_v] + [np.clip(mm, lo_v, hi_v) for mm in mids] + [hi_v]
        cuts = np.sort(np.stack(cuts, axis=-1), axis=-1)                # (n_u, pieces + 1)
        a2, b2 = cuts[..., :-1], cuts[..., 1:]
        y_, v_ = _gl(int(_gl_orders((b2 - a2).max(), gl, gl_mult)))
        V = 0.5 * (a2 + b2)[..., None] + 0.5 * (b2 - a2)[..., None] * y_  # (n_u, pieces, n_v)
        Uq = U[:, None, None]
        f = (_phi_abs(d[0] - Uq * t1[0] - V * t2[0], interpolation, r)
             * _phi_abs(d[1] - Uq * t1[1] - V * t2[1], interpolation, r)
             * _phi_abs(d[2] - Uq * t1[2] - V * t2[2], interpolation, r))
        # ordered sums (see segment_weights_2d): the result must not depend on memory alignment
        q = f[..., 0] * v_[0]
        for m_ in range(1, y_.size):
            q = q + f[..., m_] * v_[m_]
        q = 0.5 * (b2 - a2) * q                                         # (n_u, pieces)
        inner = q[..., 0]
        for m_ in range(1, q.shape[-1]):
            inner = inner + q[..., m_]
        o = inner * jac                                                 # (n_u,)
        acc = o[0] * w_[0]
        for m_ in range(1, x_.size):
            acc = acc + o[m_] * w_[m_]
        tot = acc if tot is None else tot + acc
    return float(K * tot)


def tilted_weights_3d(center, normal, kind, size, tangent=None, interpolation='kaiser', r=6, gl=None, gl_mult=1):
    """Weights of a zero-thickness 3-D element whose normal is not (necessarily) along a grid axis.

    center   (3,) position in node units (equal spacing on the three axes is the caller's rule)
    normal   (3,) unit normal; tangent (3,) unit first edge of a box (orthogonal to normal)
    kind     'box' (size = (a, b) full edge lengths along tangent and normal x tangent, node units)
             or 'disc' (size = diameter, node units)
    gl: Gauss-Legendre points per piece and level. None = the O123 rule (_gl_orders: max(32, ceil(8 L))
    for a piece of L cells); an integer = that fixed order (B2 shipped 32: PREREG_O107_B2 run 1).
    Returns (nodes (n, 3) int64, w (n,) normalised, raw_sum)."""
    c = np.asarray(center, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    if kind == 'box':
        t1 = np.asarray(tangent, dtype=np.float64)
        A, B, R = 0.5 * float(size[0]), 0.5 * float(size[1]), 0.0
        (c1, c2, A, B, _), S0, stab = _canonical_element('box', n, t1, A, B, 0.0)
        tt1, tt2 = t1, _cross(n, t1)
        # the canonical frame may swap which edge is called a; bound the extent for either assignment
        ext = np.maximum(A * np.abs(tt1) + B * np.abs(tt2), B * np.abs(tt1) + A * np.abs(tt2))
    elif kind == 'disc':
        R = 0.5 * float(size)
        (c1, c2, _, _, R), S0, stab = _canonical_element('disc', n, None, 0.0, 0.0, R)
        A = B = 0.0
        ext = R * np.sqrt(np.maximum(0.0, 1.0 - n * n))
    else:
        raise ValueError(f"tilted element kind must be 'box' or 'disc', got {kind!r}")
    s = 1.0 if interpolation == 'hat' else float(r)
    lo = np.floor(c - ext - s).astype(np.int64) - 1
    hi = np.ceil(c + ext + s).astype(np.int64) + 1
    grids = np.meshgrid(*[np.arange(lo[k], hi[k] + 1) for k in range(3)], indexing='ij')
    nodes = np.stack([gg.ravel() for gg in grids], axis=1)
    d = nodes - c
    near = np.abs(d @ n) < s * np.abs(n).sum() + 1e-9                    # Phi vanishes farther off the plane
    nodes, d = nodes[near], d[near]
    # canonical offsets: map by S0, then the smallest image under the stabiliser
    dS = np.stack([_signed_perm(S0, v) for v in d]) if d.shape[0] else d
    keys = []
    for v in dS:
        best = None
        for S in stab:
            k = tuple(float(x) + 0.0 for x in _signed_perm(S, v))
            if best is None or k < best:
                best = k
        keys.append(best)
    uk, inv = np.unique(np.array(keys), axis=0, return_inverse=True)
    vals = np.array([_tilted_one(uk[i], c1, c2, kind, A, B, R, interpolation, r, gl, gl_mult)
                     for i in range(uk.shape[0])])
    w = vals[np.asarray(inv).reshape(-1)]
    keep = w != 0.0
    nodes, w = nodes[keep], w[keep]
    raw = float(np.sum(np.sort(w)))
    return nodes, w / raw, raw
