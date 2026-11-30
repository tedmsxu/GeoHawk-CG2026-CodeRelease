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

"""Plane-wave reference for elastic VTI: Christoffel, Thomsen, stability, CFL scans.

Written from VTI_DEVITO_PDE.tex Part I; equation numbers below refer to that document.
MUST NOT import GeoHawk (divergence D-3).

Conventions: z is the symmetry axis; theta is measured FROM the symmetry axis, so theta=0 is
vertical and theta=pi/2 is horizontal. Stiffnesses are Pa, densities kg/m^3, velocities m/s.
Every routine is vectorised over theta and accepts scalar or array stiffnesses (the array form
is what the pointwise model gates need).
"""
import numpy as np

__all__ = [
    "VTI", "stiffness_from_thomsen", "thomsen_from_stiffness", "delta_lower_bound", "delta_upper_bound", "thomsen_is_admissible", "thomsen_roundtrip_atol",
    "christoffel_matrix", "phase_velocities", "phase_velocities_from_eig",
    "dphase_dtheta", "group_velocity", "polarization_angle",
    "stability_residuals", "is_positive_definite",
    "vmax_phase", "vmin_group_qsv", "becache_violation",
]


class VTI(dict):
    """A VTI stiffness set: c11, c13, c33, c44, c66, rho. ``c12`` is DERIVED, never stored
    (Part I eq. 8) -- storing it independently is the single most common porting bug, so this
    reference refuses to hold it."""

    _KEYS = ("c11", "c13", "c33", "c44", "c66", "rho")

    def __init__(self, c11, c13, c33, c44, c66, rho):
        super().__init__(c11=c11, c13=c13, c33=c33, c44=c44, c66=c66, rho=rho)

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    @property
    def c12(self):
        return self["c11"] - 2.0 * self["c66"]

    def as_voigt(self):
        """The full 6x6 Voigt matrix (Part I eq. 8), for scalar entries only."""
        c11, c13, c33 = float(self.c11), float(self.c13), float(self.c33)
        c44, c66 = float(self.c44), float(self.c66)
        c12 = c11 - 2.0 * c66
        C = np.zeros((6, 6), dtype=np.float64)
        C[0, 0] = C[1, 1] = c11
        C[2, 2] = c33
        C[0, 1] = C[1, 0] = c12
        C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = c13
        C[3, 3] = C[4, 4] = c44
        C[5, 5] = c66
        return C


# ---------------------------------------------------------------- Thomsen <-> stiffness
def delta_lower_bound(c33, c44):
    """Realizability bound on delta (Part I, box after eq. 15): the radicand of eq. (15) is
    non-negative only for  delta >= -(c33 - c44) / (2 c33).  A delta below this is not an
    elastic medium at that Vp0/Vs0, and must RAISE rather than be clipped."""
    return -(np.asarray(c33, dtype=np.float64) - np.asarray(c44, dtype=np.float64)) \
        / (2.0 * np.asarray(c33, dtype=np.float64))


def delta_upper_bound(vp0, vs0, rho, epsilon, gamma):
    """Upper bound on delta from POSITIVE DEFINITENESS -- divergence D-20.

    Part I's realizability box (after eq. 15) gives only a LOWER bound, from the radicand of
    eq. (15) being non-negative. That is necessary but NOT sufficient: the normal block of the
    stiffness must also be positive definite, (c11 - c66) c33 > c13^2, and since c13 grows with
    delta this caps delta from above. Writing L = (c11 - c66) c33 and c13 = sqrt(R) - c44 with
    R = 2 delta c33 (c33-c44) + (c33-c44)^2, the condition sqrt(R) < c44 + sqrt(L) gives

        delta  <  [ (c44 + sqrt(L))^2 - (c33 - c44)^2 ] / [ 2 c33 (c33 - c44) ].

    Verified against the positive-definiteness test on 4000 random media, just inside and just
    outside the bound: 8000/8000 correct. It BINDS in practice -- at Vp0/Vs0 = 2 with
    epsilon = -0.1 and gamma = 0.5 the admissible window is delta in [-0.375, +0.049], i.e. the
    upper bound is reached long before the lower one."""
    vp0, vs0, rho = (np.asarray(x, dtype=np.float64) for x in (vp0, vs0, rho))
    epsilon, gamma = np.asarray(epsilon, np.float64), np.asarray(gamma, np.float64)
    c33, c44 = rho * vp0 ** 2, rho * vs0 ** 2
    c11, c66 = c33 * (1.0 + 2.0 * epsilon), c44 * (1.0 + 2.0 * gamma)
    L = (c11 - c66) * c33
    return ((c44 + np.sqrt(np.maximum(L, 0.0))) ** 2 - (c33 - c44) ** 2) / (2.0 * c33 * (c33 - c44))


def thomsen_is_admissible(vp0, vs0, rho, epsilon, delta, gamma, convention=True):
    """The COMPLETE admissible set for a Thomsen tuple -- wider than Part I states.

    Part I gives one box (the realizability lower bound on delta after eq. 15). Three further
    constraints bind in practice, and a gate that draws random media without them fails on its
    own fixtures rather than on the code:

      1. delta >= delta_lower_bound        eq. (15) has a real root                (Part I)
      2. delta <  delta_upper_bound        (c11 - c66) c33 > c13^2, i.e. PD        (D-20)
      3. c11 > c66                         PD of the normal block                  (eq. 39)
      4. c11 > 2 c66                       the c12 > 0 CONVENTION, optional        (D-1)

    In Thomsen variables with r = Vp0/Vs0, conditions 3 and 4 read
    r^2 (1+2 epsilon) > (1+2 gamma) and r^2 (1+2 epsilon) > 2 (1+2 gamma): a slow-S, strongly
    gamma-anisotropic medium can fail them even when delta is perfectly reasonable.

    Returns a boolean array."""
    vp0, vs0, rho = (np.asarray(x, dtype=np.float64) for x in (vp0, vs0, rho))
    epsilon, delta, gamma = (np.asarray(x, np.float64) for x in (epsilon, delta, gamma))
    c33, c44 = rho * vp0 ** 2, rho * vs0 ** 2
    c11, c66 = c33 * (1.0 + 2.0 * epsilon), c44 * (1.0 + 2.0 * gamma)
    ok = (delta >= delta_lower_bound(c33, c44)) \
        & (delta < delta_upper_bound(vp0, vs0, rho, epsilon, gamma)) \
        & (c11 > c66) & (c33 > 0) & (c44 > 0) & (c66 > 0)
    if convention:
        ok = ok & (c11 > 2.0 * c66)
    return ok


def stiffness_from_thomsen(vp0, vs0, rho, epsilon, delta, gamma):
    """Part I eq. (13)-(15), exact (no weak-anisotropy assumption). Takes the POSITIVE root of
    eq. (15): the negative root gives c13 + c44 < 0, which leaves every phase velocity in the
    model unchanged (eq. 32 depends on (c13+c44)^2) while reversing the qP polarization sense.
    Only gate G2.5 can see that, which is why the root choice is pinned here and tested."""
    vp0, vs0, rho = (np.asarray(x, dtype=np.float64) for x in (vp0, vs0, rho))
    epsilon, delta, gamma = (np.asarray(x, dtype=np.float64) for x in (epsilon, delta, gamma))
    c33 = rho * vp0 ** 2
    c44 = rho * vs0 ** 2
    c11 = c33 * (1.0 + 2.0 * epsilon)
    c66 = c44 * (1.0 + 2.0 * gamma)
    radicand = 2.0 * delta * c33 * (c33 - c44) + (c33 - c44) ** 2
    if np.any(radicand < 0.0):
        bad = np.argwhere(np.atleast_1d(radicand) < 0.0)
        raise ValueError(
            f"delta below the realizability bound at {len(bad)} point(s): eq. (15) has no real "
            f"root. The bound at this Vp0/Vs0 is delta >= "
            f"{np.min(np.atleast_1d(delta_lower_bound(c33, c44))):.6f}; got min(delta)="
            f"{np.min(np.atleast_1d(delta)):.6f}. This is not an elastic medium -- raise, "
            f"never clip.")
    c13 = np.sqrt(radicand) - c44
    return VTI(c11=c11, c13=c13, c33=c33, c44=c44, c66=c66, rho=rho)


def thomsen_from_stiffness(m):
    """Part I eq. (10)-(12). Exact inverse of :func:`stiffness_from_thomsen` for any physically
    admissible medium; the round trip is gate G0.3."""
    c11, c13, c33 = (np.asarray(m[k], dtype=np.float64) for k in ("c11", "c13", "c33"))
    c44, c66, rho = (np.asarray(m[k], dtype=np.float64) for k in ("c44", "c66", "rho"))
    if np.any(c44 <= 0):
        raise ValueError("thomsen_from_stiffness needs c44 > 0 (vs0 = 0 makes gamma undefined).")
    vp0 = np.sqrt(c33 / rho)
    vs0 = np.sqrt(c44 / rho)
    epsilon = (c11 - c33) / (2.0 * c33)
    gamma = (c66 - c44) / (2.0 * c44)
    delta = ((c13 + c44) ** 2 - (c33 - c44) ** 2) / (2.0 * c33 * (c33 - c44))
    return dict(vp0=vp0, vs0=vs0, rho=rho, epsilon=epsilon, delta=delta, gamma=gamma)


# ---------------------------------------------------------------- Christoffel
def christoffel_matrix(m, theta):
    """Part I eq. (30): G for n = (sin theta, 0, cos theta). Returns (..., 3, 3)."""
    th = np.asarray(theta, dtype=np.float64)
    s, c = np.sin(th), np.cos(th)
    c11, c13, c33 = (np.float64(m["c11"]), np.float64(m["c13"]), np.float64(m["c33"]))
    c44, c66 = np.float64(m["c44"]), np.float64(m["c66"])
    G = np.zeros(th.shape + (3, 3), dtype=np.float64)
    G[..., 0, 0] = c11 * s ** 2 + c44 * c ** 2
    G[..., 1, 1] = c66 * s ** 2 + c44 * c ** 2
    G[..., 2, 2] = c44 * s ** 2 + c33 * c ** 2
    G[..., 0, 2] = G[..., 2, 0] = (c13 + c44) * s * c
    return G


def christoffel_matrix_kvec(m, kvec):
    """$G_{ik} = c_{ijkl} k_j k_l$ for an ARBITRARY wavevector (not a unit direction).

    Needed by the discrete dispersion relation (eq. 49), where the modified wavevector
    $\\tilde k$ is scaled differently on each axis and therefore does NOT point along the
    original propagation direction -- so eq. (30), which is written for a unit $n$ in the x-z
    plane, cannot be used there. Expanding $c_{ijkl}k_jk_l$ for the VTI matrix (eq. 8):

        G11 = c11 kx^2 + c66 ky^2 + c44 kz^2
        G22 = c66 kx^2 + c11 ky^2 + c44 kz^2
        G33 = c44 (kx^2 + ky^2) + c33 kz^2
        G12 = (c12 + c66) kx ky = (c11 - c66) kx ky
        G13 = (c13 + c44) kx kz
        G23 = (c13 + c44) ky kz

    Note G12's coefficient is c11 - c66, which follows from c12 = c11 - 2 c66: an implementation
    that stores c12 independently gets this term wrong while leaving the x-z plane (and hence
    eq. 30) untouched. Returns (..., 3, 3); for a unit vector in the x-z plane it reproduces
    eq. (30) exactly, which is asserted in the gates.
    """
    k = np.asarray(kvec, dtype=np.float64)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    c11, c13, c33 = (np.asarray(m[s], np.float64) for s in ("c11", "c13", "c33"))
    c44, c66 = np.asarray(m["c44"], np.float64), np.asarray(m["c66"], np.float64)
    G = np.zeros(k.shape[:-1] + (3, 3), dtype=np.float64)
    G[..., 0, 0] = c11 * kx ** 2 + c66 * ky ** 2 + c44 * kz ** 2
    G[..., 1, 1] = c66 * kx ** 2 + c11 * ky ** 2 + c44 * kz ** 2
    G[..., 2, 2] = c44 * (kx ** 2 + ky ** 2) + c33 * kz ** 2
    G[..., 0, 1] = G[..., 1, 0] = (c11 - c66) * kx * ky
    G[..., 0, 2] = G[..., 2, 0] = (c13 + c44) * kx * kz
    G[..., 1, 2] = G[..., 2, 1] = (c13 + c44) * ky * kz
    return G


def phase_velocities(m, theta):
    """Part I eq. (31)-(33), the closed form. Returns (v_qP, v_qSV, v_SH)."""
    th = np.asarray(theta, dtype=np.float64)
    s2, c2 = np.sin(th) ** 2, np.cos(th) ** 2
    c11, c13, c33 = (np.asarray(m[k], np.float64) for k in ("c11", "c13", "c33"))
    c44, c66, rho = (np.asarray(m[k], np.float64) for k in ("c44", "c66", "rho"))
    A = c11 * s2 + c33 * c2 + c44
    P = (c11 - c44) * s2 - (c33 - c44) * c2
    D = P ** 2 + 4.0 * (c13 + c44) ** 2 * s2 * c2
    sq = np.sqrt(np.maximum(D, 0.0))
    v_qp = np.sqrt(0.5 * (A + sq) / rho)
    v_qsv = np.sqrt(np.maximum(0.5 * (A - sq), 0.0) / rho)
    v_sh = np.sqrt((c66 * s2 + c44 * c2) / rho)
    return v_qp, v_qsv, v_sh


def phase_velocities_from_eig(m, theta):
    """The SAME three velocities obtained by eigen-decomposing eq. (30) instead of using the
    closed form. Two independent routes inside the reference: if they ever disagree, the
    reference itself is wrong and every gate built on it is void. Returns (v_qP, v_qSV, v_SH)
    with the SH branch identified as the eigenvector along y (VTI decouples it exactly)."""
    th = np.atleast_1d(np.asarray(theta, dtype=np.float64))
    rho = float(np.asarray(m["rho"]))
    G = christoffel_matrix(m, th)
    out = np.zeros((3,) + th.shape, dtype=np.float64)
    for i in np.ndindex(th.shape):
        w, V = np.linalg.eigh(G[i])
        sh_idx = int(np.argmax(np.abs(V[1, :])))          # the y-polarised branch is SH
        rest = [j for j in range(3) if j != sh_idx]
        rest.sort(key=lambda j: w[j])
        out[0][i] = np.sqrt(max(w[rest[1]], 0.0) / rho)   # larger of the in-plane pair -> qP
        out[1][i] = np.sqrt(max(w[rest[0]], 0.0) / rho)   # smaller                      -> qSV
        out[2][i] = np.sqrt(max(w[sh_idx], 0.0) / rho)
    if np.isscalar(theta) or np.asarray(theta).ndim == 0:
        return out[0][0], out[1][0], out[2][0]
    return out[0], out[1], out[2]


def dphase_dtheta(m, theta, mode="qP"):
    """Analytic d v / d theta of eq. (31)-(33) -- needed for the group velocity (35).

    Differentiating with s = sin^2, c = cos^2, s' = -c' = sin 2t:
        A'  = (c11 - c33) sin 2t
        P'  = (c11 + c33 - 2 c44) sin 2t
        D'  = 2 P P' + 4 (c13+c44)^2 sin 2t cos 2t
        (rho v^2)' = (A' +- D'/(2 sqrt D)) / 2      ->   v' = that / (2 rho v)
    At a kiss point (D = 0) the two in-plane branches touch and dv/dtheta is not defined; we
    fall back to a central difference there rather than dividing by zero.
    """
    th = np.asarray(theta, dtype=np.float64)
    c11, c13, c33 = (np.asarray(m[k], np.float64) for k in ("c11", "c13", "c33"))
    c44, c66, rho = (np.asarray(m[k], np.float64) for k in ("c44", "c66", "rho"))
    s2t, c2t = np.sin(2.0 * th), np.cos(2.0 * th)
    v_qp, v_qsv, v_sh = phase_velocities(m, th)

    if mode == "SH":
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(v_sh > 0, (c66 - c44) * s2t / (2.0 * rho * np.maximum(v_sh, 1e-300)), 0.0)

    s2, c2 = np.sin(th) ** 2, np.cos(th) ** 2
    P = (c11 - c44) * s2 - (c33 - c44) * c2
    D = P ** 2 + 4.0 * (c13 + c44) ** 2 * s2 * c2
    Ap = (c11 - c33) * s2t
    Pp = (c11 + c33 - 2.0 * c44) * s2t
    Dp = 2.0 * P * Pp + 4.0 * (c13 + c44) ** 2 * s2t * c2t
    sign = 1.0 if mode == "qP" else -1.0
    v = v_qp if mode == "qP" else v_qsv
    small = D <= 1e-12 * np.maximum(P ** 2, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = 0.5 * (Ap + sign * Dp / (2.0 * np.sqrt(np.where(small, 1.0, D))))
        dv = num / (2.0 * rho * np.where(v > 0, v, 1.0))
    if np.any(small):                                  # kiss point: central difference fallback
        h = 1e-6
        vp_ = phase_velocities(m, th + h)[0 if mode == "qP" else 1]
        vm_ = phase_velocities(m, th - h)[0 if mode == "qP" else 1]
        dv = np.where(small, (vp_ - vm_) / (2.0 * h), dv)
    return np.where(v > 0, dv, 0.0)


def group_velocity(m, theta, mode="qP"):
    """Part I eq. (35): |Vg| = sqrt(v^2 + (dv/dtheta)^2) and the ray angle theta_g.
    Returns (magnitude, theta_g)."""
    v = phase_velocities(m, theta)[{"qP": 0, "qSV": 1, "SH": 2}[mode]]
    dv = dphase_dtheta(m, theta, mode)
    mag = np.sqrt(v ** 2 + dv ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        theta_g = np.asarray(theta, np.float64) + np.arctan2(dv, np.where(v > 0, v, 1.0))
    return mag, theta_g


def polarization_angle(m, theta):
    """Part I eq. (34): the qP polarization angle psi from the symmetry axis.

    Note the asymmetry that makes gate G2.5 necessary: eq. (31) depends on (c13+c44)^2 while
    this depends on (c13+c44) LINEARLY. The sign of c13+c44 is invisible to every velocity,
    traveltime and dispersion measurement and lives ONLY here."""
    th = np.asarray(theta, dtype=np.float64)
    c11, c13, c33 = (np.asarray(m[k], np.float64) for k in ("c11", "c13", "c33"))
    c44 = np.asarray(m["c44"], np.float64)
    num = 2.0 * (c13 + c44) * np.sin(th) * np.cos(th)
    den = (c11 - c44) * np.sin(th) ** 2 - (c33 - c44) * np.cos(th) ** 2
    # BRANCH (found 2026-08-11 by comparing against the Christoffel eigenvector). tan(2 psi)
    # determines psi only up to 90 degrees, and the two in-plane modes ARE 90 degrees apart, so a
    # careless arctan2 returns the qSV polarization instead of the qP one. The check that settles
    # it is the vertical limit: at theta = 0 the qP motion is along the symmetry axis, psi = 0.
    # With `den` as written, arctan2(0, den<0) = pi and psi comes out 90 degrees -- the qSV
    # branch. Negating the denominator selects qP, and then psi(0) = 0 and psi(90 deg) = 90 deg,
    # which is asserted in test_polarization_branch_matches_the_eigenvector.
    return 0.5 * np.arctan2(num, -den)


# ---------------------------------------------------------------- admissibility
def stability_residuals(m):
    """Part I eq. (39) as SIGNED residuals (positive = satisfied), so a gate can report which
    inequality failed and by how much instead of a boolean (Part II design principle 5).

    Two families, deliberately separated (divergence D-1):
      ``pd_*``          strict positive definiteness -- what well-posedness actually requires;
                        the normal block gives c11 > c66 and (c11 - c66) c33 > c13^2.
      ``convention_*``  the stronger  c11 > 2 c66  (equivalently c12 > 0, i.e. lambda > 0 in the
                        isotropic limit). NOT required by positive definiteness -- auxetic solids
                        are stable -- but it is what the existing isotropic GeoHawk MaterialGrid
                        enforces via vp^2 >= 2 vs^2, and the user chose the strict reading, so
                        VTI matches it. Kept separate so it can be relaxed without touching PD.
    """
    c11, c13, c33 = (np.asarray(m[k], np.float64) for k in ("c11", "c13", "c33"))
    c44, c66 = np.asarray(m["c44"], np.float64), np.asarray(m["c66"], np.float64)
    return {
        "pd_c11": c11,
        "pd_c33": c33,
        "pd_c44": c44,
        "pd_c66": c66,
        "pd_c11_gt_c66": c11 - c66,
        "pd_normal_2x2": (c11 - c66) * c33 - c13 ** 2,
        "convention_c11_gt_2c66": c11 - 2.0 * c66,
    }


def is_positive_definite(m, strict_convention=True):
    """True iff every residual is > 0. ``strict_convention`` includes the c11 > 2 c66 rule."""
    r = stability_residuals(m)
    keys = [k for k in r if k.startswith("pd_")]
    if strict_convention:
        keys += [k for k in r if k.startswith("convention_")]
    return bool(np.all([np.all(r[k] > 0) for k in keys]))


def vmax_phase(m, n_angles=181):
    """The CFL bound's V_max (Part I §8.5 box): the maximum over ALL propagation angles of the
    largest phase velocity. NOT max(Vp0, Vp_hor) -- for some (epsilon, delta) the qP maximum
    sits at an oblique angle and exceeds both symmetry-direction values, which is exactly the
    silent late-time instability gate G0.6 exists to prevent."""
    th = np.linspace(0.0, 0.5 * np.pi, int(n_angles))
    v = phase_velocities(m, th)[0]
    k = int(np.argmax(v))
    return float(v[k]), float(th[k])


def vmin_group_qsv(m, n_angles=721):
    """The grid-sampling V_min (Part I §8.6): the minimum over angles of the qSV GROUP speed.
    Under triplication this falls well below Vs0, and using Vs0 instead is the most common cause
    of an under-resolved elastic VTI run."""
    th = np.linspace(0.0, 0.5 * np.pi, int(n_angles))
    mag, _ = group_velocity(m, th, mode="qSV")
    k = int(np.argmin(mag))
    return float(mag[k]), float(th[k])


def thomsen_roundtrip_atol(m):
    """ABSOLUTE round-trip floors for the three ANISOTROPY parameters -- divergence D-18.

    Part II's G0.3 asks for a RELATIVE error <= 10 eps_mach on every Thomsen parameter. For
    epsilon, delta and gamma that is unachievable by ANY implementation, because all three are
    defined as a difference of nearly-equal quantities divided by one of them (eq. 11-12):

        epsilon = (c11 - c33) / (2 c33)          with c11 = c33 (1 + 2 epsilon)
        gamma   = (c66 - c44) / (2 c44)          with c66 = c44 (1 + 2 gamma)
        delta   = [(c13+c44)^2 - (c33-c44)^2] / [2 c33 (c33-c44)]

    Round-tripping through the stiffnesses therefore loses the small parameter to cancellation:
    the ABSOLUTE error stays at round-off while the RELATIVE error grows like 1/|parameter|.
    Measured over 20000 random admissible media: 1.5e-12 worst relative, at parameters of order
    1e-5 -- entirely consistent with the predicted absolute floors below and NOT a defect.

    A gate must therefore assert an ABSOLUTE tolerance on (epsilon, delta, gamma) and a RELATIVE
    one on (vp0, vs0, rho). Loosening the *relative* tolerance to make the small-parameter cases
    pass would blind the gate at large anisotropy, which is precisely the quiet-relaxation failure
    the anti-gaming protocol exists to prevent.

    Returns {'epsilon': atol, 'delta': atol, 'gamma': atol}.
    """
    e = np.finfo(np.float64).eps
    c33, c44 = np.asarray(m["c33"], np.float64), np.asarray(m["c44"], np.float64)
    return {"epsilon": float(e / 2.0),
            "gamma": float(e / 2.0),
            "delta": float(np.max(e * (c33 - c44) / (2.0 * c33)))}


def becache_violation(m, face_normals=((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
                      n_angles=361, tol=1e-12):
    """Becache-Fauqueux-Joly PML admissibility, evaluated as the GEOMETRIC CRITERION ITSELF
    rather than as a transcribed algebraic specialisation.

    The criterion (Part I §9.2 box): for every mode and every wavevector, the components of
    PHASE and GROUP velocity normal to the PML interface must have the SAME sign. A medium that
    violates it supports backward waves, which a PML amplifies instead of absorbing -- an
    instability that is intrinsic to the continuous problem and cannot be discretised away.

    We implement the definition directly because it needs nothing but the Christoffel solve
    already in this module, and because a formula copied from memory is exactly the sort of
    thing this whole gate system exists to prevent. Returns a dict per mode holding the worst
    (most negative) value of  (n.v_phase)(n.v_group)  normalised by |v_phase||v_group|, together
    with the angle at which it occurs. Strictly negative beyond ``tol`` means violated.

    Directions in which the wave does not propagate across the face at all (n.v_phase = 0, e.g.
    vertical propagation against an x-normal face) give a product of exactly zero and carry NO
    information about backward waves; they are masked out. Testing ``<= 0`` instead of ``< -tol``
    would report every medium as violating, on the strength of those trivial zeros.
    """
    th = np.linspace(0.0, np.pi, int(n_angles))          # full half-space: both signs of n_x
    out = {}
    for mode in ("qP", "qSV", "SH"):
        v = phase_velocities(m, th)[{"qP": 0, "qSV": 1, "SH": 2}[mode]]
        mag, th_g = group_velocity(m, th, mode=mode)
        # phase direction is n(theta); group direction is n(theta_g), both in the x-z plane
        p = np.stack([v * np.sin(th), np.zeros_like(th), v * np.cos(th)], axis=-1)
        g = np.stack([mag * np.sin(th_g), np.zeros_like(th), mag * np.cos(th_g)], axis=-1)
        worst, worst_th, worst_n = np.inf, None, None
        for nrm in face_normals:
            nrm = np.asarray(nrm, dtype=np.float64)
            nrm = nrm / np.linalg.norm(nrm)
            pn, gn = p @ nrm, g @ nrm
            denom = np.maximum(v * mag, 1e-300)
            prod = (pn * gn) / denom
            informative = np.abs(prod) > tol             # drop the non-propagating directions
            if not np.any(informative):
                continue
            idx = np.flatnonzero(informative)
            k = idx[int(np.argmin(prod[idx]))]
            if prod[k] < worst:
                worst, worst_th, worst_n = float(prod[k]), float(th[k]), tuple(nrm)
        if worst is np.inf:
            worst = 0.0
        out[mode] = {"worst": worst, "theta": worst_th, "normal": worst_n,
                     "violated": bool(worst < -tol)}
    out["violated"] = any(out[k]["violated"] for k in ("qP", "qSV", "SH"))
    return out
