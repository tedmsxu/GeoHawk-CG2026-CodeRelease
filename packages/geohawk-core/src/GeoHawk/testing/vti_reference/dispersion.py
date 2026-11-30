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

"""The EXACT discrete dispersion relation of the staggered (2,N) velocity-stress scheme.

Part I eq. (40), (47)-(49). MUST NOT import GeoHawk (divergence D-3) -- in particular the FD
weights below are written out from the table in Part I §8.2 rather than queried from devito, so
a wrong weight in the solver cannot hide behind a matching wrong weight in the gate.

This module is what turns an accuracy test into an IDENTITY test: the scheme does not merely
converge to the continuum dispersion relation, it satisfies eq. (49) exactly, to round-off, at
every wavenumber and angle. A convergence test with a fitted slope of 3.7 instead of 4.0 leaves
you guessing; an identity does not. Gates G1.1 and G4.1 are built on it.
"""
import numpy as np

from .christoffel import christoffel_matrix_kvec

__all__ = ["FD_WEIGHTS", "staggered_fd_weights", "modified_wavenumber", "modified_wavevector",
           "modified_frequency", "frequency_from_modified", "discrete_christoffel", "PLATFORM_FD_DIGITS", "platform_fd_weights",
           "platform_modified_wavenumber", "platform_modified_wavevector",
           "platform_wavenumber_penalty", "fd_first_moment_error",
           "max_courant_number"]

# Part I §8.2: staggered first-derivative weights a_m for orders 2, 4, 6, 8. Written as exact
# rationals so the values carry no transcription round-off of their own.
FD_WEIGHTS = {
    2: (1.0,),
    4: (9.0 / 8.0, -1.0 / 24.0),
    6: (75.0 / 64.0, -25.0 / 384.0, 3.0 / 640.0),
    8: (1225.0 / 1024.0, -245.0 / 3072.0, 49.0 / 5120.0, -5.0 / 7168.0),
}


def staggered_fd_weights(order):
    try:
        return np.asarray(FD_WEIGHTS[int(order)], dtype=np.float64)
    except KeyError:
        raise ValueError(f"no reference weights for space order {order}; have "
                         f"{sorted(FD_WEIGHTS)}.")


def modified_wavenumber(k, dx, order):
    """Part I eq. (47). The staggered operator (40) maps exp(i k x) -> i ktilde exp(i k x) with

        ktilde(k) = (2/dx) * sum_m a_m sin[(m - 1/2) k dx].

    ktilde -> k as dx -> 0; the DIFFERENCE is the entire numerical dispersion of the scheme.
    Note the half-integer offset (m - 1/2): using integer offsets is a real and common bug that
    silently drops the scheme to second order, and it shows up here immediately."""
    a = staggered_fd_weights(order)
    k = np.asarray(k, dtype=np.float64)
    m = np.arange(1, len(a) + 1, dtype=np.float64)
    return (2.0 / float(dx)) * np.tensordot(a, np.sin(np.multiply.outer(m - 0.5, k * float(dx))),
                                            axes=(0, 0))


def modified_wavevector(kvec, spacing, order):
    """Per-axis application of eq. (47). NOTE that ktilde is scaled differently on each axis, so
    it does NOT point along kvec -- which is precisely why the discrete Christoffel matrix must
    be built from the vector (christoffel_matrix_kvec) and not from a propagation angle."""
    kvec = np.asarray(kvec, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    return np.stack([modified_wavenumber(kvec[..., i], spacing[i], order) for i in range(3)],
                    axis=-1)


def modified_frequency(omega, dt):
    """Part I eq. (48): the leapfrog time operator gives omegatilde = (2/dt) sin(omega dt / 2)."""
    return (2.0 / float(dt)) * np.sin(np.asarray(omega, dtype=np.float64) * float(dt) / 2.0)


def frequency_from_modified(omega_tilde, dt):
    """Invert eq. (48). |omegatilde| dt / 2 > 1 has no real solution: that IS the CFL limit of
    the scheme, and hitting it means the requested mode is unstable rather than merely
    inaccurate -- so we raise instead of returning a nan that would propagate into a gate."""
    x = np.asarray(omega_tilde, dtype=np.float64) * float(dt) / 2.0
    if np.any(np.abs(x) > 1.0):
        raise ValueError(
            f"|omegatilde|*dt/2 = {float(np.max(np.abs(x))):.6f} > 1: this mode is beyond the "
            f"scheme's stability limit, so eq. (48) has no real inverse. Reduce dt or the "
            f"wavenumber -- do not clip.")
    return (2.0 / float(dt)) * np.arcsin(x)


def discrete_christoffel(m, kvec, spacing, dt, order, mode="qP"):
    """Part I eq. (49): the scheme supports exactly those (k, omega) with

        det[ G(ktilde) - rho * omegatilde^2 I ] = 0.

    Same Christoffel matrix as the continuum, evaluated at the MODIFIED wavevector. Returns
    ``(omega, U)``: the exact numerical angular frequency the scheme will exhibit for this
    discrete plane wave, and its polarization (unit eigenvector). Modes are labelled by
    eigenvalue order within the x-z plane, with SH identified as the y-polarised branch, exactly
    as in :func:`christoffel.phase_velocities_from_eig`.

    Feeding a solver the mode (ktilde, U, omega) computed here and measuring the frequency it
    actually produces converts the accuracy question into an identity: they must agree to
    ~1e-10 relative, with no fitted slope and no asymptotic regime to reach.
    """
    ktil = modified_wavevector(np.asarray(kvec, dtype=np.float64), spacing, order)
    G = christoffel_matrix_kvec(m, ktil)
    rho = float(np.asarray(m["rho"]))
    w, V = np.linalg.eigh(G)
    sh_idx = int(np.argmax(np.abs(V[1, :])))
    rest = sorted([j for j in range(3) if j != sh_idx], key=lambda j: w[j])
    idx = {"qP": rest[1], "qSV": rest[0], "SH": sh_idx}[mode]
    omega_tilde = np.sqrt(max(float(w[idx]), 0.0) / rho)
    return float(frequency_from_modified(omega_tilde, dt)), np.asarray(V[:, idx], dtype=np.float64)


#: Significant DECIMAL digits the toolchain keeps in a finite-difference weight -- divergence
#: D-19. devito 4.8.21 rounds every FD weight to this many digits, independently of the Function
#: dtype: ``finite_differences/finite_difference.py:27  _PRECISION = 9``, applied at line 186 as
#: ``sympify(scale * w).evalf(_PRECISION)``. Measured, and asserted by
#: ``test_d19_measure_the_platform_fd_coefficient_precision``, so that a devito upgrade which
#: changes it is detected rather than silently absorbed.
PLATFORM_FD_DIGITS = 9


def platform_fd_weights(order, digits=PLATFORM_FD_DIGITS):
    """The weights the SOLVER actually evaluates with: the exact rationals of eq. (40) rounded to
    ``digits`` significant decimal digits (D-19).

    This is not "importing from the code under test" -- it is an explicit, sourced model of a
    documented toolchain behaviour, which makes the gate SHARPER rather than looser. Predicting
    devito's ktilde this way reproduces the measured value to four significant figures at orders
    4 and 8, so G1.1 can assert a true identity at fp64 round-off (~1e-13) instead of a 1e-10
    bound against the exact weights, which the platform cannot meet at order >= 4."""
    return np.array([float('%.{}g'.format(int(digits)) % w)
                     for w in staggered_fd_weights(order)], dtype=np.float64)


def fd_first_moment_error(order, digits=PLATFORM_FD_DIGITS):
    """Relative error of the FIRST ORDER CONDITION under the platform's rounded weights (D-19).

    The staggered stencil reproduces d/dx exactly on a linear field iff 2 sum_m a_m (m - 1/2) = 1.
    With the weights rounded to 9 significant digits that identity holds only to

        |2 sum_m a_m^(rounded) (m - 1/2) - 1|,

    which is ~1e-10 at order 4. This is the floor under any gate that differentiates a POLYNOMIAL
    field and compares against the analytic derivative -- G1.5 (hydrostatic, uniaxial and pure
    shear) measures the stiffness coefficient itself, so it sees the full error.

    G1.3 and G1.4 do NOT: a constant field gives f(+) - f(-) = 0 term by term, so the weights
    drop out identically, and a rigid rotation cancels two contributions carrying the SAME
    coefficient. Measured: exactly 0.0 for G1.3, ~1e-16 for G1.4, ~1e-10 for G1.5 -- the three
    gates sit at three different floors for structural reasons, and each should be asserted at
    its own."""
    a = platform_fd_weights(order, digits)
    m = np.arange(1, len(a) + 1, dtype=np.float64)
    return abs(2.0 * float(np.sum(a * (m - 0.5))) - 1.0)


def platform_modified_wavenumber(k, dx, order, digits=PLATFORM_FD_DIGITS):
    """Eq. (47) evaluated with :func:`platform_fd_weights` -- what the solver will actually
    exhibit, as opposed to what infinitely precise weights would give."""
    a = platform_fd_weights(order, digits)
    k = np.asarray(k, dtype=np.float64)
    m = np.arange(1, len(a) + 1, dtype=np.float64)
    return (2.0 / float(dx)) * np.tensordot(a, np.sin(np.multiply.outer(m - 0.5, k * float(dx))),
                                            axes=(0, 0))


def platform_modified_wavevector(kvec, spacing, order, digits=PLATFORM_FD_DIGITS):
    """Per-axis :func:`platform_modified_wavenumber`. An eigenmode seeded for a gate must be built
    from THIS, not from the exact-weight ktilde: the solver evaluates with 9-digit weights (D-19),
    so a mode that is exact for infinitely precise coefficients is only nearly exact for the
    scheme -- and 'nearly' is not what an identity gate asserts."""
    kvec = np.asarray(kvec, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    return np.stack([platform_modified_wavenumber(kvec[..., i], spacing[i], order, digits)
                     for i in range(3)], axis=-1)


def platform_wavenumber_penalty(k, dx, order, digits=PLATFORM_FD_DIGITS):
    """The relative distance between the platform's ktilde and the exact-weight ktilde: how much
    accuracy the 9-digit weights cost at this (k, dx, order). ~8e-11 at order 4 and ~2.5e-9 at
    order 8 for 8 points per wavelength -- the cap on ANY stencil-identity claim in this library,
    across all four engines."""
    a_ex = float(modified_wavenumber(k, dx, order))
    a_pl = float(platform_modified_wavenumber(k, dx, order, digits))
    return (a_pl - a_ex) / a_ex


def max_courant_number(m, spacing, dt, order, n_angles=181):
    """The scheme's actual Courant number against the bound of Part I eq. (46), using the
    ANGULAR MAXIMUM of the qP phase velocity (never max(Vp0, Vp_hor)). Returns
    ``(courant, dt_max, vmax, theta_of_vmax)``; gate G0.6 asserts courant <= 0.95."""
    from .christoffel import vmax_phase
    vmax, th = vmax_phase(m, n_angles)
    a = staggered_fd_weights(order)
    spacing = np.asarray(spacing, dtype=np.float64)
    active = spacing[np.isfinite(spacing) & (spacing > 0)]
    dt_max = 1.0 / (vmax * float(np.sum(np.abs(a))) * float(np.sqrt(np.sum(1.0 / active ** 2))))
    return float(dt) / dt_max, dt_max, vmax, th
