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

"""The discrete elastic energy functional -- the reference for gate G3.1.

Part I eq. (26). MUST NOT import GeoHawk (divergence D-3).

In a velocity-stress scheme the strain is never formed, so the potential term is evaluated in
COMPLIANCE form: with Voigt engineering strain, sigma_I = C_IJ e_J gives

    W = 1/2 e^T C e = 1/2 sigma^T C^{-1} sigma,

which needs only the six stress fields the solver already carries. Inverting C once per model is
cheap and, unlike an assembled compliance matrix, cannot disagree with the stiffness the solver
actually used.

TWO energies are provided, and the difference between them is the whole point of G3.1:

``energy_naive``     sums 1/2 rho |v^{n+1/2}|^2 + W(sigma^n). The leapfrog does NOT conserve this
                     exactly -- it conserves a MODIFIED energy -- so the naive quantity carries a
                     bounded O(dt^2) oscillation. That oscillation is correct behaviour, and a
                     gate that asserts on its amplitude will either fail on a correct code or be
                     loosened until it is meaningless.
``energy_leapfrog``  replaces |v^{n+1/2}|^2 by the product v^{n+1/2} . v^{n-1/2} of two adjacent
                     velocity levels. This is the quantity the leapfrog conserves; it has no
                     O(dt^2) oscillation, so a gate on it is sharp.

Assert on the DRIFT of either (Part II G3.1); assert on the LEVEL only of the leapfrog form.
"""
import numpy as np

__all__ = ["compliance_matrix", "strain_energy_density", "kinetic_energy_density",
           "energy_naive", "energy_leapfrog"]

_NORMAL = ("txx", "tyy", "tzz")
_SHEAR = ("tyz", "txz", "txy")          # Voigt order 4, 5, 6
_VEL = ("vx", "vy", "vz")


def compliance_matrix(m):
    """C^{-1} for the VTI stiffness (Part I eq. 8), built from the five constants with
    c12 = c11 - 2 c66 derived, never stored."""
    c11, c13, c33 = float(m["c11"]), float(m["c13"]), float(m["c33"])
    c44, c66 = float(m["c44"]), float(m["c66"])
    c12 = c11 - 2.0 * c66
    C = np.zeros((6, 6), dtype=np.float64)
    C[0, 0] = C[1, 1] = c11
    C[2, 2] = c33
    C[0, 1] = C[1, 0] = c12
    C[0, 2] = C[2, 0] = C[1, 2] = C[2, 1] = c13
    C[3, 3] = C[4, 4] = c44
    C[5, 5] = c66
    return np.linalg.inv(C)


def strain_energy_density(m, fields):
    """1/2 sigma^T C^{-1} sigma, pointwise. ``fields`` maps the six stress names to arrays.

    The Voigt vector uses ENGINEERING shear (Part I eq. 7), but that convention lives entirely in
    C: sigma itself is the plain stress tensor, so no factor of two belongs here. Putting one in
    is the recurrent factor-of-two bug the compressed notation invites, and it would make this
    reference agree with a solver that made the same mistake."""
    S = compliance_matrix(m)
    order = _NORMAL + _SHEAR
    sig = [np.asarray(fields[c], dtype=np.float64) for c in order]
    w = np.zeros_like(sig[0])
    for i in range(6):
        for j in range(6):
            if S[i, j] != 0.0:
                w = w + 0.5 * S[i, j] * sig[i] * sig[j]
    return w


def kinetic_energy_density(rho, fields, fields_prev=None):
    """1/2 rho |v|^2, or 1/2 rho v^{n+1/2} . v^{n-1/2} when ``fields_prev`` is given (the
    leapfrog-conserved form)."""
    rho = np.asarray(rho, dtype=np.float64)
    out = None
    for c in _VEL:
        a = np.asarray(fields[c], dtype=np.float64)
        b = a if fields_prev is None else np.asarray(fields_prev[c], dtype=np.float64)
        term = 0.5 * rho * a * b
        out = term if out is None else out + term
    return out


def energy_naive(m, fields, cell_volume=1.0, mask=None):
    """Part I eq. (26) summed over the grid. Carries a bounded O(dt^2) leapfrog oscillation --
    assert on its DRIFT, never on its amplitude."""
    e = kinetic_energy_density(m["rho"], fields) + strain_energy_density(m, fields)
    if mask is not None:
        e = e * np.asarray(mask, dtype=np.float64)
    return float(np.sum(e)) * float(cell_volume)


def energy_leapfrog(m, fields, fields_prev, cell_volume=1.0, mask=None):
    """The MODIFIED energy the leapfrog conserves exactly (up to round-off): the kinetic term
    uses two adjacent velocity levels. This is the sharp form -- use it whenever both levels are
    available, and reserve :func:`energy_naive` for the case where they are not."""
    e = (kinetic_energy_density(m["rho"], fields, fields_prev)
         + strain_energy_density(m, fields))
    if mask is not None:
        e = e * np.asarray(mask, dtype=np.float64)
    return float(np.sum(e)) * float(cell_volume)
