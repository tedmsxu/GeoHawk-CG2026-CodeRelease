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

"""THE single source of truth for every elastic-VTI gate tolerance.

Part II §10.3 and §18 rule 4: tolerances are fixed a priori, from machine epsilon, step count
and design order -- never adjusted to make a test pass. Changing a number in this file is a
change to what the suite guarantees and must be called out in ``LIBRARY_CHANGELOG.md`` with a
reason. The failure mode this file exists to prevent is quietly relaxing 1e-12 to 1e-6 and
reporting success.

    Class A   <= 10 eps_mach              structural identities, no time stepping
    Class B   <= 100 sqrt(Nt) eps_mach    identities accumulated over a simulation
    Class C   <= 1e-10 relative           closed-form discrete predictions
    Class D   measured order +- 0.15      convergence-rate gates
    Class E   <= 1% relative              comparison against independent physical references

TWO GeoHawk-specific deviations from Part II, both recorded in the divergence register:

D-5  The classes are written in double-precision eps_mach. The ladder therefore runs fp64 on the
     CPU -- the only bit-reproducible configuration -- while production runs fp32 on the GPU. A
     separate gate bounds the fp32-vs-fp64 difference; it does NOT reuse these tolerances.

D-18 Class A cannot be met RELATIVELY by the Thomsen anisotropy parameters: epsilon, delta and
     gamma are each a difference of nearly-equal quantities, so round-tripping them loses the
     small parameter to cancellation and the relative error grows like 1/|parameter| while the
     absolute error stays at round-off. They get an ABSOLUTE tolerance, computed from the model
     by ``vti_reference.christoffel.thomsen_roundtrip_atol``; only (vp0, vs0, rho) take the
     relative one. Loosening the relative tolerance instead would blind the gate at large
     anisotropy -- exactly the quiet relaxation this file guards against.

D-19 The TOOLCHAIN, not the arithmetic, sets the floor under every stencil identity. devito
     4.8.21 rounds each finite-difference weight to 9 significant decimal digits
     (``finite_differences/finite_difference.py:27  _PRECISION = 9``, applied at line 186 via
     ``.evalf(_PRECISION)``), independently of the Function dtype. Measured distance from the
     exact rationals: 8.0e-10 (order 4), 5.1e-10 (order 6), 2.1e-9 (order 8); after the
     cancellation in eq. (47) this costs -7.9e-11, -7.8e-11 and -2.5e-9 of ktilde at 8 points
     per wavelength. Class C (1e-10) is therefore UNREACHABLE at order >= 8 against exact
     weights -- for every engine in this library, not only VTI.

     The resolution is not to loosen anything: the reference MODELS the rounding
     (``vti_reference.dispersion.platform_fd_weights``), which predicts the observed ktilde to
     four significant figures, so G1.1 asserts a genuine identity at 1e-13 -- about 1000x
     tighter at order 8 than a naive 1e-10 against exact weights would have been. The 9-digit
     assumption itself is pinned by ``test_d19_measure_the_platform_fd_coefficient_precision``,
     which extracts the solver's actual weights from an impulse response.

     Raising devito's _PRECISION would change every existing numerical result bitwise; that is a
     human decision, not something this suite may do.
"""
import numpy as np

EPS_MACH = float(np.finfo(np.float64).eps)

# ---- the classes ---------------------------------------------------------------------------
TOL_CLASS_A = 10.0 * EPS_MACH
TOL_CLASS_C = 1.0e-10
TOL_CLASS_D = 0.15
TOL_CLASS_E = 1.0e-2


def tol_class_b(n_steps):
    """<= 100 sqrt(Nt) eps_mach -- the random-walk growth of round-off over a march."""
    return 100.0 * float(np.sqrt(max(int(n_steps), 1))) * EPS_MACH


# ---- how many times its own floor a measured quantity may sit at (D-18) ---------------------
# The reference's predicted absolute floors are attained to 1.0x (epsilon, gamma) and 4.8x
# (delta) over 2e4 random admissible media; 50x leaves headroom for the tails of a different
# random draw without admitting any real error, which would be orders of magnitude larger.
THOMSEN_ATOL_SLACK = 50.0

# ---- gate-specific constants, all fixed before the first run --------------------------------
COURANT_MAX = 0.95              # G0.6: fraction of the eq.(46) bound the run may use
PPW_MIN = {2: 15.0, 4: 8.0, 6: 6.0, 8: 5.0}     # Part I §8.6, per space order
NUMERICAL_ANISOTROPY_BUDGET = 0.1               # G4.4: |eps_num| <= 0.1 |eps_phys|
PML_REFLECTION_DB = -50.0                       # G4.5, up to 70 degrees incidence
BECACHE_TOL = 1e-12                             # below this a product carries no sign information

# ---- the fp32 bound gate (D-5): not a class, a separate budget -------------------------------
# fp32 has ~1.2e-7 eps; a march of Nt steps accumulates at worst ~sqrt(Nt) times that. This is a
# BOUND on how much precision costs, not a correctness tolerance -- it must never be used to
# justify a failing fp64 gate.
EPS_MACH_F32 = float(np.finfo(np.float32).eps)


def tol_fp32_vs_fp64(n_steps):
    return 100.0 * float(np.sqrt(max(int(n_steps), 1))) * EPS_MACH_F32


__all__ = ["EPS_MACH", "EPS_MACH_F32", "TOL_CLASS_A", "TOL_CLASS_C", "TOL_CLASS_D",
           "TOL_CLASS_E", "tol_class_b", "tol_fp32_vs_fp64", "THOMSEN_ATOL_SLACK",
           "COURANT_MAX", "PPW_MIN", "NUMERICAL_ANISOTROPY_BUDGET", "PML_REFLECTION_DB",
           "BECACHE_TOL"]
